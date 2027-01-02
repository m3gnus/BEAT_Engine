using Test, LinearAlgebra
if !isdefined(Main, :BeatEngineCore)
    include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
end
using .BeatEngineCore

@testset "verified dense solve" begin
    core = BeatEngineCore
    wave(n, drives) = ComplexF32[complex(sin(0.2i + j), cos(0.4i - j)) for i in 1:n, j in 1:drives]
    # Identity minus most of one direction: condition number about 1 / gap.
    function nearly_singular(n, gap)
        v = normalize(ComplexF64[complex(cos(0.3j), sin(0.3j)) for j in 1:n])
        return ComplexF32.(Matrix{ComplexF64}(I, n, n) - (1 - gap) * (v * v'))
    end
    independent(A, b, x) = [norm(ComplexF64.(b[:, j]) - ComplexF64.(A) * ComplexF64.(x[:, j])) / norm(ComplexF64.(b[:, j]))
                            for j in axes(b, 2)]

    @testset "residual across block edges" begin
        for n in (1, 7, 255, 256, 257, 600), drives in (1, 3)
            A, x = wave(n, n), wave(n, drives)
            b = ComplexF32.(ComplexF64.(A) * ComplexF64.(x)) .+ wave(n, drives) .* 1f-3
            defect, residuals = core.beat_verified_residual(A, b, x)
            expected = ComplexF64.(b) - ComplexF64.(A) * ComplexF64.(x)
            @test norm(defect - expected) <= 1e-12 * norm(ComplexF64.(A)) * norm(ComplexF64.(x))
            @test residuals ≈ independent(A, b, x) rtol = 1e-8
        end
        @test_throws DimensionMismatch core.beat_verified_residual(wave(3, 3), wave(3, 1), wave(3, 2))
    end

    @testset "accepted answer" begin
        A = nearly_singular(300, 0.3)
        b = hcat(wave(300, 2), zeros(ComplexF32, 300))
        saved = copy(A), copy(b)
        x, report = core.beat_solve_verified_system(A, b; frequency=1000)
        @test (A, b) == saved
        @test eltype(x) === ComplexF32 && size(x) == size(b)
        @test all(iszero, x[:, 3])
        @test report.verification.returned_residuals[3] == 0
        @test all(<(1e-5), report.verification.returned_residuals)
        @test report.verification.returned_residuals[1:2] ≈ independent(A, b[:, 1:2], x) rtol = 1e-6
        @test report.verification.corrections == report.verification.float64_steps == 0
        @test isempty(report.verification.float32_copy_residuals)
        @test !haskey(core.beat_verified_solve_diagnostics(report), "float32_copy_relative_residuals")
        # An accepted first answer is the plain LU answer, bit for bit.
        plain, _ = core.beat_solve_dense_system(A, b; method=:lu)
        @test x == plain
        # The ordinary diagnostics read this report too.
        @test core.beat_dense_solve_diagnostics(report)["dense_solve_method"] == "lu"
        @test core.beat_verified_solve_diagnostics(report)["limit"] == 1e-5
    end

    @testset "residual of combined drives" begin
        A, b = nearly_singular(300, 0.3), wave(300, 2)
        x, report = core.beat_solve_verified_system(A, b; frequency=1)
        weights = ComplexF64[1 0.5-2im 0; 0 1im 0]
        residuals = core.beat_verified_combined_residuals(report, weights)
        combined = [norm(ComplexF64.(b) * w - ComplexF64.(A) * (ComplexF64.(x) * w)) / norm(ComplexF64.(b) * w)
                    for w in eachcol(weights[:, 1:2])]
        @test residuals[1:2] ≈ combined rtol = 1e-6
        @test residuals[1] ≈ report.verification.returned_residuals[1] rtol = 1e-12
        @test residuals[3] == 0
        @test core.beat_verified_solve_diagnostics(report; combined_residuals=residuals)["combined_relative_residuals"] == residuals
        @test !haskey(core.beat_verified_solve_diagnostics(report), "combined_relative_residuals")
        # Two drives that nearly cancel, with defects that do not: each answer passes at 1e-5.
        difference = ComplexF64[1; -1;;]
        function cancelling(gap)
            rhs = repeat(wave(300, 1), 1, 2)
            rhs[:, 2] .*= 1 - Float32(gap)
            defect = zeros(ComplexF64, 300, 2)
            defect[:, 1] .= 1e-6 .* rhs[:, 1]
            return (; verification=(; limit=1e-5, returned_residuals=[1e-6, 0.0], defect, rhs))
        end
        failure(report, w) = try core.beat_verified_combined_residuals(report, w; frequency=77); nothing catch exception; exception end
        # A tighter limit per drive does not change the combined one.
        withenv(core.BEAT_VERIFIED_RESIDUAL_LIMIT_ENV => "1e-6") do
            passed = only(core.beat_verified_combined_residuals(cancelling(0.01), difference))
            @test passed ≈ 1e-4 rtol = 1e-2
        end
        missed = failure(cancelling(1e-4), difference)
        @test missed isa core.BeatVerifiedSolveError && missed.limit == core.BEAT_VERIFIED_COMBINED_LIMIT == 1e-3
        @test only(missed.relative_residuals) ≈ 1e-2 rtol = 1e-2
        @test occursin("77.0 Hz", sprint(showerror, missed)) && occursin("nearly cancel", sprint(showerror, missed))
        @test occursin("turn metal_verified_solve off", sprint(showerror, missed)) && !occursin("triangles", sprint(showerror, missed))
        @test occursin("velocities contain NaN", sprint(showerror, failure(report, ComplexF64[NaN 0 0; 1 0 0])))
    end

    @testset "all drives zero" begin
        x, report = core.beat_solve_verified_system(nearly_singular(20, 0.3), zeros(ComplexF32, 20, 2); frequency=1)
        @test all(iszero, x) && report.verification.returned_residuals == [0, 0]
    end

    @testset "near miss is corrected" begin
        A, b = nearly_singular(400, 0.02), wave(400, 2)
        _, first = core.beat_solve_verified_system(A, b; frequency=1, limit=1e-3)
        @test first.verification.corrections == 0
        limit = 0.8 * maximum(first.verification.initial_residuals)
        x, report = core.beat_solve_verified_system(A, b; frequency=1, limit=limit)
        @test report.verification.corrections + report.verification.rounding_stages >= 1
        @test all(independent(A, b, x) .< limit)
    end

    @testset "a pressure too large for Float32 is refined in Float64" begin
        # A resonance: along v the answer is 1 / gap times the right-hand side.
        n, gap = 400, 3e-4
        A, v = nearly_singular(n, gap), normalize(ComplexF64[complex(cos(0.3j), sin(0.3j)) for j in 1:n])
        away = ComplexF64.(wave(n, 1))
        away -= v * (v' * away)
        b = ComplexF32.(hcat(away, v .+ 0.1 .* away, zeros(n)))
        exact = ComplexF64.(A) \ ComplexF64.(b)
        # Not even the exact answer passes once it is rounded to Float32.
        @test independent(A, b[:, 2:2], ComplexF32.(exact[:, 2:2]))[1] > 1e-5
        x, report = core.beat_solve_verified_system(A, b; frequency=1)
        checked = report.verification
        @test eltype(x) === ComplexF64
        @test 1 <= checked.float64_steps <= core.BEAT_VERIFIED_FLOAT64_STEPS
        @test checked.returned_residuals[1:2] ≈ independent(A, b[:, 1:2], x) rtol = 1e-3
        @test checked.returned_residuals[2] < 1e-7
        @test norm(x[:, 2] - exact[:, 2]) < 1e-5 * norm(exact[:, 2])
        @test checked.float32_copy_residuals[1:2] ≈ independent(A, b[:, 1:2], ComplexF32.(x)) rtol = 1e-6
        @test checked.float32_copy_residuals[2] > 1e-5
        # The drives that passed keep their Float32 values.
        plain, _ = core.beat_solve_dense_system(A, b; method=:lu)
        @test x[:, 1] == plain[:, 1] && all(iszero, x[:, 3])
        diagnostics = core.beat_verified_solve_diagnostics(report)
        @test diagnostics["float64_steps"] == checked.float64_steps
        @test diagnostics["float32_copy_relative_residuals"] == checked.float32_copy_residuals
        # Combined drives are checked on the same Float64 vector.
        weights = ComplexF64[1 0; 0.5im 1; 0 0]
        combined = [norm(ComplexF64.(b) * w - ComplexF64.(A) * (x * w)) / norm(ComplexF64.(b) * w) for w in eachcol(weights)]
        @test core.beat_verified_combined_residuals(report, weights) ≈ combined rtol = 1e-3
    end

    @testset "a strong resonance is accepted and its Float32 copy reported" begin
        v = normalize(ComplexF64[complex(cos(0.3j), sin(0.3j)) for j in 1:400])
        A, b = nearly_singular(400, 1e-5), reshape(ComplexF32.(v), :, 1)
        x, report = core.beat_solve_verified_system(A, b; frequency=1)
        @test only(independent(A, b, x)) < 1e-5
        @test only(report.verification.float32_copy_residuals) > 1e-4
    end

    @testset "a system too ill-conditioned for the Float32 factors is refused" begin
        # At this condition number the LU's rounding, which depends on the thread count, decides.
        threads = BLAS.get_num_threads()
        BLAS.set_num_threads(1)
        try
            for gap in (1e-8, 0.0)
                A = nearly_singular(400, gap)
                failure = try core.beat_solve_verified_system(A, wave(400, 2); frequency=9); nothing catch exception; exception end
                @test failure isa core.BeatVerifiedSolveError
                @test cond(ComplexF64.(A)) > 1e7 && any(>(1e-5), failure.relative_residuals)
            end
        finally
            BLAS.set_num_threads(threads)
        end
        # With any thread count: refused, or solved to the limit.
        for gap in (1e-8, 0.0)
            A, b = nearly_singular(400, gap), wave(400, 2)
            try
                x, _ = core.beat_solve_verified_system(A, b; frequency=9, method=:lu)
                @test all(<(1e-5), independent(A, b, x))
            catch exception
                @test exception isa core.BeatVerifiedSolveError
            end
        end
    end

    @testset "a worse or invalid correction is dropped per drive" begin
        x, defect, residuals = zeros(ComplexF32, 2, 3), zeros(ComplexF64, 2, 3), [2e-5, 2e-5, 2e-5]
        trial, trial_defect = ones(ComplexF32, 2, 3), ones(ComplexF64, 2, 3)
        @test core._verified_keep_better!(x, defect, residuals, trial, trial_defect, [1e-5, 3e-5, NaN])
        @test x == defect == [1 0 0; 1 0 0] && residuals == [1e-5, 2e-5, 2e-5]
        @test !core._verified_keep_better!(x, defect, residuals, trial, trial_defect, [1e-5, 3e-5, NaN])
    end

    @testset "rounding adjustment" begin
        A, b = nearly_singular(200, 0.3), wave(200, 2)
        # The rounded exact answer is the best any correction can reach; only its last digits can improve.
        x = ComplexF32.(ComplexF64.(A) \ ComplexF64.(b))
        defect, residuals = core.beat_verified_residual(A, b, x)
        before, original = copy(residuals), copy(x)
        limit = minimum(before) / 1.05
        near = before .<= 1.3 * limit
        stages = core._verified_adjust_rounding!(A, b, x, defect, residuals, limit)
        @test stages >= 1
        @test all(residuals[near] .< before[near])
        @test residuals ≈ independent(A, b, x) rtol = 1e-6
        # A drive outside the reach is left alone.
        far = copy(original)
        far_defect, far_residuals = core.beat_verified_residual(A, b, far)
        @test core._verified_adjust_rounding!(A, b, far, far_defect, far_residuals, minimum(before) / 2) == 0
        @test far == original
    end

    @testset "failures are errors that say what to do" begin
        A, b = nearly_singular(60, 0.3), wave(60, 2)
        # The limit below is smaller than the rounding of the Float64 product itself.
        failure(f) = try f(); nothing catch exception; exception end
        missed = failure(() -> core.beat_solve_verified_system(A, b; frequency=123.5, limit=1e-17))
        @test missed isa core.BeatVerifiedSolveError
        text = sprint(showerror, missed)
        @test occursin("123.5 Hz", text) && occursin("limit 1.0e-17", text) && occursin("float64", text)
        @test occursin("turn metal_verified_solve off", text) && occursin("triangles", text)
        @test length(missed.relative_residuals) == 2
        for bad in (NaN32, Inf32), target in (:matrix, :rhs)
            A2, b2 = copy(A), copy(b)
            (target === :matrix ? A2 : b2)[7, 2] = bad
            broken = failure(() -> core.beat_solve_verified_system(A2, b2; frequency=5))
            @test broken isa core.BeatVerifiedSolveError && occursin("NaN or infinite", sprint(showerror, broken))
        end
        singular = failure(() -> core.beat_solve_verified_system(zeros(ComplexF32, 4, 4), wave(4, 1); frequency=5))
        @test singular isa core.BeatVerifiedSolveError && occursin("singular", sprint(showerror, singular))
        @test_throws DimensionMismatch core.beat_solve_verified_system(A[:, 1:59], b; frequency=5)
    end

    @testset "the limit can only be tightened" begin
        @test core.beat_verified_residual_limit("") == 1e-5
        @test core.beat_verified_residual_limit(" 2e-6 ") == 2e-6
        for setting in ("1e-4", "0", "-1", "NaN", "small")
            @test_throws ErrorException core.beat_verified_residual_limit(setting)
        end
    end

    @testset "GMRES" begin
        # Diagonally dominant enough for GMRES, yet no answer is exact in Float32.
        gmres_system(n) = ComplexF32[(i == j) * (1 + 0.3 * sin(i)) + complex(sin(0.3i * j), cos(0.7i + j)) / 6n for i in 1:n, j in 1:n]
        A, b = gmres_system(400), hcat(wave(400, 2), zeros(ComplexF32, 400))
        direct, lu = core.beat_solve_verified_system(A, b; frequency=1000, method=:lu)
        solve(; options...) = core.beat_solve_verified_system(A, b; frequency=1000, method=:gmres, options...)
        untouched = copy(A)

        @testset "agrees with the LU" begin
            x, report = solve()
            @test report.method === :gmres && !report.fell_back && report.fallback_reason === nothing
            @test lu.method === :lu && isempty(lu.iterations)
            @test A == untouched
            for drive in 1:2
                @test norm(x[:, drive] - direct[:, drive]) < 1e-5 * norm(direct[:, drive])
            end
            @test iszero(x[:, 3]) && report.iterations[3] == 0
            @test all(>(0), report.iterations[1:2])
            @test report.verification.returned_residuals ≈ [independent(A, b[:, 1:2], x[:, 1:2]); 0] rtol = 1e-6
            diagnostics = core.beat_verified_solve_diagnostics(report)
            @test haskey(diagnostics, "gmres_relative_residuals") && !haskey(diagnostics, "lu_relative_residuals")
            @test haskey(core.beat_verified_solve_diagnostics(lu), "lu_relative_residuals")
            @test !haskey(core.beat_verified_solve_diagnostics(lu), "gmres_relative_residuals")
            @test core.beat_dense_solve_diagnostics(report)["dense_solve_method"] == "gmres"
        end

        @testset "only the drives that miss are corrected" begin
            # The first solve of drive 2 is spoiled. Its correction runs the real GMRES.
            calls = 0
            function spoiled(x, matrix, rhs; options...)
                calls += 1
                result = core.beat_gmres!(x, matrix, rhs; options...)
                calls == 2 && (x .*= 1.001f0)
                return result
            end
            x, report = solve(; gmres! =spoiled)
            plain, _ = solve()
            checked = report.verification
            @test report.method === :gmres && checked.corrections == 1 && calls == 4
            @test checked.initial_residuals[2] > 1e-4 && all(<(1e-5), checked.returned_residuals)
            @test x[:, 1] == plain[:, 1]
            @test norm(x[:, 2] - direct[:, 2]) < 1e-5 * norm(direct[:, 2])
        end

        @testset "a wrong answer falls back" begin
            converged(iterations) = core.BeatGmresResult{Float32}(true, iterations, 0f0, :converged)
            wrong(x, matrix, rhs; options...) = (fill!(x, 1); converged(3))
            broken(x, matrix, rhs; options...) =
                (fill!(x, NaN32); core.BeatGmresResult{Float32}(false, 3, NaN32, :cycle_limit))
            for gmres! in (wrong, broken)
                x, report = @test_logs (:warn, r"falling back") solve(; gmres!)
                @test x == direct
                @test report.method === :lu && report.fell_back && report.fallback_reason === :residual_check
                @test report.verification.returned_residuals == lu.verification.returned_residuals
                diagnostics = core.beat_verified_solve_diagnostics(report)
                @test haskey(diagnostics, "lu_relative_residuals") && haskey(diagnostics, "gmres_corrections")
                @test length(diagnostics["gmres_relative_residuals"]) == 3
                merge!(diagnostics, core.beat_dense_solve_diagnostics(report))
                for key in ("gmres_relative_residuals", "dense_solve_relative_residuals")
                    @test all(value -> value === nothing || isfinite(value), diagnostics[key])
                end
                @test occursin("Float64 residual limit", core.describe_dense_solve(report))
            end
        end

        @testset "a stall falls back" begin
            withenv("BLAB_BEAT_GMRES_MAX_ITERATIONS" => "2") do
                x, report = @test_logs (:warn, r"falling back") solve()
                @test x == direct && report.fell_back && report.fallback_reason === :iteration_limit
                @test report.iterations == [2]
                @test isempty(core.beat_verified_solve_diagnostics(report)["gmres_relative_residuals"])
            end
            # A restart length is not a limit on the one cycle of the checked solve.
            plain, unrestarted = solve()
            withenv("BLAB_BEAT_GMRES_RESTART" => "1") do
                x, report = solve()
                @test report.method === :gmres && x == plain
                @test report.iterations == unrestarted.iterations && maximum(report.iterations) > 1
            end
            # A stall in the correction, here at a limit that Float32 cannot reach.
            x, report = @test_logs (:warn, r"falling back") solve(; limit=1e-10)
            @test report.fell_back && report.verification.float64_steps >= 1
            @test all(<(1e-10), report.verification.returned_residuals)
        end

        @testset "only the LU refuses" begin
            # Below the rounding of the Float64 product, so both methods miss.
            failure = try
                core.beat_solve_verified_system(A, b; frequency=77, method=:gmres, limit=1e-17)
            catch exception
                exception
            end
            @test failure isa core.BeatVerifiedSolveError && occursin("77.0 Hz", sprint(showerror, failure))
            @test occursin("Float64 steps", sprint(showerror, failure))
        end

        @testset "combined drivers" begin
            weights = ComplexF64[1 1; 0.5 -1; 0 2]
            x, report = solve(; combination=solution -> (@test(size(solution) == size(b)); weights))
            @test report.method === :gmres
            @test all(<(1e-3), core.beat_verified_combined_residuals(report, weights))
            # Drive 2 is drive 1 but for a little: their difference keeps the error and loses the signal.
            near = hcat(b[:, 1], b[:, 1] .* (1 + 1f-4))
            difference = ComplexF64[1; -1;;]
            nudged(x, matrix, rhs; options...) = (r = core.beat_gmres!(x, matrix, rhs; options...); x .+= 3f-6 * x[1] .* (rhs[2] == near[2, 1]); r)
            cancelling(; options...) = core.beat_solve_verified_system(A, near; frequency=1000, method=:gmres, gmres! =nudged, options...)
            _, alone = cancelling()
            @test alone.method === :gmres && alone.verification.corrections == 0
            @test_throws core.BeatVerifiedSolveError core.beat_verified_combined_residuals(alone, difference)
            _, together = @test_logs (:warn, r"falling back") cancelling(; combination=_ -> difference)
            @test together.method === :lu && together.fallback_reason === :combined_residual
            # Weights that are not finite are the caller's to report, after the LU.
            _, bad = @test_logs (:warn, r"falling back") solve(; combination=_ -> fill(NaN + 0im, 3, 1))
            @test bad.fallback_reason === :combined_residual
            # A network that cannot be solved for the GMRES answer is tried again with the LU's.
            singular(_) = throw(SingularException(1))
            x, thrown = @test_logs (:warn, r"falling back") solve(; combination=singular)
            @test x == direct && thrown.method === :lu && thrown.fallback_reason === :combined_residual
            @test_throws InterruptException solve(; combination=_ -> throw(InterruptException()))
        end

        @testset "warm starts" begin
            state = core.BeatDenseSweepState(Float32)
            _, cold = solve(; sweep_state=state)
            @test !any(cold.warm_start_used) && length(state.solutions) == 1
            x, warm = solve(; sweep_state=state)
            @test warm.warm_start_used == [true, true, false]
            @test sum(warm.iterations) < sum(cold.iterations) / 2
            @test norm(x - direct) < 1e-5 * norm(direct)
            # A rejected answer never enters the history: what the LU returned does.
            wrong(x, matrix, rhs; options...) = (fill!(x, 1); core.BeatGmresResult{Float32}(true, 1, 0f0, :converged))
            solve(; sweep_state=state, gmres! =wrong)
            @test state.solutions[end] == direct && state.fallback_frequency == 1000
            # A bad history costs iterations, not accuracy.
            foreach(solution -> fill!(solution, 1f6), state.solutions)
            x, report = solve(; sweep_state=state)
            @test norm(x - direct) < 1e-5 * norm(direct) && report.method === :gmres
            # A refused system leaves no trace either.
            count = length(state.solutions)
            @test_throws core.BeatVerifiedSolveError core.beat_solve_verified_system(A, b;
                frequency=1, method=:gmres, sweep_state=state, limit=1e-17)
            @test length(state.solutions) == count
            # A Float64 answer enters as its Float32 copy.
            refined, _ = solve(; sweep_state=state, limit=1e-10)
            @test eltype(refined) === ComplexF64 && state.solutions[end] == ComplexF32.(refined)
        end

        @testset "choice of method" begin
            plan(n, drives=1; method=:auto) = core.beat_verified_solve_plan(n, drives; method).method
            @test plan(4573) === :lu && plan(4573, 2) === :lu
            # The crossover: 4,936, 8,098 and 11,040 dofs with the shipped constants.
            for (drives, n) in ((1, 4936), (2, 8098), (3, 11040))
                @test plan(n - 25, drives) === :lu && plan(n + 25, drives) === :gmres
            end
            @test plan(5724) === :gmres && plan(9040) === :gmres
            @test plan(5724, 4) === :lu
            @test plan(9040; method=:lu) === :lu && plan(100; method=:gmres) === :gmres
            withenv("BLAB_BEAT_DENSE_SOLVE" => nothing, "BLAB_BEAT_GMRES_MODEL_ITERATIONS" => "0.01") do
                # A model that always prefers GMRES, so that the fallback memory decides.
                state = core.BeatDenseSweepState(Float32)
                automatic(frequency; options...) =
                    last(core.beat_solve_verified_system(A, b; frequency, sweep_state=state, options...))
                withenv("BLAB_BEAT_GMRES_BUDGET" => "1e-9", "BLAB_BEAT_GMRES_TIME_CEILING" => "1e9") do
                    @test automatic(1000).fallback_reason === :iteration_budget
                end
                withenv("BLAB_BEAT_GMRES_BUDGET" => "1e9", "BLAB_BEAT_GMRES_TIME_CEILING" => "1e9") do
                    near = automatic(1200)
                    @test near.method === :lu && !near.fell_back && near.plan.reason === :recent_fallback
                    @test automatic(2000).method === :gmres
                end
            end
            withenv("BLAB_BEAT_DENSE_SOLVE" => "gmres") do
                @test last(core.beat_solve_verified_system(A, b; frequency=1)).method === :gmres
            end
        end
    end

    @testset "overlap plan counts the chosen solve" begin
        n = 6000
        overlap(; options...) = metal_sweep_overlap_plan(n, 1, :off; frequency_count=10, threads=4, setting="", options...)
        @test overlap(method=:lu).solve_model_s == core.beat_dense_lu_seconds(n, 1)
        @test overlap(method=:gmres).solve_model_s == core.beat_gmres_seconds(n, 1)
        for method in (:lu, :gmres)
            checked = core.beat_verified_solve_plan(n, 1; method)
            expected = method === :lu ? checked.lu_model_seconds : checked.gmres_model_seconds
            @test overlap(solve=checked).solve_model_s == expected > overlap(; method).solve_model_s
        end
    end
end
