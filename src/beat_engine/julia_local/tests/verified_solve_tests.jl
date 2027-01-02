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
        for gap in (1e-8, 0.0)
            A = nearly_singular(400, gap)
            failure = try core.beat_solve_verified_system(A, wave(400, 2); frequency=9); nothing catch exception; exception end
            @test failure isa core.BeatVerifiedSolveError
            @test cond(ComplexF64.(A)) > 1e7 && any(>(1e-5), failure.relative_residuals)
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

    @testset "overlap plan counts the LU" begin
        n = 6000
        auto = metal_sweep_overlap_plan(n, 1, :off; frequency_count=10, threads=4, setting="", method=:gmres)
        lu = metal_sweep_overlap_plan(n, 1, :off; frequency_count=10, threads=4, setting="", method=:lu)
        @test lu.solve_model_s == core.beat_dense_lu_seconds(n, 1)
        @test auto.solve_model_s == core.beat_gmres_seconds(n, 1)
    end
end
