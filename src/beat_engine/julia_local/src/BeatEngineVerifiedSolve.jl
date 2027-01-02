# Opt-in verified dense solve (`solver_options.metal_verified_solve`).
#
# A Float32 LU or GMRES gives the answer and a separate Float64 product of the stored
# system checks it, once per drive. A GMRES answer that misses the limit is corrected by
# GMRES on the Float64 defect, at most twice. If it still misses, or GMRES stops, the LU
# solves the system from the start and everything below applies.
#
# With the LU, a drive that misses the limit gets at most
# two corrections from the same factors, then a bounded adjustment of its last
# Float32 digits. Near a resonance the pressure is so large that rounding it to
# Float32 alone can exceed the limit. A drive that still misses is therefore refined
# once more with its pressure in Float64, from the same factors. An answer that
# still misses is an error, never a result.
#
# The residual proves that the stored system was solved. It says nothing about
# errors made while assembling that system.
#
# `beat_refine_cpu_lu` is a different tool: it refines a Float64 vector against a
# Float64 copy of the matrix and reports, without a pass or fail. This one checks
# the solution against the stored Float32 system, fails above a limit and keeps no
# second matrix after the LU.

const BEAT_VERIFIED_RESIDUAL_LIMIT = 1e-5
const BEAT_VERIFIED_RESIDUAL_LIMIT_ENV = "BLAB_METAL_RESIDUAL_LIMIT"
# Drivers that nearly cancel raise the combined residual of a sound design; 1e-3 is about 0.01 dB.
const BEAT_VERIFIED_COMBINED_LIMIT = 1e-3
const BEAT_VERIFIED_CORRECTIONS = 2
# The adjustment moves values by one Float32 step, so it can only close a small gap.
const BEAT_VERIFIED_ROUNDING_REACH = 1.3
const BEAT_VERIFIED_ROUNDING_STAGES = 8
const BEAT_VERIFIED_FLOAT64_STEPS = 4
# The Float64 refinement aims this far below the limit, so that it ends converged and not just inside.
const BEAT_VERIFIED_FLOAT64_MARGIN = 0.01
# The Float64 check streams the matrix once. Measured at 4,573 to 9,040 dofs.
const BEAT_VERIFIED_CHECK_MATVECS = 2.0
# What the checked GMRES costs against `beat_gmres_seconds`, which counts 70 matvecs: about 110
# iterations with the correction, the orthogonalization, and the fallbacks it risks.
const BEAT_VERIFIED_GMRES_WORK = 2.1
# The loosest correction. GMRES aims at a fifth of it.
const BEAT_VERIFIED_GMRES_LOOSEST = 0.5
const _VERIFIED_BLOCK_ROWS = 256

struct BeatVerifiedSolveError <: Exception
    frequency_hz::Float64
    what::String
    relative_residuals::Vector{Float64}
    limit::Float64
    advice::String
end

# A CPU request must also turn the option off, or it is refused.
const _VERIFIED_CPU_ADVICE = "turn metal_verified_solve off and solve with bem_backend \"cpu\" and precision \"float64\"."
const _VERIFIED_MESH_ADVICE = "Check the mesh for duplicate, inverted or nearly flat triangles, or $_VERIFIED_CPU_ADVICE"

function Base.showerror(io::IO, failure::BeatVerifiedSolveError)
    print(io, "The verified Metal solve failed at $(failure.frequency_hz) Hz: ", failure.what)
    isempty(failure.relative_residuals) ||
        print(io, " Relative residual per drive: $(failure.relative_residuals); limit $(failure.limit).")
    print(io, " No result was returned for this frequency. ", failure.advice)
end

"""The residual limit: 1e-5, or a smaller one from `BLAB_METAL_RESIDUAL_LIMIT`."""
function beat_verified_residual_limit(setting::AbstractString=get(ENV, BEAT_VERIFIED_RESIDUAL_LIMIT_ENV, ""))
    isempty(strip(setting)) && return BEAT_VERIFIED_RESIDUAL_LIMIT
    limit = tryparse(Float64, strip(setting))
    limit !== nothing && 0 < limit <= BEAT_VERIFIED_RESIDUAL_LIMIT || error(
        "$BEAT_VERIFIED_RESIDUAL_LIMIT_ENV must be above 0 and at most $BEAT_VERIFIED_RESIDUAL_LIMIT; got $(repr(setting)). " *
        "Unset it to use $BEAT_VERIFIED_RESIDUAL_LIMIT.",
    )
    return limit
end

# Visits every entry without leaving early, so the loop vectorizes.
function _verified_all_finite(values::StridedVecOrMat{ComplexF32})
    columns = axes(values, 2)
    flags = fill(true, length(columns))
    Threads.@threads for column in columns
        ok = true
        @inbounds @simd for row in axes(values, 1)
            value = values[row, column]
            ok &= isfinite(real(value)) & isfinite(imag(value))
        end
        flags[column] = ok
    end
    return all(flags)
end

# `defect -= A x` for one block of rows. Separate real and imaginary sums vectorize best.
function _verified_subtract_rows!(defect, A, x, first_row::Int)
    n, drives = size(x)
    count = min(_VERIFIED_BLOCK_ROWS, n - first_row)
    product_re, product_im = zeros(count, drives), zeros(count, drives)
    for column in 1:n, drive in 1:drives
        @inbounds xr, xi = reim(ComplexF64(x[column, drive]))
        @inbounds @simd ivdep for row in 1:count
            ar, ai = reim(ComplexF64(A[first_row + row, column]))
            product_re[row, drive] = muladd(-ai, xi, muladd(ar, xr, product_re[row, drive]))
            product_im[row, drive] = muladd(ai, xr, muladd(ar, xi, product_im[row, drive]))
        end
    end
    for drive in 1:drives, row in 1:count
        @inbounds defect[first_row + row, drive] -= complex(product_re[row, drive], product_im[row, drive])
    end
    return nothing
end

"""`b - A x` in Float64 from the stored Float32 values, and each drive's relative residual.

`x` may be Float32 or Float64. A zero drive has residual 0 when its defect is exactly zero and Inf otherwise.
"""
function beat_verified_residual(A::StridedMatrix{ComplexF32}, b::StridedMatrix{ComplexF32},
                                x::StridedMatrix{<:Union{ComplexF32,ComplexF64}})
    n, drives = size(b)
    size(A) == (n, n) && size(x) == (n, drives) || throw(DimensionMismatch("verified residual sizes differ"))
    defect = ComplexF64.(b)
    Threads.@threads for block in 1:cld(n, _VERIFIED_BLOCK_ROWS)
        _verified_subtract_rows!(defect, A, x, (block - 1) * _VERIFIED_BLOCK_ROWS)
    end
    return defect, _verified_relative(defect, b)
end

_verified_relative(defect, b) = map(axes(b, 2)) do drive
    size_of_defect, scale = norm(view(defect, :, drive)), norm(ComplexF64.(view(b, :, drive)))
    iszero(scale) ? (iszero(size_of_defect) ? 0.0 : Inf) : size_of_defect / scale
end

"""Relative residual of each combination of the solved drives, one per column of `weights`.

`b - A x` is linear, so the stored defects give it without the matrix. It is the residual
before the combined pressure is rounded to Float32. It exceeds the drives' own residuals
only where they largely cancel, and throws from `BEAT_VERIFIED_COMBINED_LIMIT`.
"""
function beat_verified_combined_residuals(report, weights::AbstractMatrix; frequency::Real=NaN)
    (; defect, rhs) = report.verification
    limit = BEAT_VERIFIED_COMBINED_LIMIT
    fail(what, residuals=Float64[]) = throw(BeatVerifiedSolveError(
        Float64(frequency), what, residuals, limit, "To get a result, $_VERIFIED_CPU_ADVICE"))
    all(isfinite, weights) || fail("the driver network's velocities contain NaN or infinite values.")
    residuals = _verified_relative(defect * weights, ComplexF64.(rhs) * weights)
    all(residual -> residual < limit, residuals) ||
        fail("the drivers nearly cancel each other, and the residual of their combined pressure is too large.", residuals)
    return residuals
end

# --- Rounding adjustment ----------------------------------------------------
#
# For one column a of A, the step minimizing ||r - a d|| is a'r / a'a, and its real
# and imaginary parts separate. Each part moves at most one Float32 step, and only
# when that step ends nearer the minimum.

@inline function _verified_step(value::Float32, optimum::Float64)
    iszero(value) && return value
    next = optimum > 0 ? nextfloat(value) : prevfloat(value)
    return isfinite(next) && abs(Float64(next) - value) < 2 * abs(optimum) ? next : value
end

@inline _verified_step(value::ComplexF32, optimum::ComplexF64) =
    ComplexF32(_verified_step(real(value), real(optimum)), _verified_step(imag(value), imag(optimum)))

function _verified_single_pass!(x, A, r, order)
    moves = 0
    for column in order
        projection, weight = zero(ComplexF64), 0.0
        @inbounds @simd for row in axes(A, 1)
            a = ComplexF64(A[row, column])
            projection += conj(a) * r[row]
            weight += abs2(a)
        end
        iszero(weight) && continue
        proposed = _verified_step(x[column], projection / weight)
        proposed == x[column] && continue
        change = ComplexF64(proposed) - x[column]
        x[column] = proposed
        moves += 1
        @inbounds @simd for row in axes(A, 1)
            r[row] -= ComplexF64(A[row, column]) * change
        end
    end
    return moves
end

@inline _verified_neighbours(value::Float32) = iszero(value) ? (value, value, value) : (prevfloat(value), value, nextfloat(value))

# The two rows with the largest entries in `column`, off the diagonal: a cheap guess at
# which unknowns are linked to it. The gain below uses the real columns.
function _verified_partners(A, column)
    first_row, second_row, largest, runner_up = 0, 0, 0.0, 0.0
    @inbounds for row in axes(A, 1)
        row == column && continue
        size_squared = abs2(ComplexF64(A[row, column]))
        if size_squared > largest
            first_row, second_row, largest, runner_up = row, first_row, size_squared, largest
        elseif size_squared > runner_up
            second_row, runner_up = row, size_squared
        end
    end
    return first_row, second_row
end

# When no single value helps, move two linked values together. Both stay within one
# Float32 step of where they were when the pass began.
function _verified_pair_pass!(x, A, r, order, use_second::Bool)
    center = copy(x)
    moves = 0
    for j in order
        first_row, second_row = _verified_partners(A, j)
        first_row == 0 && continue
        partner = use_second && second_row != 0 ? second_row : first_row
        gj = gp = cross = zero(ComplexF64)
        nj = np = 0.0
        @inbounds @simd for row in axes(A, 1)
            a, c = ComplexF64(A[row, j]), ComplexF64(A[row, partner])
            gj += conj(a) * r[row]
            gp += conj(c) * r[row]
            cross += conj(a) * c
            nj += abs2(a)
            np += abs2(c)
        end
        iszero(np) && continue
        xj, xp = x[j], x[partner]
        best, new_j, new_p = 0.0, xj, xp
        for re in _verified_neighbours(real(center[j])), im in _verified_neighbours(imag(center[j]))
            proposed = ComplexF32(re, im)
            isfinite(proposed) || continue
            dj = ComplexF64(proposed) - xj
            remaining = gp - conj(cross) * dj
            candidate = _verified_step(center[partner], remaining / np + (ComplexF64(xp) - center[partner]))
            dp = ComplexF64(candidate) - xp
            gain = 2 * real(conj(dj) * gj + conj(dp) * remaining) - nj * abs2(dj) - np * abs2(dp)
            gain > best && ((best, new_j, new_p) = (gain, proposed, candidate))
        end
        best > 0 || continue
        dj, dp = ComplexF64(new_j) - xj, ComplexF64(new_p) - xp
        x[j], x[partner] = new_j, new_p
        moves += (new_j != xj) + (new_p != xp)
        @inbounds @simd for row in axes(A, 1)
            r[row] -= ComplexF64(A[row, j]) * dj + ComplexF64(A[row, partner]) * dp
        end
    end
    return moves
end

# Take over each drive whose new residual is smaller. Returns whether any was.
function _verified_keep_better!(x, defect, residuals, trial, trial_defect, trial_residuals)
    better = findall(trial_residuals .< residuals)
    x[:, better] .= view(trial, :, better)
    defect[:, better] .= view(trial_defect, :, better)
    residuals[better] .= view(trial_residuals, better)
    return !isempty(better)
end

"""Adjust the last Float32 digits of drives just outside `limit`. Returns the stages that moved a value.

`x`, `defect` and `residuals` are updated in place. A change counts only when a new full
product shows a smaller residual; the running updates inside a pass are never the evidence.
"""
function _verified_adjust_rounding!(A, b, x, defect, residuals, limit)
    near(residual) = limit <= residual <= BEAT_VERIFIED_ROUNDING_REACH * limit
    stages = 0
    for stage in 1:BEAT_VERIFIED_ROUNDING_STAGES
        any(near, residuals) || break
        order = isodd(stage) ? axes(A, 2) : reverse(axes(A, 2))
        trial = copy(x)
        moves = 0
        for drive in axes(x, 2)
            near(residuals[drive]) || continue
            column, remaining = view(trial, :, drive), defect[:, drive]
            moves += stage <= 2 ? _verified_single_pass!(column, A, remaining, order) :
                     _verified_pair_pass!(column, A, remaining, order, iseven(stage))
        end
        moves == 0 && continue
        stages += 1
        trial_defect, trial_residuals = beat_verified_residual(A, b, trial)
        _verified_keep_better!(x, defect, residuals, trial, trial_defect, trial_residuals)
    end
    return stages
end

"""Refine the drives that miss `limit` in Float64, with the Float32 factors. Returns `(solution, steps)`.

The matrix, the right-hand side and the limit stay the same. The other drives keep their
Float32 values. `defect` and `residuals` are updated in place and belong to the returned vector.
It goes on only while a step gains at least a factor of two. Only a system too ill-conditioned
for the Float32 factors, with a condition number of about 1e7 in the tests, stays above the limit.
Below that, a strong resonance is accepted, and the residual of the Float32 copy shows it.
"""
function _verified_refine_float64!(A, b, x, factorization, defect, residuals, limit)
    solution = ComplexF64.(x)
    unfinished = findall(residual -> !(residual < limit), residuals)
    steps = 0
    while steps < BEAT_VERIFIED_FLOAT64_STEPS && !isempty(unfinished)
        update = zeros(ComplexF32, size(x))
        scaled, scales = _verified_scaled_defect(defect, unfinished)
        update[:, unfinished] .= scaled
        ldiv!(factorization, update)
        trial = copy(solution)
        for (drive, scale) in zip(unfinished, scales)
            trial[:, drive] .+= scale .* ComplexF64.(view(update, :, drive))
        end
        trial_defect, trial_residuals = beat_verified_residual(A, b, trial)
        steps += 1
        before = copy(residuals)
        _verified_keep_better!(solution, defect, residuals, trial, trial_defect, trial_residuals)
        filter!(drive -> BEAT_VERIFIED_FLOAT64_MARGIN * limit <= residuals[drive] <= before[drive] / 2, unfinished)
    end
    return solution, steps
end

"""Modelled seconds of the Float64 residual check: one pass over the matrix for all drives."""
beat_verified_check_seconds(n::Integer) = BEAT_VERIFIED_CHECK_MATVECS * beat_dense_matvec_seconds(n)

"""
    beat_verified_solve_plan(n, drives; method)

`beat_dense_solve_plan` with the costs of the checked solve. Assembly costs the same for both methods,
so it does not enter. Both sides include one correction and the check after it.
"""
function beat_verified_solve_plan(n::Integer, drives::Integer=1; method::Symbol=beat_dense_solve_method())
    checks = 2 * beat_verified_check_seconds(n)
    return _beat_cheaper_solve(n, drives, method,
        beat_dense_lu_seconds(n, drives) + drives * beat_dense_triangular_seconds(n) + checks,
        BEAT_VERIFIED_GMRES_WORK * beat_gmres_seconds(n, drives) + checks)
end

# The drives in `columns`, as a right-hand side scaled so that a small defect keeps its digits in Float32.
function _verified_scaled_defect(defect, columns)
    scales = [maximum(abs, view(defect, :, drive)) for drive in columns]
    return ComplexF32.(view(defect, :, columns) ./ transpose(scales)), scales
end

"""
    _verified_gmres(matrix, rhs, plan, sweep_state, limit, combination, gmres!)

Solve with the stock GMRES and correct each drive that misses `limit` by solving for its Float64
defect. One unrestarted cycle per solve, whatever `BLAB_BEAT_GMRES_RESTART` says: a further cycle
would work from a Float32 residual, which cannot show what is left. Nothing here accepts an answer that missed; `fallback_reason` is then set.
"""
function _verified_gmres(matrix, rhs, plan, sweep_state, limit, combination, gmres!)
    n, drives = size(rhs)
    allowance = _beat_gmres_allowance(plan, n, drives, time_ns())
    solution = similar(rhs)
    projected = beat_sweep_guess!(solution, matrix, rhs, sweep_state)
    preconditioner = beat_diagonal_preconditioner(matrix)
    first = _beat_gmres_columns!(solution, matrix, rhs, allowance; preconditioner,
        tolerance=_beat_gmres_tolerance(Float32), max_cycles=1, restart=0, gmres!)
    attempt = (; first.iterations, first.residuals, first.termination_reasons, budget=allowance.budget,
        warm_start_used=_beat_warm_starts(projected, first.iterations))
    stopped(reason; initial=Float64[], corrections=0) =
        (; solution, attempt, initial, corrections, defect=nothing, residuals=initial, fallback_reason=reason)
    first.fallback_reason === nothing || return stopped(first.fallback_reason)
    defect, residuals = beat_verified_residual(matrix, rhs, solution)
    initial, corrections = copy(residuals), 0
    while corrections < BEAT_VERIFIED_CORRECTIONS
        missed = findall(residual -> !(residual < limit), residuals)
        isempty(missed) && break
        all(isfinite, residuals) || return stopped(:residual_check; initial, corrections)
        scaled, scales = _verified_scaled_defect(defect, missed)
        update = zeros(ComplexF32, size(scaled))
        # Aim at half the limit for the worst drive.
        tolerance = clamp(limit / (2 * maximum(view(residuals, missed))), eps(Float32), BEAT_VERIFIED_GMRES_LOOSEST)
        step = _beat_gmres_columns!(update, matrix, scaled, allowance;
            preconditioner, tolerance, max_cycles=1, restart=0, gmres!)
        attempt.iterations[missed[1:length(step.iterations)]] .+= step.iterations
        step.fallback_reason === nothing || return stopped(step.fallback_reason; initial, corrections)
        trial = copy(solution)
        trial[:, missed] .= ComplexF32.(view(solution, :, missed) .+ transpose(scales) .* ComplexF64.(update))
        trial_defect, trial_residuals = beat_verified_residual(matrix, rhs, trial)
        corrections += 1
        before = maximum(residuals)
        _verified_keep_better!(solution, defect, residuals, trial, trial_defect, trial_residuals)
        # Rounding to Float32 sets a floor. Another correction cannot pass it, the LU route can.
        maximum(residuals) <= before / 2 || break
    end
    all(residual -> residual < limit, residuals) || return stopped(:residual_check; initial, corrections)
    if combination !== nothing
        # What the caller cannot combine is no answer yet: the LU's may do.
        weights = try
            combination(solution)
        catch exception
            exception isa InterruptException && rethrow()
            return stopped(:combined_residual; initial, corrections)
        end
        combined = all(isfinite, weights) && all(residual -> residual < BEAT_VERIFIED_COMBINED_LIMIT,
            _verified_relative(defect * weights, ComplexF64.(rhs) * weights))
        combined || return stopped(:combined_residual; initial, corrections)
    end
    return (; solution, attempt, initial, corrections, defect, residuals, fallback_reason=nothing)
end

"""
    beat_solve_verified_system(matrix, rhs; frequency, limit, method, sweep_state, combination)

Solve every drive with one Float32 LU, or with GMRES where `beat_verified_solve_plan` finds it
cheaper, and return only if each drive's Float64 relative residual is below `limit`.
If GMRES stops early or its answer misses the limit, the LU solves the same system from the start.
Only the LU route throws `BeatVerifiedSolveError`, so GMRES never refuses a frequency.

The solution is ComplexF32, or ComplexF64 if a drive needed the Float64 refinement.
Then the residuals belong to the Float64 values, and `float32_copy_residuals`, otherwise
empty, to their Float32 copy.
`matrix` and `rhs` are not changed, so the fallback needs no copy beyond the one the LU always makes.
`sweep_state` is as for `beat_solve_dense_system`; only answers that passed enter it.
`combination` maps a solution to the weights of its combined drives. A GMRES answer must also keep
the combined residual below its limit, and one for which `combination` throws goes to the LU. The caller checks the returned answer's combination itself.
The report has the fields of `beat_solve_dense_system`'s report, and `verification`.
`gmres!` can be replaced in tests.
"""
function beat_solve_verified_system(matrix::StridedMatrix{ComplexF32}, rhs::StridedMatrix{ComplexF32};
                                    frequency::Real=NaN, limit::Real=beat_verified_residual_limit(),
                                    method::Symbol=beat_dense_solve_method(), sweep_state=nothing,
                                    combination=nothing, gmres!::G=beat_gmres!) where {G}
    started = time_ns()
    n, drives = size(rhs)
    n > 0 && drives > 0 && size(matrix) == (n, n) ||
        throw(DimensionMismatch("a verified solve needs a square system and at least one drive"))
    fail(what, residuals=Float64[]) = throw(BeatVerifiedSolveError(
        Float64(frequency), what, residuals, Float64(limit), _VERIFIED_MESH_ADVICE))
    _verified_all_finite(matrix) && _verified_all_finite(rhs) ||
        fail("the assembled system contains NaN or infinite values.")
    plan = _beat_dense_sweep_plan(beat_verified_solve_plan(n, drives; method), sweep_state, frequency)
    tried = plan.method === :gmres ? _verified_gmres(matrix, rhs, plan, sweep_state, limit, combination, gmres!) : nothing
    solved = tried !== nothing && tried.fallback_reason === nothing
    fell_back = tried !== nothing && !solved
    fell_back && _beat_warn_gmres_fallback(plan, tried.fallback_reason, tried.attempt.iterations,
        isempty(tried.residuals) ? tried.attempt.residuals : tried.residuals)
    answer = solved ? (; tried.solution, tried.defect, tried.residuals, tried.initial, tried.corrections,
                         rounding_stages=0, float64_steps=0, float32_copy_residuals=Float64[]) :
             _verified_lu(matrix, rhs, limit, fail)
    _beat_record_sweep!(sweep_state, frequency, ComplexF32.(answer.solution), fell_back)
    attempt = tried === nothing ? (; iterations=Int[], residuals=Float32[], termination_reasons=Symbol[],
                                     budget=nothing, warm_start_used=falses(drives)) : tried.attempt
    return answer.solution, (
        plan=plan,
        method=solved ? :gmres : :lu,
        fell_back=fell_back,
        fallback_reason=fell_back ? tried.fallback_reason : nothing,
        iterations=attempt.iterations,
        relative_residuals=solved ? Float32.(answer.residuals) : attempt.residuals,
        termination_reasons=attempt.termination_reasons,
        iteration_budget=attempt.budget,
        warm_start_used=attempt.warm_start_used,
        tolerance=_beat_gmres_tolerance(Float32),
        seconds=(time_ns() - started) / 1e9,
        verification=(; limit=Float64(limit), initial_residuals=answer.initial, returned_residuals=answer.residuals,
            answer.corrections, answer.rounding_stages, answer.float64_steps, answer.float32_copy_residuals,
            answer.defect, rhs=copy(rhs),
            gmres_residuals=fell_back ? tried.residuals : nothing,
            gmres_corrections=fell_back ? tried.corrections : nothing),
    )
end

# The LU route, or `fail`.
function _verified_lu(matrix, rhs, limit, fail)
    factorization = lu!(copy(matrix); check=false)
    issuccess(factorization) || fail("the system is singular, so it has no unique solution.")
    solution = factorization \ rhs
    defect, residuals = beat_verified_residual(matrix, rhs, solution)
    initial = copy(residuals)
    missed(values) = any(value -> !(value < limit), values)
    corrections = 0
    while corrections < BEAT_VERIFIED_CORRECTIONS && missed(residuals)
        all(isfinite, residuals) || fail("the LU solution contains NaN or infinite values.", residuals)
        update = ComplexF32.(defect)
        for drive in axes(rhs, 2)
            residuals[drive] < limit && fill!(view(update, :, drive), 0)
        end
        ldiv!(factorization, update)
        trial = solution .+ update
        trial_defect, trial_residuals = beat_verified_residual(matrix, rhs, trial)
        corrections += 1
        _verified_keep_better!(solution, defect, residuals, trial, trial_defect, trial_residuals) || break
    end
    rounding_stages = missed(residuals) ? _verified_adjust_rounding!(matrix, rhs, solution, defect, residuals, limit) : 0
    float64_steps, float32_copy_residuals = 0, Float64[]
    if missed(residuals) && all(isfinite, residuals)
        solution, float64_steps = _verified_refine_float64!(matrix, rhs, solution, factorization, defect, residuals, limit)
        float32_copy_residuals = last(beat_verified_residual(matrix, rhs, ComplexF32.(solution)))
    end
    missed(residuals) && fail("the residual is still above the limit after $corrections corrections and " *
        "$float64_steps Float64 steps.", residuals)
    return (; solution, defect, residuals, initial, corrections, rounding_stages, float64_steps, float32_copy_residuals)
end

"""The verified solve's own diagnostics, under one key so that an ordinary result never changes."""
function beat_verified_solve_diagnostics(report; combined_residuals=nothing)
    checked = report.verification
    diagnostics = Dict{String,Any}(
        "limit" => checked.limit,
        "$(report.method)_relative_residuals" => checked.initial_residuals,
        "returned_relative_residuals" => checked.returned_residuals,
        "corrections" => checked.corrections,
        "rounding_stages" => checked.rounding_stages,
    )
    if !isempty(checked.float32_copy_residuals)
        # The residuals above belong to the Float64 pressure. Fields and boundary pressure use its Float32 copy.
        diagnostics["float64_steps"] = checked.float64_steps
        diagnostics["float32_copy_relative_residuals"] = checked.float32_copy_residuals
    end
    if report.fell_back
        # What GMRES had reached when the LU took over. Empty if it stopped before the check.
        diagnostics["gmres_relative_residuals"] = _beat_json_residuals(checked.gmres_residuals)
        diagnostics["gmres_corrections"] = checked.gmres_corrections
    end
    combined_residuals === nothing || (diagnostics["combined_relative_residuals"] = combined_residuals)
    return diagnostics
end
