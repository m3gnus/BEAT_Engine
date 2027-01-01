# The static near correction on the assembly routes.
#
# `near_correction_static_selection` picks the face pairs P that BEAT's fixed
# rules get wrong and `build_near_correction_static_moments` integrates them
# once per request. This file is what every assembly route shares to use them:
#
#   1. Exclude. The regular pass skips every pair of P (identity and image
#      transforms alike), and the order-4 Duffy caches lose P's touching pairs
#      (`near_correction_static_filter_singular_cache`). A pair of P therefore
#      reaches the operators from nowhere else.
#   2. Add. At each frequency the moment cache rebuilds P's blocks by
#      contraction and the route scatters them, before BEAT's symmetry row
#      weights, in the form it assembles: the four operators
#      (`near_correction_static_add_operators!`), the fused Burton-Miller
#      system (`near_correction_static_add_burton_miller!`), or the retained
#      A and -C of the combined coupled assembly
#      (`near_correction_static_add_combined!`).
#
# The CPU passes look exclusions up in per-test sorted trial lists; the Metal
# kernels read one bit per (test, trial) pair from a per-transform bitmap
# (`near_correction_static_bitmap_words`). With no plan, or a plan of zero
# pairs, every route assembles exactly what it did before.

export NearCorrectionStaticPlan,
    build_near_correction_static_plan,
    near_correction_static_excluded,
    near_correction_static_filter_singular_cache,
    near_correction_static_add_operators!,
    near_correction_static_add_burton_miller!,
    near_correction_static_add_combined!,
    near_correction_static_diagnostics,
    NEAR_CORRECTION_SCHEMES

"""The near-correction schemes the assembly routes implement."""
const NEAR_CORRECTION_SCHEMES = ("static",)

const _NEAR_STATIC_NONE = Int32[]

"""One pair's contracted blocks, as `near_correction_static_blocks` returns them."""
const NearCorrectionStaticBlocks = NamedTuple{(:single_layer, :double_layer, :adjoint_double_layer, :hypersingular),
    Tuple{SVector{3,ComplexF64},SMatrix{3,3,ComplexF64,9},SVector{3,ComplexF64},SMatrix{3,3,ComplexF64,9}}}

"""Everything the assembly routes need for one request's static near correction.

`excluded[t][i]` lists, sorted, the trial faces j whose pair (i, j) under
transform t is in P; transform 1 is the identity and transform 1 + m is
`symmetry_image_transforms(symmetry_mode)[m]`, the order every assembly cache
holds its images in.
"""
struct NearCorrectionStaticPlan
    moments::NearCorrectionStaticMoments
    symmetry_mode::Symbol
    face_count::Int
    excluded::Vector{Vector{Vector{Int32}}}
    selection_seconds::Float64
    # Contracted-block buffers reused across frequencies (`_near_static_foreach_block`); a
    # pool rather than one buffer, because a sweep pipeline assembles on a producer task.
    block_buffers::Vector{Vector{NearCorrectionStaticBlocks}}
    block_lock::ReentrantLock
end

"""Build the selection, the moment cache and the exclusion lists for one request.

`k_max` is the largest |k| any frequency of the request will assemble at.
The thresholds pass through to `near_correction_static_selection`; the tier 1
split defaults to 0.1 and 0.15, pulled down to the band limits when those are
smaller.
"""
function build_near_correction_static_plan(
    mesh::BoundaryMesh{T}, symmetry_mode; k_max::Real,
    separation::Real=NEAR_STATIC_DEFAULT_SEPARATION, singular_closeness::Real=NEAR_STATIC_DEFAULT_SINGULAR_CLOSENESS,
    tier1_separation::Real=min(NEAR_STATIC_TIER1_SEPARATION, separation),
    tier1_closeness::Real=min(NEAR_STATIC_TIER1_CLOSENESS, singular_closeness),
    threaded::Bool=true,
) where {T<:AbstractFloat}
    mode = normalized_symmetry_mode(symmetry_mode)
    selection_seconds = @elapsed selection = near_correction_static_selection(
        mesh, mode; separation=separation, singular_closeness=singular_closeness,
        tier1_separation=tier1_separation, tier1_closeness=tier1_closeness,
    )
    expected = SymmetryTransform[symmetry_transforms(mode; include_identity=true)...]
    selection.transforms == expected || error("near_correction_static_plan: selection transforms are out of order.")
    moments = build_near_correction_static_moments(mesh, selection; k_max=k_max, threaded=threaded)
    face_count = length(mesh.faces)
    excluded = [[Int32[] for _ in 1:face_count] for _ in eachindex(selection.transforms)]
    for pair in selection.pairs
        push!(excluded[pair.transform][pair.test_index], Int32(pair.trial_index))
    end
    for lists in excluded, list in lists
        sort!(list)
        allunique(list) || error("near_correction_static_plan: a pair of P is listed twice.")
    end
    return NearCorrectionStaticPlan(
        moments, mode, face_count, excluded, selection_seconds, Vector{NearCorrectionStaticBlocks}[], ReentrantLock(),
    )
end

near_correction_static_pair_count(plan::NearCorrectionStaticPlan) = length(plan.moments.selection.pairs)

# Skip mode corrects k * reach up to this. Measured on a 0.5 m horn with a 5 mm wall, the standard
# equation gains 1.3 dB at 140 Hz and 0.08 dB or less from 2 kHz on (k * reach = 3.8), while the
# moments double in size and take half as long again up to the real band's 12.
const NEAR_STATIC_SKIP_BAND = 4.0
# The gain depends on the body and its wall, not on the panels, so one large panel must not
# end the correction early: it goes on to this |k| (2 kHz in air) where the real band allows.
const NEAR_STATIC_SKIP_LEAST_K = 37.0

"""The largest |k| skip mode corrects on `mesh`, Inf without pairs."""
function near_correction_static_skip_k(mesh::BoundaryMesh, symmetry_mode; separation, singular_closeness, tier1_separation, tier1_closeness)
    selection = near_correction_static_selection(mesh, normalized_symmetry_mode(symmetry_mode);
        separation, singular_closeness, tier1_separation, tier1_closeness)
    isempty(selection.pairs) && return Inf
    reach = maximum(selection.pairs) do pair
        test, trial, _, _, _ = _near_static_pair_faces(mesh, selection, pair)
        maximum(norm(a - b) for a in test, b in trial)
    end
    return min(NEAR_STATIC_REAL_BAND_LIMIT / reach * (1 - 1.0e-9), max(NEAR_STATIC_SKIP_BAND / reach, NEAR_STATIC_SKIP_LEAST_K))
end

"""The sorted trial faces excluded for `test_index` under transform `transform_index` (1 = identity)."""
near_correction_static_excluded(::Nothing, transform_index::Int, test_index::Int) = _NEAR_STATIC_NONE
near_correction_static_excluded(plan::NearCorrectionStaticPlan, transform_index::Int, test_index::Int) =
    @inbounds plan.excluded[transform_index][test_index]

near_correction_static_excluded(lists::Vector{Vector{Vector{Int32}}}, transform_index::Int, test_index::Int) =
    @inbounds lists[transform_index][test_index]

"""The plan's exclusion lists re-indexed to the positions of `faces`, for a pass whose trial
data holds only those faces (the large-panel correction's classes): per transform (1 =
identity) and test face, the sorted positions in `faces` of the trial faces of P. `nothing`
without a plan.
"""
near_correction_static_excluded_positions(::Nothing, faces, transform_count::Int) = nothing
function near_correction_static_excluded_positions(plan::NearCorrectionStaticPlan, faces, transform_count::Int)
    transform_count == length(plan.excluded) || error(
        "The static near correction was prepared for $(length(plan.excluded)) symmetry transforms, but the pass " *
        "assembles $(transform_count). Prepare it for the same symmetry.",
    )
    position = zeros(Int32, plan.face_count)
    for (local_index, face) in enumerate(faces)
        position[face] = Int32(local_index)
    end
    return [
        [
            begin
                local_list = Int32[position[trial] for trial in list if position[trial] != 0]
                isempty(local_list) ? _NEAR_STATIC_NONE : sort!(local_list)
            end
            for list in lists
        ]
        for lists in plan.excluded
    ]
end

@inline function _near_static_skip(list::Vector{Int32}, trial_index::Integer)
    isempty(list) && return false
    lo = 1
    hi = length(list)
    target = Int32(trial_index)
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        value = list[mid]
        value == target && return true
        value < target ? (lo = mid + 1) : (hi = mid - 1)
    end
    return false
end

"""Refuse a plan that does not describe the mesh, symmetry and element set being assembled."""
function _near_static_check(plan::NearCorrectionStaticPlan, mesh::BoundaryMesh, symmetry_mode::Symbol, indices)
    plan.face_count == length(mesh.faces) || error(
        "The static near correction was prepared for $(plan.face_count) faces, but the mesh being assembled has " *
        "$(length(mesh.faces)). Prepare it for this mesh.",
    )
    plan.symmetry_mode == normalized_symmetry_mode(symmetry_mode) || error(
        "The static near correction was prepared for symmetry $(plan.symmetry_mode), but the assembly uses " *
        "$(normalized_symmetry_mode(symmetry_mode)). Prepare it for the same symmetry.",
    )
    (length(indices) == plan.face_count && all(i -> indices[i] == i, eachindex(indices))) || error(
        "The static near correction assembles every face of the mesh; a partial element set cannot use it. " *
        "Assemble all faces, or turn the static near correction off.",
    )
    return nothing
end
_near_static_check(::Nothing, mesh, symmetry_mode, indices) = nothing

"""The plan an assembly uses: the one passed, else its cache's (CPU or Metal assembly cache).

Refuses a plan that differs from the one the cache's image singular caches
were filtered for.
"""
function _near_static_resolve(near_static, cache)
    cache === nothing && return near_static
    near_static === nothing && return cache.near_static
    cache.near_static === near_static || error(
        "The assembly cache was prepared for a different static near correction than the one requested. " *
        "Build the cache with the same plan (near_static=plan).",
    )
    return near_static
end

"""Refuse the static plan together with the tensor near-pair caches (both would correct the same pairs)."""
function _near_static_require_alone(near_static, near_caches...)
    near_static !== nothing && any(cache -> cache !== nothing, near_caches) && error(
        "The static near correction replaces the tensor near-pair correction; pass one of them, not both.",
    )
    return nothing
end

"""Refuse a plan on an assembly that skips the singular corrections: P's touching
pairs would be added while the rest of the touching pairs are left out."""
function _near_static_require_singular(near_static, skip_singular::Bool)
    near_static !== nothing && skip_singular && error(
        "The static near correction replaces part of the singular corrections, so it needs them assembled. " *
        "Assemble with skip_singular=false, or turn the static near correction off.",
    )
    return nothing
end

"""Refuse a device singular cache passed without the host cache it was built from: the
assembly can only check the host cache for pairs of P (Metal's four-operator and fused routes)."""
function _near_static_require_host_singular(near_static, device_singular_cache, singular_cache)
    (near_static === nothing || device_singular_cache === nothing || singular_cache !== nothing) || error(
        "With the static near correction, pass the host singular cache the device singular cache was built " *
        "from (filtered for the plan), so the assembly can check it.",
    )
    return nothing
end

"""A singular cache without the pairs of P under `transform_index` (1 = identity).

Works on `SingularCorrectionCache` and on the CPU image caches (anything with
`pairs_by_test`, `rules` and `pair_count`); rules are kept as they are. With
no plan, or nothing to remove, the cache is returned unchanged.
"""
near_correction_static_filter_singular_cache(cache, ::Nothing, transform_index::Int=1) = cache

function _near_static_filtered_pairs(cache, plan::NearCorrectionStaticPlan, transform_index::Int)
    lists = plan.excluded[transform_index]
    removed = 0
    for (test_index, pairs) in enumerate(cache.pairs_by_test)
        list = lists[test_index]
        isempty(list) && continue
        removed += count(pair -> _near_static_skip(list, pair.trial_index), pairs)
    end
    removed == 0 && return nothing
    pairs_by_test = [
        isempty(lists[test_index]) ? pairs :
        filter(pair -> !_near_static_skip(lists[test_index], pair.trial_index), pairs)
        for (test_index, pairs) in enumerate(cache.pairs_by_test)
    ]
    return pairs_by_test, cache.pair_count - removed
end

function near_correction_static_filter_singular_cache(
    cache::SingularCorrectionCache{T}, plan::NearCorrectionStaticPlan, transform_index::Int=1,
) where {T}
    filtered = _near_static_filtered_pairs(cache, plan, transform_index)
    filtered === nothing && return cache
    pairs_by_test, pair_count = filtered
    pairs = SingularCorrectionPair{T}[pair for pairs in pairs_by_test for pair in pairs]
    return SingularCorrectionCache(pairs_by_test, pairs, cache.rules, cache.curls, pair_count)
end

"""Refuse a singular cache that still holds a pair of P (the route would add that pair twice)."""
function _near_static_check_singular_cache(cache, plan::NearCorrectionStaticPlan, transform_index::Int, label::AbstractString)
    lists = plan.excluded[transform_index]
    for (test_index, pairs) in enumerate(cache.pairs_by_test)
        list = lists[test_index]
        isempty(list) && continue
        any(pair -> _near_static_skip(list, pair.trial_index), pairs) && error(
            "The $(label) singular cache still integrates pairs the static near correction replaces. Build it " *
            "with near_correction_static_filter_singular_cache for the same plan.",
        )
    end
    return nothing
end
_near_static_check_singular_cache(cache, ::Nothing, transform_index, label) = nothing

# ---------------------------------------------------------------------------
# Contracted blocks and the three scatters.

# Most buffers a plan keeps: the sweep thread and one pipeline producer.
const _NEAR_STATIC_KEPT_BUFFERS = 2

"""Contract every pair of P at signed wavenumber `k` (threaded) into `blocks`, one tuple per pair."""
function _near_static_contract!(blocks::Vector{NearCorrectionStaticBlocks}, plan::NearCorrectionStaticPlan, k::Number;
    threaded::Bool=true)
    count = length(blocks)
    kk = _near_static_wavenumber(k)
    if threaded && Threads.nthreads() > 1 && count > 256
        Threads.@threads for index in 1:count
            @inbounds blocks[index] = near_correction_static_blocks(plan.moments, index, kk)
        end
    else
        for index in 1:count
            @inbounds blocks[index] = near_correction_static_blocks(plan.moments, index, kk)
        end
    end
    return blocks
end

"""Contract P at signed wavenumber `k` and call `f(rows, columns, dp0, block)` for every pair:
the test face's P1 rows, the trial face's P1 columns and DP0 column, and its four blocks.
Returns how many pairs `f` received.

The block buffer comes from the plan's pool and goes back to it, so a sweep does
not allocate one per frequency (26 MB on a 67,688-pair plan); concurrent callers
(a pipeline producer and the sweep) each take their own."""
function _near_static_foreach_block(f, plan::NearCorrectionStaticPlan, p1_space::P1Space, dp0_space::DP0Space, k::Number)
    count = near_correction_static_pair_count(plan)
    count == 0 && return 0
    blocks = lock(plan.block_lock) do
        isempty(plan.block_buffers) ? Vector{NearCorrectionStaticBlocks}(undef, count) : pop!(plan.block_buffers)
    end
    applied = 0
    try
        _near_static_contract!(blocks, plan, k)
        @inbounds for (index, pair) in enumerate(plan.moments.selection.pairs)
            f(p1_space.local_to_global[pair.test_index], p1_space.local_to_global[pair.trial_index],
              dp0_space.local_to_global[pair.trial_index], blocks[index])
            applied += 1
        end
    finally
        lock(plan.block_lock) do
            length(plan.block_buffers) < _NEAR_STATIC_KEPT_BUFFERS && push!(plan.block_buffers, blocks)
        end
    end
    return applied
end

"""Add P's blocks at signed wavenumber `k` to the four operators (standard, untransposed storage).

`single_layer` and `adjoint_double_layer` are P1 x DP0, `double_layer` and
`hypersingular` P1 x P1, as `_beat_cpu_accumulate_pair!` writes them. Call it
after the regular and singular passes and before the symmetry row weights.
"""
function near_correction_static_add_operators!(
    operators, plan::NearCorrectionStaticPlan, p1_space::P1Space, dp0_space::DP0Space, k::Real,
)
    C = eltype(operators.double_layer)
    single, double, adjoint, hyper = operators.single_layer, operators.double_layer,
        operators.adjoint_double_layer, operators.hypersingular
    return _near_static_foreach_block(plan, p1_space, dp0_space, k) do rows, columns, dp0, block
        @inbounds for i in 1:3
            row = rows[i]
            single[row, dp0] += C(block.single_layer[i])
            adjoint[row, dp0] += C(block.adjoint_double_layer[i])
            for j in 1:3
                double[row, columns[j]] += C(block.double_layer[i, j])
                hyper[row, columns[j]] += C(block.hypersingular[i, j])
            end
        end
    end
end

# The Burton-Miller combination of one pair: lhs -D + eta H (3x3) and the
# right-hand-side block -S - eta K' (3x1), as the fused kernels form them
# (`_beat_cpu_bm_pair_blocks`), in the destination's element type.
function _near_static_foreach_bm_block(f, plan, p1_space, dp0_space, k, coupling, ::Type{C}) where {C}
    eta = ComplexF64(coupling)
    return _near_static_foreach_block(plan, p1_space, dp0_space, k) do rows, columns, dp0, block
        lhs = C.(-block.double_layer + eta * block.hypersingular)
        rhs = C.(-block.single_layer - eta * block.adjoint_double_layer)
        f(rows, columns, dp0, lhs, rhs)
    end
end

"""Add P's Burton-Miller blocks to a fused system: `lhs += -D + eta H`, `rhs += (-S - eta K') q`.

`q_neumann` is DP0 x drives; `coupling` is `burton_miller_coupling(k)` at the
same signed `k`. Before the symmetry row weights and the identity blocks. The
scatter is the fused regular pass's own (`_beat_cpu_bm_scatter!`).
"""
function near_correction_static_add_burton_miller!(
    lhs, rhs, q_neumann, plan::NearCorrectionStaticPlan, p1_space::P1Space, dp0_space::DP0Space, k::Real, coupling,
)
    return _near_static_foreach_bm_block(plan, p1_space, dp0_space, k, coupling, eltype(lhs)) do rows, columns, dp0, a, c
        _beat_cpu_bm_scatter!(lhs, rhs, q_neumann, rows, columns, dp0, a, c, Val(false))
    end
end

"""Add P's blocks to the combined coupled assembly's retained A and -C.

`a += -D + eta H` (P1 x P1) and `negative_c += -S - eta K'` (P1 x DP0): the
combined kernels hold -C until the row weighting flips its sign, so this adds
-dC. Before that step.
"""
function near_correction_static_add_combined!(
    a, negative_c, plan::NearCorrectionStaticPlan, p1_space::P1Space, dp0_space::DP0Space, k::Real, coupling,
)
    return _near_static_foreach_bm_block(plan, p1_space, dp0_space, k, coupling, eltype(a)) do rows, columns, dp0, lhs, rhs
        @inbounds for i in 1:3
            negative_c[rows[i], dp0] += rhs[i]
            for j in 1:3
                a[rows[i], columns[j]] += lhs[i, j]
            end
        end
    end
end

# ---------------------------------------------------------------------------
# The Metal bitmap: one bit per ordered (test, trial) face pair and transform.

"""Words per bitmap row (one row per test face, one bit per trial face)."""
near_correction_static_bitmap_row_words(face_count::Int) = cld(face_count, 32)

"""Host bitmap words for transform `transform_index` (1 = identity): bit (j-1)%32 of word
`(i-1)*row_words + (j-1)÷32 + 1` is set when pair (i, j) is in P."""
function near_correction_static_bitmap_words(plan::NearCorrectionStaticPlan, transform_index::Int)
    row_words = near_correction_static_bitmap_row_words(plan.face_count)
    Int64(row_words) * plan.face_count < typemax(Int32) || error(
        "The static near correction's Metal bitmap supports meshes of up to about 262,000 faces; this mesh has " *
        "$(plan.face_count). Turn the static near correction off, or use BEAT CPU.",
    )
    words = zeros(UInt32, max(1, row_words * plan.face_count))
    for (test_index, list) in enumerate(plan.excluded[transform_index])
        for trial in list
            j = Int(trial) - 1
            word = (test_index - 1) * row_words + (j >> 5) + 1
            words[word] |= UInt32(1) << (j & 31)
        end
    end
    return words
end

"""Selection and build diagnostics, for the result's provenance."""
function near_correction_static_diagnostics(plan::NearCorrectionStaticPlan)
    moments = plan.moments
    selection = moments.selection
    counts = near_correction_static_counts(selection)
    return Dict{String,Any}(
        "scheme" => "static",
        "separation" => selection.separation,
        "singular_closeness" => selection.singular_closeness,
        "tier1_separation" => selection.tier1_separation,
        "tier1_closeness" => selection.tier1_closeness,
        "pairs" => counts,
        "k_max" => moments.k_max,
        "max_terms" => isempty(moments.terms) ? 0 : maximum(moments.terms),
        "selection_s" => plan.selection_seconds,
        "build_s" => moments.build_seconds,
        "tier1_unconverged" => moments.tier1_unconverged,
    )
end

"""Refuse a plan with a near pair whose integral did not converge. Ordinary solves only report the count."""
near_correction_static_require_converged(::Nothing) = nothing
function near_correction_static_require_converged(plan::NearCorrectionStaticPlan)
    count = plan.moments.tier1_unconverged
    count == 0 || error(
        "The near correction did not converge for $count pair(s) of nearly touching triangles, so a verified solve " *
        "cannot use it. Check the mesh for walls that touch, cross or lie on top of each other, or turn " *
        "metal_verified_solve off to solve with the remaining error.",
    )
    return nothing
end

# ---------------------------------------------------------------------------
# Request options.

const NEAR_STATIC_DEFAULT_SEPARATION = 0.5
const NEAR_STATIC_DEFAULT_SINGULAR_CLOSENESS = 0.3
const NEAR_STATIC_TIER1_SEPARATION = 0.1
const NEAR_STATIC_TIER1_CLOSENESS = 0.15

"""The static near correction's thresholds from `solver_options`, or nothing when it is off.

Keys: `near_correction_enabled` (default false), `near_correction_scheme`
("static", the only scheme the compiled driver implements),
`near_correction_separation` (0.5) and `near_correction_singular_closeness`
(0.3). The tier 1 split (0.1 and 0.15) is fixed and reported in diagnostics;
a smaller band limit pulls it down with it. `near_correction_above_band`
("refuse") refuses a request the moments cannot cover; "skip" corrects only
low frequencies (`near_correction_static_skip_k`) and solves the others
without the correction (exterior solves on the CPU).
"""
function near_correction_static_options(options)
    enabled = get(options, "near_correction_enabled", false)
    enabled isa Bool || error("solver_options.near_correction_enabled must be true or false.")
    enabled || return nothing
    raw_scheme = get(options, "near_correction_scheme", "static")
    raw_scheme isa AbstractString || error("solver_options.near_correction_scheme must be a string: \"static\".")
    scheme = lowercase(strip(String(raw_scheme)))
    scheme in NEAR_CORRECTION_SCHEMES || error(
        "solver_options.near_correction_scheme $(repr(scheme)) is not available in compiled solves; the compiled " *
        "driver implements \"static\". Set near_correction_scheme to \"static\", or turn the near correction off.",
    )
    for key in ("near_correction_cutoff", "near_correction_order")
        haskey(options, key) && error(
            "solver_options.$(key) belongs to the tensor near-pair correction, which compiled solves do not run. " *
            "Remove it; the static scheme takes near_correction_separation and near_correction_singular_closeness.",
        )
    end
    threshold(key, default) = begin
        value = get(options, key, default)
        value isa Real && !(value isa Bool) && isfinite(value) && 0 < value <= 2 || error(
            "solver_options.$(key) must be a number above 0 and at most 2 (default $(default)).",
        )
        Float64(value)
    end
    separation = threshold("near_correction_separation", NEAR_STATIC_DEFAULT_SEPARATION)
    closeness = threshold("near_correction_singular_closeness", NEAR_STATIC_DEFAULT_SINGULAR_CLOSENESS)
    above_band = get(options, "near_correction_above_band", "refuse")
    above_band in ("refuse", "skip") || error("solver_options.near_correction_above_band must be \"refuse\" or \"skip\".")
    skip_above_band = above_band == "skip"
    return (
        separation=separation,
        singular_closeness=closeness,
        tier1_separation=min(NEAR_STATIC_TIER1_SEPARATION, separation),
        tier1_closeness=min(NEAR_STATIC_TIER1_CLOSENESS, closeness),
        skip_above_band=skip_above_band,
    )
end

"""Why `backend` cannot run the static near correction, or nothing (CPU, and Metal's default modes)."""
function near_correction_static_backend_refusal(backend::Symbol)
    backend in (:cuda, :rocm) && return "The static near correction runs on BEAT CPU and BEAT Metal only; " *
        "$(uppercase(String(backend))) does not implement it. Choose CPU or Metal, or turn the near correction off."
    if backend == :metal
        # Metal's own modes are checked by BeatEngineMetalAssembly.jl, included only when Metal loads.
        isdefined(@__MODULE__, :_near_static_metal_modes_refusal) || return "The static near correction on " *
            "Metal needs the Metal backend, which this worker has not loaded. Choose CPU, or turn the near correction off."
        return _near_static_metal_modes_refusal()
    end
    return nothing
end

"""Throw `near_correction_static_backend_refusal(backend)` when there is one."""
function require_near_correction_static_backend(backend::Symbol)
    refusal = near_correction_static_backend_refusal(backend)
    refusal === nothing || error(refusal)
    return nothing
end
