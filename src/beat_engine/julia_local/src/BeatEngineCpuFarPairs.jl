# Fewer quadrature points for well-separated, electrically small pairs.
#
# The six-point rule is needed near the test element and where a panel spans a
# good part of a wavelength. Elsewhere the integrand is almost flat over both
# panels and the three-point rule gives the same entries within the base rule's
# own error, for a quarter of the kernel evaluations.
#
# The choice is made per test element and block of trial elements. Trial
# elements are therefore sorted by size and then by position, so that blocks are
# compact and one long panel does not hold a block of small ones back. A block
# uses the three-point rule when
#
#   gap >= FAR_GAP * h   and   k * h <= FAR_KH
#
# with h the longest edge in the pair of block and test element, and gap the
# distance between their bounding spheres. A gap above zero also keeps every
# touching or image-touching pair on the base rule, whose value the singular
# corrections subtract.

const _BEAT_CPU_FAR_GAP = 2.0
const _BEAT_CPU_FAR_KH = 1.5
const _BEAT_CPU_FAR_RULE_ORDER = 2

"""
    beat_cpu_far_pairs()

Whether CPU solves integrate distant, electrically small pairs with the
three-point rule: `BLAB_BEAT_CPU_FAR_PAIRS`, `off` (default) or `on`.
"""
function beat_cpu_far_pairs()
    value = lowercase(strip(get(ENV, "BLAB_BEAT_CPU_FAR_PAIRS", "off")))
    value in ("on", "off") || error("BLAB_BEAT_CPU_FAR_PAIRS must be on or off; got $(repr(value)).")
    return value == "on"
end

struct BeatCpuFarPairs{T<:AbstractFloat}
    # Trial positions, sorted by size class and then by position.
    order::Vector{Int}
    quadrature::Vector{BeatCpuRegularQuadratureData{T}}
    k::T
end

struct BeatCpuFarBounds{T<:AbstractFloat}
    center::Vector{SVector{3,T}}
    radius::Vector{T}
    edge::Vector{T}
end

_beat_cpu_centroid(element) = sum(element.vertices) / 3

function _beat_cpu_longest_edge(element)
    a, b, c = element.vertices
    return max(norm(a - b), norm(b - c), norm(c - a))
end

# Halve along the longest side until a part fits in one block. Splits fall on
# whole blocks, so that a kernel block never straddles two distant parts.
function _beat_cpu_sort_by_position!(positions, centers)
    block = _BEAT_CPU_REGULAR_BLOCK_SIZE
    length(positions) <= block && return positions
    low = reduce((a, b) -> min.(a, b), (centers[p] for p in positions))
    high = reduce((a, b) -> max.(a, b), (centers[p] for p in positions))
    axis = argmax(high - low)
    sort!(positions; by=p -> (centers[p][axis], p))
    middle = block * cld(length(positions) ÷ 2, block)
    _beat_cpu_sort_by_position!(view(positions, 1:middle), centers)
    _beat_cpu_sort_by_position!(view(positions, (middle + 1):length(positions)), centers)
    return positions
end

# Size classes double in edge length. Classes too small to fill two blocks join
# the next larger one.
function _beat_cpu_far_order(elements, positions)
    isempty(positions) && return Int[]
    centers = [_beat_cpu_centroid(element) for element in elements]
    edges = [_beat_cpu_longest_edge(element) for element in elements]
    smallest = minimum(edges[p] for p in positions)
    smallest > 0 || return collect(Int, positions)
    class_of(p) = floor(Int, log2(edges[p] / smallest))
    ordered = Int[]
    pending = Int[]
    by_class = sort(collect(Int, positions); by=class_of, alg=MergeSort)
    for (i, p) in enumerate(by_class)
        push!(pending, p)
        at_end = i == length(by_class)
        class_ends = at_end || class_of(by_class[i + 1]) != class_of(p)
        if at_end || (class_ends && length(pending) >= 2 * _BEAT_CPU_REGULAR_BLOCK_SIZE)
            append!(ordered, _beat_cpu_sort_by_position!(pending, centers))
            pending = Int[]
        end
    end
    return ordered
end

"""
Far-pair plan for `positions` of `elements`, or `nothing` where the three-point
rule cannot help: `quadrature` must be the six-point base rule.
"""
function BeatCpuFarPairs(elements::Vector{BeatCpuElementData{T}}, quadrature, positions, k::T) where {T<:AbstractFloat}
    isempty(positions) && return nothing
    base = triangle_rule(T, 4)
    first(quadrature).weights == base.weights || return nothing
    k * minimum(_beat_cpu_longest_edge(elements[p]) for p in positions) <= T(_BEAT_CPU_FAR_KH) || return nothing
    rule = triangle_rule(T, _BEAT_CPU_FAR_RULE_ORDER)
    return BeatCpuFarPairs{T}(
        _beat_cpu_far_order(elements, positions), _beat_cpu_element_quadrature(elements, rule), abs(k),
    )
end

function _beat_cpu_element_quadrature(elements::Vector{BeatCpuElementData{T}}, rule) where {T<:AbstractFloat}
    basis = [p1_values(point) for point in rule.points]
    weights = collect(T, rule.weights)
    return [BeatCpuRegularQuadratureData{T}(
        [local_to_global(element.vertices, point) for point in rule.points], basis, weights,
    ) for element in elements]
end

function BeatCpuFarBounds(elements::Vector{BeatCpuElementData{T}}, order) where {T<:AbstractFloat}
    center, radius, edge = SVector{3,T}[], T[], T[]
    block = _BEAT_CPU_REGULAR_BLOCK_SIZE
    for first_position in 1:block:length(order)
        members = view(order, first_position:min(first_position + block - 1, length(order)))
        middle = sum(_beat_cpu_centroid(elements[p]) for p in members) / length(members)
        push!(center, middle)
        push!(radius, maximum(maximum(norm(v - middle) for v in elements[p].vertices) for p in members))
        push!(edge, maximum(_beat_cpu_longest_edge(elements[p]) for p in members))
    end
    return BeatCpuFarBounds{T}(center, radius, edge)
end

# First positions of the blocks to integrate with the base and the coarse rule.
function _beat_cpu_split_blocks!(near::Vector{Int}, far::Vector{Int}, bounds::BeatCpuFarBounds{T}, test_data, k::T) where {T<:AbstractFloat}
    empty!(near)
    empty!(far)
    center = _beat_cpu_centroid(test_data)
    radius = maximum(norm(v - center) for v in test_data.vertices)
    edge = _beat_cpu_longest_edge(test_data)
    for b in eachindex(bounds.center)
        h = max(edge, bounds.edge[b])
        gap = norm(center - bounds.center[b]) - radius - bounds.radius[b]
        is_far = gap >= T(_BEAT_CPU_FAR_GAP) * h && k * h <= T(_BEAT_CPU_FAR_KH)
        push!(is_far ? far : near, (b - 1) * _BEAT_CPU_REGULAR_BLOCK_SIZE + 1)
    end
    return nothing
end

# One trial set, direct or reflected, ready for both rules.
struct BeatCpuFarTrial{T<:AbstractFloat}
    elements::Vector{BeatCpuElementData{T}}
    near::BeatCpuRegularSoA{T}
    far::BeatCpuRegularSoA{T}
    bounds::BeatCpuFarBounds{T}
end

function BeatCpuFarTrial(plan::BeatCpuFarPairs{T}, elements, quadrature, coarse; tables=nothing) where {T<:AbstractFloat}
    near = BeatCpuRegularSoA(elements, quadrature, plan.order; tables)
    return BeatCpuFarTrial{T}(
        elements, near, BeatCpuRegularSoA(elements, coarse, plan.order; tables=near), BeatCpuFarBounds(elements, plan.order),
    )
end

function _beat_cpu_apply_far_trial!(
    apply_test!, plan::BeatCpuFarPairs, trial::BeatCpuFarTrial, test_index, test_data, test_quad, work, skip_adjacent::Bool,
)
    near, far = _beat_cpu_block_lists(work)
    _beat_cpu_split_blocks!(near, far, trial.bounds, test_data, plan.k)
    isempty(near) || apply_test!(test_data, test_quad, trial.elements, trial.near, work, skip_adjacent, near)
    # A far block has no touching element: its gap is positive.
    isempty(far) || apply_test!(test_data, plan.quadrature[test_index], trial.elements, trial.far, work, false, far)
    return nothing
end
