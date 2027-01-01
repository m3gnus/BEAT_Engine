# Electrodynamic transducers behind an infinite baffle and with x_ground, on the
# CPU. Standalone or after runtests.jl.
#
# References: duct modes matched to the radiation impedance of a flanged opening,
# which share nothing with the solver; and a free-space model of every copy and
# image, without symmetry, from the same kernels integrated at order 8.
module ExteriorTransducerBoundaryTests
using Test, StaticArrays, LinearAlgebra, Base64
include(joinpath(@__DIR__, "..", "BeatEngineCompiledDriver.jl"))
include(joinpath(@__DIR__, "exterior_test_helpers.jl"))
include(joinpath(@__DIR__, "exterior_transducer_helpers.jl"))

const LENGTH, RADIUS = 0.1, 0.05
const WALL, PISTON, MOUTH = 1, 2, 3
include(joinpath(@__DIR__, "tube_test_helpers.jl"))

const RHO, C, VOLT = 1.21, 343.0, 2.83
# Light and weakly driven, so that the air's load decides much of the motion.
const RE, LE, BL, MMD, CMS, RMS = 6.0, 0.0005, 3.0, 0.0005, 0.0005, 0.3
const SPEED, CURRENT, LOAD, FIELD = "diaphragm_velocity", "voice_coil_current", "radiation_impedance_matrix", "exterior_pressure"

metric(name; values...) = println("BOUNDARY_METRIC ", JSON.json(merge(Dict{String,Any}("case" => name), Dict(String(k) => v for (k, v) in values))))

# Velocity and current of one driver under `load`, for exp(-i omega t).
function driven(load, omega)
    zm = RMS - im * (omega * MMD - 1 / (omega * CMS))
    ze = RE - im * omega * LE
    u = (BL / ze) * VOLT / (zm + load + BL^2 / ze)
    return u, (VOLT - BL * u) / ze
end

# --- Duct modes in a flanged tube, for exp(-i omega t) ---

# The trapezoidal rule is exact here to rounding once it resolves the argument.
function bessel(order, x)
    count = 40 + 2 * ceil(Int, abs(x))
    return sum(cos(order * t - x * sin(t)) for t in range(0, 2pi; length=count + 1)[1:end-1]) / count
end

function gauss_legendre(count)
    off = [i / sqrt(4i^2 - 1) for i in 1:(count - 1)]
    nodes, vectors = eigen(SymTridiagonal(zeros(count), off))
    return nodes, 2 .* vectors[1, :] .^ 2
end

# Zeros of J1, where the modes' radial velocity vanishes at the wall.
function radial_roots(count)
    roots = [0.0]
    for n in 1:(count - 1)
        x = pi * (n + 0.25)
        for _ in 1:20
            x -= bessel(1, x) / ((bessel(0, x) - bessel(2, x)) / 2)
        end
        push!(roots, x)
    end
    return roots
end

"""
A rigid piston of radius `a` moving at 1 m/s a depth `depth` down a flanged
tube: its load in N s/m and the mouth's velocity per mode. `transform` turns
those velocities into the far field.
"""
function flanged_tube(k, a, depth; modes=24)
    omega = k * C
    roots = radial_roots(modes)
    # Hankel transform of mode n over the mouth, through kappa^2.
    function transform(square)
        kappa = max(sqrt(square), 1e-9 / a)
        j1 = bessel(1, kappa * a)
        return [n == 1 ? a * j1 / kappa : a * kappa * j1 / (square - (roots[n] / a)^2) for n in 1:modes]
    end
    # kappa^2 = k^2 - s^2 inside the sound cone and k^2 + s^2 outside it.
    radiation = zeros(ComplexF64, modes, modes)
    nodes, weights = gauss_legendre(40)
    for (x, w) in zip(nodes, weights)
        t = transform(k^2 - (k * (x + 1) / 2)^2)
        radiation .+= (w * k / 2) .* (t .* transpose(t))
    end
    step = 0.5 / a
    for s in (step / 2):step:(1500 / a)
        t = transform(k^2 + s^2)
        radiation .-= (im * step) .* (t .* transpose(t))
    end
    radiation .*= 2 * RHO * omega / a^2
    q = [sqrt(complex(k^2 - (root / a)^2)) for root in roots]
    decay = exp.(im .* q .* depth)
    admittance = q ./ (RHO * omega)
    # p = A exp(iq(z + depth)) + B exp(-iqz): unit piston speed at the bottom,
    # pressure and velocity matched to the half-space at the mouth.
    piston = [Diagonal(admittance) -Diagonal(admittance .* decay)]
    mouth_velocity = [Diagonal(admittance .* decay) -Diagonal(admittance)]
    mouth_pressure = [Diagonal(decay) Matrix(I, modes, modes)]
    rhs = zeros(ComplexF64, 2modes); rhs[1] = 1
    amplitudes = [piston; mouth_pressure-radiation*mouth_velocity] \ rhs
    load = pi * a^2 * (amplitudes[1] + decay[1] * amplitudes[modes+1])
    return (load=load, velocity=mouth_velocity * amplitudes, transform=transform, radiation=radiation)
end

function flanged_far_field(tube, k, distance, sine)
    flow = sum(tube.velocity .* tube.transform((k * sine)^2))
    return -im * RHO * k * C * cis(k * distance) / distance * flow
end

@testset "duct-mode reference gives the textbook baffled piston" begin
    a = RADIUS
    for ka in (0.2, 1.0, 2.5)
        # The first mode is uniform velocity: resistance 1 - J1(2ka)/ka, reactance H1(2ka)/ka.
        x = 2ka
        nodes, weights = gauss_legendre(40)
        struve = 2x / pi * sum(w * pi / 4 * sin(x * cos(pi * (t + 1) / 4)) * sin(pi * (t + 1) / 4)^2 for (t, w) in zip(nodes, weights))
        expected = 1 - bessel(1, x) / ka - im * struve / ka
        @test flanged_tube(ka / a, a, LENGTH; modes=2).radiation[1, 1] / (RHO * C) ≈ expected rtol = 1e-5
    end
    # A tube without depth is the piston itself.
    piston = flanged_tube(1.0 / a, a, 1e-9)
    @test piston.load / (pi * a^2) ≈ piston.radiation[1, 1] rtol = 1e-4
    # The velocity is singular at the mouth's edge, so the modes converge slowly.
    loads = [flanged_tube(20.0, a, LENGTH; modes).load for modes in (6, 12, 24)]
    @test abs(loads[3] - loads[2]) < min(2e-3 * abs(loads[3]), abs(loads[2] - loads[1]) / 2)
end

# --- Requests ---

function boundary_request(path; drivers=[PISTON], symmetry="off", completion=1, orbit=1, fractional=String[], axis=[0.0, 0.0, 1.0],
    wavenumbers, points, baffled=false, options...)
    r = driver_request(path; tags=drivers, backend="cpu")
    for component in r["compiled_system"]["components"]
        merge!(component["parameters"], Dict("re_ohm" => RE, "le_h" => LE, "bl_n_per_a" => BL, "mmd_kg" => MMD,
            "cms_m_per_n" => CMS, "rms_n_s_per_m" => RMS, "motion_axis" => axis, "surface_completion_factor" => completion,
            "physical_driver_orbit_count" => orbit, "fractional_symmetry_axes" => fractional,
            "symmetry_role" => completion > 1 ? "fractional_driver" : "complete_representative"))
    end
    if baffled
        mouth = deepcopy(first(r["compiled_system"]["boundaries"]))
        merge!(mouth, Dict("id" => "boundary:mouth", "name" => "mouth", "kind" => "rigid"))
        mouth["group"]["tag"] = MOUTH
        push!(r["compiled_system"]["boundaries"], mouth)
        r["solver_options"]["infinite_baffle_boundary_id"] = "boundary:mouth"
    end
    r["solver_options"]["symmetry"] = symmetry
    for (name, value) in options
        r["solver_options"][String(name)] = value
    end
    r["excitation_port_ids"] = ["port:$i" for i in eachindex(drivers)]
    r["frequencies_hz"] = [k * C / 2pi for k in wavenumbers]
    r["outputs"][4]["options"]["points_m"] = [collect(Float64, p) for p in points]
    return r
end

function with_mesh(f, mesh)
    mktemp() do path, io
        mesh_file(io, mesh)
        f(path)
    end
end

# The outputs at each frequency, with every driver driven at once.
function solved(mesh; options...)
    with_mesh(mesh) do path
        map(captured(boundary_request(path; options...))) do result
            items = quantities(result)
            Dict(id => id == LOAD ? decoded(items[id]) : sum(decoded(items[id]); dims=1) for id in (SPEED, CURRENT, LOAD, FIELD))
        end
    end
end

# A polygon with the circle's area, so that the piston moves the same volume.
equal_area_radius(around) = (sides = 4around; RADIUS * sqrt(2pi / (sides * sin(2pi / sides))))
tube(around, across, along; depth=LENGTH) = quarter_tube(Float64; around, across,
    rings=range(-depth, 0; length=along + 1), radius=equal_area_radius(around))
const HALF_COPIES = ((1, 1), (1, -1))

@testset "driver in a flanged tube: load, motion and far field against duct modes" begin
    wavenumbers, distance = [6.0, 20.0, 40.0], 60.0
    sines = [0.0, 0.5, 0.9]
    points = [(distance * s, 0, distance * sqrt(1 - s^2)) for s in sines]
    errors = Dict{Any,Float64}()
    for (depth, across, along) in ((LENGTH, 4, 8), (LENGTH, 8, 16), (0.02, 8, 4)), formulation in ("burton_miller", "standard")
        across == 4 || formulation == "burton_miller" || continue
        results = solved(tube(across, across, along; depth); symmetry="xy", completion=4, fractional=["x", "y"],
            wavenumbers, points, baffled=true, formulation)
        for (k, r) in zip(wavenumbers, results)
            expected = flanged_tube(k, RADIUS, depth)
            u, i = driven(expected.load, k * C)
            field = u .* [flanged_far_field(expected, k, distance, s) for s in sines]
            error = (load=abs(only(r[LOAD]) / expected.load - 1), velocity=abs(only(r[SPEED]) / u - 1),
                current=abs(only(r[CURRENT]) / i - 1), field=relative(vec(r[FIELD]), field))
            metric("flanged tube"; depth, across, formulation, k, error...)
            tolerance = across == 4 ? 0.015 : 0.005
            @test all(<(tolerance), error)
            # Ignoring the load, or conjugating it, is far outside the tolerance.
            @test abs(first(driven(0, k * C)) / u - 1) > 4tolerance
            @test abs(only(r[LOAD]) / conj(expected.load) - 1) > 4tolerance
            formulation == "burton_miller" && depth == LENGTH && (errors[(across, k)] = error.load)
        end
    end
    @test all(errors[(8, k)] < 0.6 * errors[(4, k)] for k in wavenumbers)
end

# Worst relative difference over frequencies, per quantity.
function compare(name, actual, expected)
    # The first driver's motion; a full model lists its mirrored twin after it.
    values_of(r, id) = id == FIELD ? r[id] : r[id][:, 1:1]
    worst = Dict(id => maximum(relative(values_of(a, id), values_of(e, id)) for (a, e) in zip(actual, expected)) for id in (SPEED, CURRENT, FIELD))
    worst[LOAD] = maximum(abs(sum(a[LOAD][1, :]) / sum(e[LOAD][1, :]) - 1) for (a, e) in zip(actual, expected))
    metric(name; (Symbol(id) => value for (id, value) in worst)...)
    return maximum(values(worst))
end

shifted(mesh, offset) = BoundaryMesh([v + SVector{3,Float64}(offset) for v in mesh.vertices], mesh.faces, mesh.physical_tags)
flipped(mesh) = BoundaryMesh(mesh.vertices, [(a, c, b) for (a, b, c) in mesh.faces], mesh.physical_tags)
retagged(mesh, pairs...) = BoundaryMesh(mesh.vertices, mesh.faces, replace(mesh.physical_tags, pairs...))

@testset "baffled driver: half, quarter and mirrored pairs match the full model" begin
    # The two meshes group far pairs differently, which alone costs up to 4e-6.
    withenv("BLAB_BEAT_CPU_FAR_PAIRS" => "off") do
        quarter = tube(4, 4, 8)
        full = reflected_tube(quarter)
        common = (wavenumbers=[6.0, 30.0], points=[(0, 0, 1), (0.7, 0.2, 0.7), (-0.7, 0.2, 0.7)], baffled=true, singular_order=8)
        whole = solved(full; common...)
        @test compare("baffle xy", solved(quarter; common..., symmetry="xy", completion=4, fractional=["x", "y"]), whole) < 1e-6
        halved = solved(reflected_tube(quarter, HALF_COPIES); common..., symmetry="x", completion=2, fractional=["x"])
        @test compare("baffle x", halved, whole) < 1e-6
        # Two drivers, two tubes, one baffle: the load includes what the other one radiates.
        near = shifted(full, (0.08, 0, 0))
        mirrored = BoundaryMesh([SVector(-v[1], v[2], v[3]) for v in near.vertices], flipped(near).faces, near.physical_tags)
        pair = solved(join_meshes(near, retagged(mirrored, PISTON => 4)); common..., drivers=[PISTON, 4])
        @test compare("baffle pair", solved(near; common..., symmetry="x", orbit=2), pair) < 1e-6
        @test relative(pair[1][LOAD][1, 1], sum(pair[1][LOAD][1, :])) > 1e-3
        # Tilted motion in the mirror plane loads the driver through its projection.
        tilted = (; common..., axis=[0.0, 1.0, 1.0])
        @test compare("baffle x tilted", solved(reflected_tube(quarter, HALF_COPIES); tilted..., symmetry="x", completion=2, fractional=["x"]),
            solved(full; tilted...)) < 1e-6
        # Both phasor conventions.
        positive = solved(quarter; common..., symmetry="xy", completion=4, fractional=["x", "y"], phasor_convention=POSITIVE_TIME_PHASOR)
        @test all(relative(p[id], conj(w[id])) < 1e-6 for (p, w) in zip(positive, whole) for id in (SPEED, CURRENT, FIELD, LOAD))
    end
end

@testset "separate ports, lined walls, complex k and single precision behind a baffle" begin
    # A driver at the bottom of each of two tubes, of unequal areas; x mirrors both.
    first_tube = shifted(reflected_tube(tube(4, 4, 8)), (0.08, 0, 0))
    second_tube = retagged(shifted(reflected_tube(quarter_tube(Float64; around=4, across=3, rings=range(-LENGTH, 0; length=7), radius=0.04)),
        (0.2, 0, 0)), PISTON => 4)
    with_mesh(join_meshes(first_tube, second_tube)) do path
        request = boundary_request(path; drivers=[PISTON, 4], symmetry="x", orbit=2, wavenumbers=[12.0], points=[(0.3, 0.1, 1.0)],
            baffled=true, formulation="complex_k")
        lined = deepcopy(request["compiled_system"]["boundaries"][1])
        merge!(lined, Dict("id" => "boundary:wall", "name" => "wall", "kind" => "rigid"))
        lined["group"]["tag"] = WALL
        push!(request["compiled_system"]["boundaries"], lined)
        request["solver_options"]["boundary_admittance"] = Dict("boundary:wall" => [0.2, 0.1])
        request["compiled_system"]["components"][2]["parameters"]["mmd_kg"] = 2MMD
        request["excitation_port_ids"] = ["port:2", "port:1"]
        # The same surfaces as unit-velocity sources give the columns to superpose.
        basis = deepcopy(request)
        basis["excitation_port_ids"] = ["port:1", "port:2"]
        for (component, port) in zip(basis["compiled_system"]["components"], basis["compiled_system"]["excitation_ports"])
            component["kind"], port["kind"] = "ideal_velocity_source", "normal_velocity"
            component["parameters"] = Dict("motion_profile" => "rigid_translation", "motion_axis" => [0.0, 0.0, 1.0])
        end
        filter!(o -> !(o["quantity"] in (SPEED, CURRENT)), basis["outputs"])
        both, unit = quantities(only(captured(request))), quantities(only(captured(basis)))
        speeds = decoded(both[SPEED])
        @test abs(speeds[1, 2]) > 10 * abs(speeds[1, 1]) && abs(speeds[2, 1]) > 10 * abs(speeds[2, 2])
        for id in (FIELD, "bem_boundary_pressure", "bem_boundary_neumann")
            @test relative(decoded(both[id]), speeds * decoded(unit[id])) < 1e-11
        end
        # Ideal rows add up both copies of a source; a driver's row is one copy.
        @test relative(2 .* decoded(both[LOAD]), decoded(unit[LOAD])) < 1e-11
        meta = both[LOAD]["metadata"]
        @test meta["row_weights"] == [2.0, 2.0]
        @test meta["effective_volume_area_m2"][1] ≈ 2pi * RADIUS^2 rtol = 1e-10
        @test meta["reciprocity_max_rel"] < 2e-3
        # The network, solved here by hand from the published load.
        omega = 12.0 * C
        zm = [RMS - im * (omega * m - 1 / (omega * CMS)) for m in (MMD, 2MMD)]
        ze = RE - im * omega * LE
        expected = (decoded(both[LOAD]) + Diagonal(zm .+ BL^2 / ze)) \ (BL * VOLT / ze * [0 1; 1 0])
        @test relative(permutedims(speeds), expected) < 1e-11
        request["solver_options"]["precision"] = "float32"
        single = quantities(only(captured(request)))
        for id in (SPEED, CURRENT, LOAD, FIELD)
            @test relative(decoded(single[id]), decoded(both[id])) < 1e-4
        end
    end
end

# --- Half a radiator above the ground ---

"""
The same driver without symmetry: `signs` lists every copy and image, each moving
along the reflected axis. Returns the first copy's load, motion and the field.
"""
function free_space(body, signs, axis, k, points)
    direction = normalize(SVector{3,Float64}(axis))
    bodies = map(enumerate(signs)) do (index, s)
        reflected = BoundaryMesh([v .* SVector(s) for v in body.vertices], body.faces, body.physical_tags)
        m = prod(s) < 0 ? flipped(reflected) : reflected
        BoundaryMesh(m.vertices, m.faces, [tag == PISTON ? 100 + index : tag for tag in m.physical_tags])
    end
    mesh = join_meshes(bodies...)
    motion = [tag > 100 ? dot(mesh.normals[f], direction .* SVector(signs[tag-100])) : 0.0 for (f, tag) in enumerate(mesh.physical_tags)]
    omega = k * C
    p = only(pressure_columns(mesh, [(bem_normal_velocity=motion,)], omega, RHO, C; order=8))
    load = sum(mesh.areas[f] * motion[f] * sum(p[v] for v in mesh.faces[f]) / 3 for f in findall(==(101), mesh.physical_tags))
    u, i = driven(load, omega)
    cache = build_field_evaluation_cache(mesh, tensor_triangle_rule(Float64, 8))
    q = neumann_scale(RHO, omega) .* ComplexF64.(motion)
    field = evaluate_galerkin_field_cpu([SVector{3,Float64}(x) for x in points], mesh, p, q, k, cache)
    return Dict(LOAD => fill(load, 1, 1), SPEED => fill(u, 1, 1), CURRENT => fill(i, 1, 1), FIELD => permutedims(u .* field))
end

# Only the upper half of each sphere moves, so that it also moves air.
patched(mesh) = BoundaryMesh(mesh.vertices, mesh.faces, [n[3] > 0 ? PISTON : WALL for n in mesh.normals])
const ALL_COPIES = ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (-1, -1, 1))

@testset "driver over ground with x_ground against free space without symmetry" begin
    wavenumbers = [2.0, 12.0]
    points = [(0, 0.1, 1), (0.6, 0.3, 0.7), (-0.6, 0.3, 0.7)]
    whole = patched(sphere(0.1, SVector(0.0, 0.0, 0.0), PISTON; refinements=2))
    raised = shifted(cut_mesh(whole, (1,)), (0, 0.15, 0))
    aside = shifted(whole, (0.15, 0.15, 0))
    for axis in ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0])
        common = (; axis, wavenumbers, points, symmetry="x_ground")
        # A driver cut by the mirror plane, its ground image the only other body.
        reference = [free_space(shifted(whole, (0, 0.15, 0)), ((1, 1, 1), (1, -1, 1)), axis, k, points) for k in wavenumbers]
        for assembly in ("direct_system", "operator_matrices")
            halved = solved(raised; common..., completion=2, fractional=["x"], burton_miller_assembly=assembly)
            @test compare("x_ground cut, axis $axis, $assembly", halved, reference) < 1e-4
        end
        # A whole driver with a mirrored twin: three other bodies.
        reference = [free_space(aside, ALL_COPIES, axis, k, points) for k in wavenumbers]
        @test compare("x_ground pair, axis $axis", solved(aside; common..., orbit=2), reference) < 1e-4
    end
    # Copies and areas in the published load, and a source beside the driver.
    with_mesh(join_meshes(aside, retagged(shifted(raised, (0, 0, 0.4)), PISTON => 4))) do path
        r = boundary_request(path; drivers=[PISTON, 4], wavenumbers=[2.0], points, symmetry="x_ground", orbit=2)
        source, port = r["compiled_system"]["components"][2], r["compiled_system"]["excitation_ports"][2]
        source["kind"], port["kind"], source["parameters"] = "ideal_velocity_source", "normal_velocity", Dict{String,Any}()
        items = quantities(only(captured(r)))
        meta = items[LOAD]["metadata"]
        @test meta["row_weights"] == [2.0, 1.0]
        @test meta["surface_completion_factors"] == [1.0, 2.0]
        moving(m, tag, f) = sum(m.areas[i] * f(m.normals[i]) for i in findall(==(tag), m.physical_tags))
        # Two whole drivers, and the two halves of one source; no ground image.
        @test meta["effective_volume_area_m2"] ≈ [2moving(aside, PISTON, n -> n[3]), moving(whole, PISTON, n -> 1.0)] rtol = 1e-12
        @test meta["reciprocity_max_rel"] < 0.01
        z = decoded(items[LOAD])
        omega = 2.0 * C
        u = -z[1, 2] / (z[1, 1] + RMS - im * (omega * MMD - 1 / (omega * CMS)) + BL^2 / (RE - im * omega * LE))
        @test decoded(items[SPEED])[2, 1] ≈ u rtol = 1e-11
    end
    # Standing on the ground, the driver is half a sphere and carries half its load.
    standing = solved(cut_mesh(whole, (1, 2)); wavenumbers, points, symmetry="x_ground", completion=2, fractional=["x"])
    # A floor edge off by rounding closes too, and changes nothing.
    quarter = cut_mesh(whole, (1, 2))
    noisy(height) = BoundaryMesh([iszero(v[2]) ? SVector(v[1], height, v[3]) : v for v in quarter.vertices], quarter.faces, quarter.physical_tags)
    floor(mesh) = solved(mesh; wavenumbers=[2.0], points, symmetry="x_ground", completion=2, fractional=["x"])
    @test only(only(floor(noisy(1e-9)))[LOAD]) ≈ only(first(standing)[LOAD]) rtol = 1e-6
    @test_throws "standing on the ground" floor(noisy(1e-7))
    for (k, r) in zip(wavenumbers, standing)
        expected = free_space(whole, ((1, 1, 1),), (0, 0, 1), k, points)
        error = abs(2 * only(r[LOAD]) / only(expected[LOAD]) - 1)
        metric("x_ground standing"; k, error)
        @test error < 1e-4
        @test only(r[SPEED]) ≈ first(driven(only(expected[LOAD]) / 2, k * C)) rtol = 1e-4
    end
end

@testset "electrical power less the driver's own losses reaches the far field" begin
    distance, polar, around = 40.0, 48, 48
    nodes, weights = gauss_legendre(polar)
    # Directions around the pole `axis`, over the half of the sphere with air in it.
    function hemisphere(axis)
        others = filter(!=(axis), 1:3)
        map(Iterators.product(1:polar, 1:around)) do (i, j)
            c = (nodes[i] + 1) / 2
            s, phi = sqrt(1 - c^2), 2pi * (j - 0.5) / around
            x = zeros(3); x[axis] = c; x[others[1]] = s * cos(phi); x[others[2]] = s * sin(phi)
            (Tuple(distance .* x), distance^2 * weights[i] / 2 * 2pi / around)
        end |> vec
    end
    body = shifted(patched(sphere(0.1, SVector(0.0, 0.0, 0.0), PISTON; refinements=2)), (0.15, 0.15, 0))
    cases = (("baffle", shifted(reflected_tube(tube(6, 6, 12)), (0.08, 0, 0)), 3, (symmetry="x", orbit=2, baffled=true)),
        ("x_ground", body, 2, (symmetry="x_ground", orbit=2)),
        ("x_ground cut", cut_mesh(shifted(body, (-0.15, 0, 0)), (1,)), 2, (symmetry="x_ground", completion=2, fractional=["x"])))
    for (name, mesh, axis, options) in cases
        directions = hemisphere(axis)
        for (k, r) in zip((6.0, 16.0), solved(mesh; options..., wavenumbers=[6.0, 16.0], points=first.(directions)))
            u, i = only(r[SPEED]), only(r[CURRENT])
            drivers = get(options, :orbit, 1)
            supplied = drivers * (real(VOLT * conj(i)) - RE * abs2(i) - RMS * abs2(u)) / 2
            radiated = sum(abs2(p) * last(d) for (p, d) in zip(r[FIELD], directions)) / (2 * RHO * C)
            metric("power, $name"; k, supplied, radiated, error=radiated / supplied - 1)
            @test supplied > 0
            @test radiated ≈ supplied rtol = 0.005
        end
    end
end

@testset "what stays refused" begin
    quarter = tube(4, 4, 4)
    half, full = reflected_tube(quarter, HALF_COPIES), reflected_tube(quarter)
    common = (wavenumbers=[6.0], points=[(0, 0, 1)])
    cut_driver = (symmetry="x", completion=2, fractional=["x"])
    attempt(mesh; options...) = solved(mesh; common..., options...)
    # Across the mirror plane, whether it cuts the driver or only repeats it.
    @test_throws "motion_axis must lie" attempt(half; cut_driver..., baffled=true, axis=[1.0, 0.0, 1.0])
    @test_throws "motion_axis must lie" attempt(shifted(full, (0.1, 0, 0)); symmetry="x", orbit=2, baffled=true, axis=[1.0, 0.0, 1.0])
    sphere_half = shifted(cut_mesh(sphere(0.1, SVector(0.0, 0.0, 0.0), PISTON; refinements=1), (1,)), (0, 0.15, 0))
    ground = (symmetry="x_ground", completion=2, fractional=["x"])
    @test_throws "motion_axis must lie" attempt(sphere_half; ground..., axis=[1.0, 0.0, 1.0])
    whole = shifted(sphere(0.1, SVector(0.0, 0.0, 0.0), PISTON; refinements=1), (0.15, 0.15, 0))
    @test_throws "every active symmetry plane" attempt(whole; symmetry="x_ground", orbit=2, axis=[1.0, 0.0, 0.0])
    # The ground is not a second driver.
    @test_throws "requires 2" attempt(whole; symmetry="x_ground", orbit=4)
    @test_throws "must be active" attempt(sphere_half; symmetry="x_ground", completion=2, fractional=["y"])
    @test_throws "ground plane" attempt(shifted(half, (0, 0.1, 0)); ground..., baffled=true)
    @test_throws "ground plane" attempt(shifted(full, (0, 0.1, 0)); symmetry="ground", baffled=true)
    # Wrong windings: the cavity outward, and a solid inside it inward.
    @test_throws "behind the aperture" attempt(flipped(full); baffled=true)
    solid = sphere(0.02, SVector(0.0, 0.0, -0.05), WALL; refinements=0)
    @test length(attempt(join_meshes(full, solid); baffled=true)) == 1
    @test_throws "outward-wound" attempt(join_meshes(full, flipped(solid)); baffled=true)
    # A tube without its baffle is not a solid.
    @test_throws "outward-wound" attempt(full)
    with_mesh(full) do path
        r = boundary_request(path; common..., baffled=true)
        push!(r["compiled_system"]["components"][1]["boundary_ids"], "boundary:mouth")
        @test_throws "cannot also be a source" solve_request(r)
    end
    with_mesh(full) do path
        r = boundary_request(path; common..., baffled=true)
        r["solver_options"]["boundary_admittance"] = Dict("boundary:mouth" => 0.0)
        @test_throws "absorbing wall" solve_request(r)
    end
    with_mesh(sphere_half) do path
        r = boundary_request(path; common..., ground...)
        r["solver_options"]["bem_backend"] = "cuda"
        @test_throws "needs the CPU backend" solve_request(r)
    end
end

end
