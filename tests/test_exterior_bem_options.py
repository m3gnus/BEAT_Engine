"""Formulations, absorbing walls and infinite baffles through the public client."""

import base64
import cmath
import copy
import json
import math
import os
import struct
from pathlib import Path

import pytest
from test_memory_transport import packed

from beat_engine import EngineWorker, engine_paths
from beat_engine.beat_contract import validate_solve_request
from beat_engine.beat_contract.worker import WorkerCompatibilityError, negotiate_submission

CONTRACT = Path(__file__).resolve().parents[1] / "src/beat_engine/beat_contract"
LENGTH, RADIUS, SOUND_SPEED = 0.2, 0.05, 343.0
OPTIONS = {
    "formulation": "standard",
    "boundary_admittance": {"boundary:mouth": 1.0},
    "infinite_baffle_boundary_id": "boundary:mouth",
}


def quarter_tube(around=4, across=4, along=16):
    """Closed quarter tube with normals inward: wall 1, piston 2, mouth 3."""
    vertices, index, faces, tags = [], {}, [], []

    def vertex(point):
        key = tuple(round(value * 1e7) for value in point)
        if key not in index:
            index[key] = len(vertices)
            vertices.append(point)
        return index[key]

    def triangle(a, b, c, inward, tag):
        ids = [vertex(a), vertex(b), vertex(c)]
        if len(set(ids)) < 3:
            return
        u, v = ([q - p for p, q in zip(a, other)] for other in (b, c))
        normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        if sum(n * i for n, i in zip(normal, inward)) < 0:
            ids[1], ids[2] = ids[2], ids[1]
        faces.append(ids)
        tags.append(tag)

    def at(radius, i, z):
        angle = math.pi / 2 * i / around
        x = 0.0 if i == around else radius * math.cos(angle)
        y = 0.0 if i == 0 else radius * math.sin(angle)
        return (x, y, z)

    for i in range(1, around + 1):
        near, far = at(1, i - 1, 0), at(1, i, 0)
        inward = (-near[0] - far[0], -near[1] - far[1], 0)
        for n in range(along):
            z0, z1 = LENGTH * (n / along - 1), LENGTH * ((n + 1) / along - 1)
            a, b, c, d = at(RADIUS, i - 1, z0), at(RADIUS, i, z0), at(RADIUS, i, z1), at(RADIUS, i - 1, z1)
            triangle(a, b, c, inward, 1)
            triangle(a, c, d, inward, 1)
        for z, direction, tag in ((-LENGTH, 1, 2), (0.0, -1, 3)):
            for n in range(across):
                r0, r1 = RADIUS * n / across, RADIUS * (n + 1) / across
                triangle(at(r0, i - 1, z), at(r1, i - 1, z), at(r1, i, z), (0, 0, direction), tag)
                triangle(at(r0, i - 1, z), at(r1, i, z), at(r0, i, z), (0, 0, direction), tag)
    return vertices, faces, tags


def reflected(mesh, axis):
    """The mesh and its mirror image, sharing the vertices on the mirror plane."""
    vertices, faces, tags = list(mesh[0]), list(mesh[1]), list(mesh[2])
    index = {}
    for i, vertex in enumerate(mesh[0]):
        if vertex[axis] == 0:
            index[i] = i
        else:
            index[i] = len(vertices)
            vertices.append(tuple(-value if a == axis else value for a, value in enumerate(vertex)))
    for (a, b, c), tag in zip(mesh[1], mesh[2]):
        faces.append([index[a], index[c], index[b]])
        tags.append(tag)
    return vertices, faces, tags


def tube_request(mesh_data=None, **options):
    vertices, faces, tags = mesh_data or quarter_tube()
    request = json.loads((CONTRACT / "example-exterior-request.json").read_text())
    system = request["compiled_system"]
    mesh = system["meshes"][0]
    mesh.update(
        file="",
        scale_to_m=1.0,
        mesh_data={
            "schema_version": 1,
            "points": packed("<f8", [len(vertices), 3], [value for vertex in vertices for value in vertex]),
            "cells": [
                {
                    "type": "triangle",
                    "connectivity": packed("<i8", [len(faces), 3], [value for face in faces for value in face]),
                    "physical_tags": packed("<i8", [len(tags)], tags),
                }
            ],
            "physical_names": {"wall": [1, 2], "piston": [2, 2], "mouth": [3, 2]},
        },
    )
    source = system["boundaries"][0]
    for name, tag in (("wall", 1), ("mouth", 3)):
        boundary = copy.deepcopy(source)
        boundary.update(id=f"boundary:{name}", name=name, kind="rigid")
        boundary["group"]["tag"] = tag
        system["boundaries"].append(boundary)
    request["frequencies_hz"] = [330.0]
    request["outputs"][0]["options"]["points_m"] = [[0, 0, 1.0], [0, 0, -1.0]]
    request["outputs"] += [
        {"id": name, "quantity": f"bem_boundary_{name}", "target_ids": [], "options": {}}
        for name in ("pressure", "neumann")
    ]
    request["outputs"][0]["id"] = "field"
    request["solver_options"].update({"symmetry": "xy", "precision": "float64", **options})
    return request, (vertices, faces, tags)


@pytest.fixture
def ready():
    announcement = json.loads((CONTRACT / "worker-v1.json").read_text())
    announcement["backends"] = {"cpu": {"available": True}, "cuda": {"available": True}}
    return announcement


@pytest.mark.parametrize(
    ("name", "options"),
    [
        *((name, {name: value}) for name, value in OPTIONS.items()),
        ("x_ground", {"symmetry": "x_ground"}),
        ("near_correction_above_band", {"near_correction_enabled": True, "near_correction_above_band": "skip"}),
        ("large_panel_kh_limit", {"large_panel_kh_limit": 6}),
    ],
)
def test_option_needs_an_advertising_worker(ready, name, options):
    request, _ = tube_request(**options)
    negotiate_submission(ready, request, "solve")
    cuda = copy.deepcopy(request)
    cuda["solver_options"].update(bem_backend="cuda", precision="float32")
    with pytest.raises(WorkerCompatibilityError, match=name):
        negotiate_submission(ready, cuda, "solve")
    ready.pop("exterior_bem_options")
    with pytest.raises(WorkerCompatibilityError, match=name):
        negotiate_submission(ready, request, "solve")


def test_verified_metal_solve_needs_an_advertising_metal_worker(ready):
    ready["backends"]["metal"] = {"available": True}
    request, _ = tube_request(metal_verified_solve=True, bem_backend="metal", precision="float32")
    negotiate_submission(ready, request, "solve")
    on_cpu = copy.deepcopy(request)
    on_cpu["solver_options"]["bem_backend"] = "cpu"
    with pytest.raises(WorkerCompatibilityError, match="metal_verified_solve"):
        negotiate_submission(ready, on_cpu, "solve")
    ready["exterior_bem_options"].pop("metal")
    with pytest.raises(WorkerCompatibilityError, match="metal_verified_solve"):
        negotiate_submission(ready, request, "solve")
    request["solver_options"]["metal_verified_solve"] = False
    negotiate_submission(ready, request, "solve")


def test_large_panel_limit_works_on_metal(ready):
    ready["backends"]["metal"] = {"available": True}
    request, _ = tube_request(large_panel_kh_limit=4, bem_backend="metal", precision="float32")
    validate_solve_request(request)
    negotiate_submission(ready, request, "solve")
    # Together with the verified solve, whose default it replaces.
    request["solver_options"]["metal_verified_solve"] = True
    validate_solve_request(request)
    negotiate_submission(ready, request, "solve")


def with_driver(request, **parameters):
    """Turn the piston into an electrodynamic transducer moving along z."""
    system = request["compiled_system"]
    system["contract_version"] = 3
    system["components"][0].update(
        kind="electrodynamic_transducer",
        parameters={
            "re_ohm": 6.0,
            "le_h": 0.0005,
            "bl_n_per_a": 3.0,
            "mmd_kg": 0.0005,
            "cms_m_per_n": 0.0005,
            "rms_n_s_per_m": 0.3,
            "motion_axis": [0.0, 0.0, 1.0],
            **parameters,
        },
    )
    system["excitation_ports"][0]["kind"] = "voltage"
    request["outputs"] += [
        {"id": name, "quantity": name, "target_ids": [], "options": {}}
        for name in ("diaphragm_velocity", "voice_coil_current", "radiation_impedance_matrix")
    ]
    return request


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("infinite_baffle_boundary_id", {"infinite_baffle_boundary_id": "boundary:mouth"}),
        ("x_ground", {"symmetry": "x_ground"}),
    ],
)
def test_option_with_drivers_needs_an_advertising_worker(ready, name, options):
    request = with_driver(tube_request(**options)[0])
    negotiate_submission(ready, request, "solve")
    older = copy.deepcopy(ready)
    older.pop("exterior_transducer_options")
    with pytest.raises(WorkerCompatibilityError, match=f"{name}.*electrodynamic_transducer"):
        negotiate_submission(older, request, "solve")
    # Sources keep working there, and so do drivers with the other options.
    negotiate_submission(older, tube_request(**options)[0], "solve")
    negotiate_submission(older, with_driver(tube_request(formulation="standard")[0]), "solve")
    ready["exterior_transducer_options"] = {"cpu": name}
    with pytest.raises(WorkerCompatibilityError, match="invalid exterior_transducer_options"):
        negotiate_submission(ready, request, "solve")


def test_default_formulation_still_works_with_older_workers(ready):
    ready.pop("exterior_bem_options")
    request, _ = tube_request(formulation="burton_miller", boundary_admittance={})
    negotiate_submission(ready, request, "solve")


@pytest.mark.parametrize("damage", [[], {"cpu": "formulation"}, {"cpu": [1]}])
def test_malformed_capability_is_rejected(ready, damage):
    ready["exterior_bem_options"] = damage
    with pytest.raises(WorkerCompatibilityError, match="invalid exterior_bem_options"):
        negotiate_submission(ready, tube_request()[0], "solve")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"formulation": "chief"}, "formulation must be one of"),
        ({"formulation": "complex_k", "complex_k_shift": 0}, "finite and positive"),
        ({"boundary_admittance": {"boundary:wall": -0.1}}, "non-negative real part"),
        ({"boundary_admittance": {"boundary:wall": [0.1]}}, "non-negative real part"),
        ({"boundary_admittance": {"boundary:none": 0.1}}, "unknown boundary"),
        ({"boundary_admittance": {"boundary:source": 0.1}}, "cannot also be"),
        ({"near_correction_above_band": "ignore"}, "must be refuse or skip"),
        ({"complex_k_shift": 0.01}, "requires the complex_k"),
        ({"large_panel_kh_limit": -1}, "large_panel_kh_limit must be"),
        ({"large_panel_kh_limit": True}, "large_panel_kh_limit must be"),
        ({"large_panel_kh_limit": "4"}, "large_panel_kh_limit must be"),
        ({"infinite_baffle_boundary_id": "boundary:mouth", "symmetry": "ground"}, "ground plane"),
        ({"infinite_baffle_boundary_id": "boundary:mouth", "symmetry": "x_ground"}, "ground plane"),
        ({"infinite_baffle_boundary_id": "boundary:none"}, "unknown boundary"),
        ({"infinite_baffle_boundary_id": "boundary:source"}, "cannot also be"),
        ({"metal_verified_solve": 1}, "must be true or false"),
    ],
)
def test_invalid_options_fail_before_reaching_a_worker(options, message):
    with pytest.raises(ValueError, match=message):
        validate_solve_request(tube_request(**options)[0])


@pytest.fixture(scope="module")
def worker():
    julia = os.environ.get("BEAT_TEST_JULIA")
    if not julia:
        pytest.skip("Set BEAT_TEST_JULIA to a Julia executable to run end-to-end solves.")
    paths = engine_paths("cpu")
    process = EngineWorker(
        julia_executable=julia, solver_script=paths.system_solver, julia_threads=4, julia_project=paths.project
    )
    yield process
    process.terminate()


def solve(worker, request):
    events = list(worker.submit(request))
    result = next(event["result"] for event in events if event["type"] == "result")
    arrays = {}
    for quantity in result["quantities"]:
        raw = base64.b64decode(quantity["values"]["content_base64"])
        numbers = struct.unpack(f"<{len(raw) // 8}d", raw)
        arrays[quantity["id"]] = [complex(a, b) for a, b in zip(numbers[::2], numbers[1::2])]
    return arrays, result["diagnostics"]


def panel_values(mesh, arrays, tag):
    vertices, faces, tags = mesh
    for face, face_tag, flux in zip(faces, tags, arrays["neumann"]):
        if face_tag == tag:
            a, b, c = (vertices[i] for i in face)
            u, v = [q - p for p, q in zip(a, b)], [q - p for p, q in zip(a, c)]
            cross = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            yield math.hypot(*cross) / 2, sum(arrays["pressure"][i] for i in face) / 3, flux


def power(mesh, arrays, tag):
    return sum(area * (p.conjugate() * q).imag for area, p, q in panel_values(mesh, arrays, tag))


@pytest.mark.parametrize("convention", ["exp(-i omega t)", "exp(+i omega t)"])
@pytest.mark.parametrize("formulation", ["burton_miller", "standard", "complex_k"])
def test_matched_tube_end_to_end(worker, formulation, convention):
    request, mesh = tube_request(
        formulation=formulation, boundary_admittance={"boundary:mouth": [1.0, 0.0]}, phasor_convention=convention
    )
    arrays, diagnostics = solve(worker, request)
    assert diagnostics["formulation"] == f"exterior_{formulation}_neumann"
    assert diagnostics["absorbing_walls"] is True and diagnostics["infinite_baffle"] is False
    sign = 1 if convention == "exp(-i omega t)" else -1
    wavenumber = 2 * math.pi * 330.0 / SOUND_SPEED
    panels = list(panel_values(mesh, arrays, 2))
    ratio = sum(area * p for area, p, _ in panels) / sum(area * q for area, _, q in panels)
    # A plane wave travels to the matched end and does not come back.
    assert abs(ratio * sign * 1j * wavenumber - 1) < 0.02


@pytest.mark.parametrize("formulation", ["burton_miller", "standard", "complex_k"])
def test_baffled_tube_end_to_end(worker, formulation):
    request, mesh = tube_request(formulation=formulation, infinite_baffle_boundary_id="boundary:mouth")
    arrays, diagnostics = solve(worker, request)
    assert diagnostics["formulation"] == f"exterior_{formulation}_neumann" and diagnostics["infinite_baffle"] is True
    front, behind = arrays["field"]
    assert behind == 0
    # Far in front of a small mouth, p = 2 G times its volume flux: four quarters.
    flux = 4 * sum(area * q for area, _, q in panel_values(mesh, arrays, 3))
    wavenumber = 2 * math.pi * 330.0 / SOUND_SPEED
    assert abs(front / (2 * flux * cmath.exp(1j * wavenumber) / (4 * math.pi)) - 1) < 0.01
    # A rigid cavity passes the piston's power on to the mouth.
    given, passed = power(mesh, arrays, 2), -power(mesh, arrays, 3)
    assert given > 0
    assert abs(passed - given) < (0.15 if formulation == "complex_k" else 0.02) * given


def test_half_model_over_ground_matches_the_whole_end_to_end(worker):
    half = reflected(quarter_tube(), axis=1)
    results = []
    for mesh, symmetry in ((half, "x_ground"), (reflected(half, axis=0), "ground")):
        # Outward winding, standing 0.1 m above the ground.
        raised = [(x, y + 0.15, z) for x, y, z in mesh[0]], [[a, c, b] for a, b, c in mesh[1]], mesh[2]
        request, _ = tube_request(raised, symmetry=symmetry, singular_order=8)
        request["outputs"].append(
            {"id": "impedance", "quantity": "radiation_impedance", "target_ids": [], "options": {}}
        )
        arrays, diagnostics = solve(worker, request)
        assert diagnostics["symmetry"] == symmetry
        results.append(arrays)
    for name in ("field", "impedance"):
        for part, whole in zip(results[0][name], results[1][name], strict=True):
            assert abs(part - whole) < 1e-4 * abs(whole)


@pytest.mark.parametrize("combination", ["baffle", "x_ground"])
def test_mirrored_driver_matches_the_whole_end_to_end(worker, combination):
    half = reflected(quarter_tube(), axis=1)
    whole = reflected(half, axis=0)
    options = {"singular_order": 8}
    modes = ("x", "off")
    if combination == "baffle":
        options["infinite_baffle_boundary_id"] = "boundary:mouth"
    else:
        modes = ("x_ground", "ground")
        # Outward winding, standing 0.1 m above the ground.
        half, whole = (
            ([(x, y + 0.15, z) for x, y, z in mesh[0]], [[a, c, b] for a, b, c in mesh[1]], mesh[2])
            for mesh in (half, whole)
        )
    cut = {"surface_completion_factor": 2, "fractional_symmetry_axes": ["x"], "symmetry_role": "fractional_driver"}
    results = []
    for mesh, symmetry, parameters in ((half, modes[0], cut), (whole, modes[1], {})):
        request = with_driver(tube_request(mesh, symmetry=symmetry, **options)[0], **parameters)
        arrays, diagnostics = solve(worker, request)
        assert diagnostics["symmetry"] == symmetry
        assert diagnostics["infinite_baffle"] is (combination == "baffle")
        results.append(arrays)
    for name in ("diaphragm_velocity", "voice_coil_current", "radiation_impedance_matrix", "field"):
        for part, full in zip(results[0][name], results[1][name], strict=True):
            assert abs(part - full) <= 1e-4 * abs(full)
