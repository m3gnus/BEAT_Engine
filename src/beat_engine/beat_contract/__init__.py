"""BEAT-owned JSON contract; independent of application models and numerical libraries.

The bundled schema defines syntax; reference/topology checks define graph invariants.
Mesh contents, formulation support, and numerical options are checked by the solver.
This validator implements only the keywords used by the bundled schema, not a
general-purpose JSON Schema service.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

COMPILED_SYSTEM_VERSION = 3
SYSTEM_SOLVE_REQUEST_VERSION = 1
SYSTEM_RESULT_VERSION = 2
SUPPORTED_SYSTEM_RESULT_VERSIONS = frozenset({1, SYSTEM_RESULT_VERSION})


@lru_cache(maxsize=1)
def _schema() -> dict:
    return json.loads(Path(__file__).with_name("system-v1.schema.json").read_text(encoding="utf-8"))


def _fail(path: str, message: str) -> None:
    raise ValueError(f"BEAT contract {path}: {message}")


def _finite_json(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for key, item in value.items():
            _finite_json(item, f"{path}.{key}")
        return
    _fail(path, "must contain finite JSON values")


def _matches(value: Any, kind: str) -> bool:
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "null": value is None,
        "boolean": isinstance(value, bool),
        "number": number,
        "integer": number and (isinstance(value, int) or value.is_integer()),
    }[kind]


def _validate(value: Any, schema: dict, path: str) -> None:
    if "$ref" in schema:
        schema = _schema()["$defs"][schema["$ref"].removeprefix("#/$defs/")]
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and not any(_matches(value, kind) for kind in kinds):
        _fail(path, f"expected {' or '.join(kinds)}")
    if "const" in schema and value != schema["const"]:
        _fail(path, f"unsupported version; expected {schema['const']}")
    if "enum" in schema and value not in schema["enum"]:
        _fail(path, f"expected one of {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                _fail(f"{path}.{key}", "required field is missing")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                _validate(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                _fail(f"{path}.{key}", "unknown field; use metadata/options for extensions")
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", math.inf):
            _fail(path, "invalid array length")
        if "items" in schema:
            for index, item in enumerate(value):
                _validate(item, schema["items"], f"{path}[{index}]")
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            _fail(path, "string is empty")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            _fail(path, f"must be >= {schema['minimum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            _fail(path, f"must be > {schema['exclusiveMinimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            _fail(path, f"must be <= {schema['maximum']}")


def _unique(values: list, path: str) -> None:
    if len(values) != len(set(values)):
        _fail(path, "duplicate identifiers")


def _references(values: list, available: dict, path: str) -> None:
    _unique(values, path)
    for value in values:
        if value not in available:
            _fail(path, f"unknown reference {value!r}")


@lru_cache(maxsize=1)
def _mesh_validator():
    # Keep the contract loadable directly from its distribution directory.
    import importlib.util

    spec = importlib.util.spec_from_file_location("beat_mesh_contract", Path(__file__).with_name("mesh.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_mesh_sources


def _source_profile_version(system: dict) -> None:
    if system["contract_version"] >= 2:
        return
    for component in system["components"]:
        if component["kind"] != "ideal_velocity_source":
            continue
        parameters = component["parameters"]
        if "motion_profile" in parameters or "motion_axis" in parameters:
            _fail(
                f"compiled_system.components.{component['id']}.parameters",
                "source motion profiles require compiled-system contract version 2",
            )


def _component_support(system: dict) -> None:
    exterior = not any(region["kind"] == "bounded_air" for region in system["regions"])
    for component in system["components"]:
        path = f"compiled_system.components.{component['id']}"
        if component["kind"] == "passive_radiator":
            _fail(path, "passive_radiator is not implemented")
        if exterior and component["kind"] == "electrodynamic_transducer" and system["contract_version"] != 3:
            _fail(path, "exterior electrodynamic_transducer requires compiled-system contract version 3")


EXTERIOR_FORMULATIONS = ("burton_miller", "standard", "complex_k")
# The `exterior_bem_options` a coupled FEM-BEM system can also use.
COUPLED_BEM_OPTIONS = ("formulation",)


def exterior_bem_options(options: dict) -> list[str]:
    """The options in use that change which exterior problem is solved, or how."""
    names = []
    if str(options.get("formulation", "burton_miller")).strip().lower() != "burton_miller":
        names.append("formulation")
    if options.get("boundary_admittance"):
        names.append("boundary_admittance")
    if options.get("infinite_baffle_boundary_id") is not None:
        names.append("infinite_baffle_boundary_id")
    if str(options.get("symmetry", "off")).strip().lower() == "x_ground":
        names.append("x_ground")
    if (
        options.get("near_correction_enabled") is True
        and options.get("near_correction_above_band", "refuse") != "refuse"
    ):
        names.append("near_correction_above_band")
    if options.get("metal_verified_solve"):
        names.append("metal_verified_solve")
    if options.get("large_panel_kh_limit") is not None:
        names.append("large_panel_kh_limit")
    return names


def exterior_transducer_options(request: dict) -> list[str]:
    """The options in use that a worker must support together with exterior transducers.

    Workers that do not list them refuse the combination.
    """
    system = request["compiled_system"]
    if any(region["kind"] == "bounded_air" for region in system["regions"]) or not any(
        component["kind"] == "electrodynamic_transducer" for component in system["components"]
    ):
        return []
    return [
        name
        for name in exterior_bem_options(request["solver_options"])
        if name in ("infinite_baffle_boundary_id", "x_ground")
    ]


def _real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _exterior_bem_options(request: dict) -> None:
    system = request["compiled_system"]
    options = request["solver_options"]
    path = "request.solver_options"
    if str(options.get("formulation", "burton_miller")).strip().lower() not in EXTERIOR_FORMULATIONS:
        _fail(f"{path}.formulation", f"formulation must be one of {', '.join(EXTERIOR_FORMULATIONS)}")
    shift = options.get("complex_k_shift")
    if shift is not None:
        if not (_real(shift) and shift > 0):
            _fail(f"{path}.complex_k_shift", "complex_k_shift must be finite and positive")
        if str(options.get("formulation", "")).strip().lower() != "complex_k":
            _fail(f"{path}.complex_k_shift", "complex_k_shift requires the complex_k formulation")
    if not isinstance(options.get("metal_verified_solve", False), bool):
        _fail(f"{path}.metal_verified_solve", "metal_verified_solve must be true or false")
    if options.get("near_correction_above_band", "refuse") not in ("refuse", "skip"):
        _fail(f"{path}.near_correction_above_band", "near_correction_above_band must be refuse or skip")
    limit = options.get("large_panel_kh_limit")
    if limit is not None and not (_real(limit) and limit >= 0):
        _fail(f"{path}.large_panel_kh_limit", "large_panel_kh_limit must be a finite number of at least 0")
    names = exterior_bem_options(options)
    if not names:
        return
    kinds = {region["kind"] for region in system["regions"]}
    if "bounded_air" in kinds:
        allowed = COUPLED_BEM_OPTIONS if "unbounded_air" in kinds else ()
        for name in names:
            if name not in allowed:
                _fail(f"{path}.{name}", f"{name} requires an exterior system")
    boundaries = {boundary["id"]: boundary for boundary in system["boundaries"]}
    sources = {boundary_id for component in system["components"] for boundary_id in component["boundary_ids"]}
    admittance = options.get("boundary_admittance") or {}
    if not isinstance(admittance, dict):
        _fail(f"{path}.boundary_admittance", "boundary_admittance must be an object")
    for boundary_id, value in admittance.items():
        parts = value if isinstance(value, list) else [value, 0.0]
        if len(parts) != 2 or not all(_real(part) for part in parts) or parts[0] < 0:
            _fail(
                f"{path}.boundary_admittance.{boundary_id}",
                "admittance must be a finite number or [real, imaginary] with a non-negative real part",
            )
        if boundary_id not in boundaries:
            _fail(f"{path}.boundary_admittance.{boundary_id}", "unknown boundary")
        if boundary_id in sources:
            _fail(f"{path}.boundary_admittance.{boundary_id}", "a source boundary cannot also be an absorbing wall")
    mouth = options.get("infinite_baffle_boundary_id")
    if mouth is None:
        return
    if mouth not in boundaries:
        _fail(f"{path}.infinite_baffle_boundary_id", "unknown boundary")
    if mouth in admittance or mouth in sources:
        _fail(f"{path}.infinite_baffle_boundary_id", "the baffle aperture cannot also be a source or an absorbing wall")
    if str(options.get("symmetry", "off")).strip().lower() in ("ground", "x_ground"):
        _fail(f"{path}.symmetry", "an infinite baffle cannot be combined with a ground plane")


def _impedance_outputs(request: dict) -> None:
    system = request["compiled_system"]
    excited = {
        port["component_id"] for port in system["excitation_ports"] if port["id"] in request["excitation_port_ids"]
    }
    components = {component["id"]: component for component in system["components"]}
    exterior_transducers = not any(region["kind"] == "bounded_air" for region in system["regions"]) and any(
        component["kind"] == "electrodynamic_transducer" for component in components.values()
    )
    options = request["solver_options"]
    if "transducer_reference_voltage_v" in options:
        voltage = options["transducer_reference_voltage_v"]
        if (
            isinstance(voltage, bool)
            or not isinstance(voltage, (int, float))
            or not math.isfinite(voltage)
            or voltage <= 0
        ):
            _fail(
                "request.solver_options.transducer_reference_voltage_v",
                "transducer_reference_voltage_v must be finite and positive",
            )
    if exterior_transducers:
        if (
            str(options.get("bem_backend", "cpu")).lower() == "metal"
            and str(options.get("precision", "float32")).lower() == "float64"
        ):
            _fail(
                "request.solver_options.bem_backend",
                "exterior electrodynamic_transducers cannot use Metal: float64 BEM is unsupported; use CPU",
            )
        if str(options.get("symmetry", "off")).strip().lower() not in ("off", "ground", "x", "xy", "x_ground"):
            _fail(
                "request.solver_options.symmetry",
                "exterior electrodynamic_transducers support only off, ground, x, xy and x_ground symmetry",
            )
    for output in request["outputs"]:
        if output["quantity"] == "radiation_impedance_matrix":
            if any(region["kind"] == "bounded_air" for region in system["regions"]) or any(
                component["kind"] not in ("ideal_velocity_source", "electrodynamic_transducer")
                for component in components.values()
            ):
                _fail(
                    "request.outputs",
                    "radiation_impedance_matrix requires an exterior system with supported component kinds",
                )
            targets = output["target_ids"]
            _references(targets, components, "request.outputs.target_ids")
            if any(
                target not in excited and components[target]["kind"] != "electrodynamic_transducer"
                for target in targets
            ):
                _fail("request.outputs.target_ids", "radiation_impedance_matrix targets must be excited")
        elif output["quantity"] == "radiation_impedance" and not any(
            region["kind"] == "bounded_air" for region in system["regions"]
        ):
            if any(
                component_id not in excited
                for component_id, component in components.items()
                if component["kind"] == "ideal_velocity_source"
            ):
                _fail(
                    "request.outputs",
                    "radiation_impedance requires every compiled component to be excited; radiator axis remains compiled component order",
                )


def _graph(system: dict) -> None:
    _mesh_validator()(system)
    collections = {}
    for name in ("meshes", "regions", "boundaries", "interfaces", "components", "excitation_ports"):
        _unique([item["id"] for item in system[name]], f"compiled_system.{name}")
        collections[name] = {item["id"]: item for item in system[name]}
    meshes, regions, boundaries, components = (
        collections[key] for key in ("meshes", "regions", "boundaries", "components")
    )
    for region in regions.values():
        if "thermoviscous_wall_losses" in region["loss_model"]:
            _fail(f"region {region['id']}.loss_model", "assign thermoviscous wall losses to boundary parameters")
        _references(region["mesh_ids"], meshes, f"region {region['id']}.mesh_ids")
        for group in region["volume_groups"]:
            if group["mesh_id"] not in region["mesh_ids"] or group["dimension"] != 3:
                _fail(f"region {region['id']}.volume_groups", "must reference a volume group on a region mesh")
    for boundary in boundaries.values():
        _references([boundary["region_id"]], regions, f"boundary {boundary['id']}.region_id")
        if boundary["parameters"].get("thermoviscous_wall_losses", "off") != "off" and (
            regions[boundary["region_id"]]["kind"] != "bounded_air"
            or boundary["kind"] != "rigid"
            or "wall_impedance" in boundary["parameters"]
            or any(boundary["id"] in c["boundary_ids"] for c in components.values())
        ):
            _fail(
                f"boundary {boundary['id']}.parameters",
                "thermoviscous wall losses require an unlined, stationary rigid wall in bounded air",
            )
        group = boundary["group"]
        if group["mesh_id"] not in regions[boundary["region_id"]]["mesh_ids"] or group["dimension"] != 2:
            _fail(f"boundary {boundary['id']}.group", "must reference a surface group on a region mesh")
    for component in components.values():
        _references(component["boundary_ids"], boundaries, f"component {component['id']}.boundary_ids")
    for port in collections["excitation_ports"].values():
        _references([port["component_id"]], components, f"port {port['id']}.component_id")
    for interface in collections["interfaces"].values():
        _references(
            [interface["bounded_boundary_id"], interface["unbounded_boundary_id"]],
            boundaries,
            f"interface {interface['id']}",
        )
        topology = interface["topology"]
        if len(topology["fem_vertex_indices"]) != len(topology["fem_to_bem_vertex_indices"]):
            _fail(f"interface {interface['id']}.topology", "vertex mapping lengths differ")
        if len({len(topology[key]) for key in ("fem_face_indices", "bem_face_indices", "normal_sign")}) != 1:
            _fail(f"interface {interface['id']}.topology", "face mapping lengths differ")


def validate_compiled_system(raw: dict) -> None:
    _finite_json(raw, "compiled_system")
    _validate(raw, _schema()["$defs"]["compiled_system"], "compiled_system")
    _source_profile_version(raw)
    _graph(raw)
    _component_support(raw)


def validate_solve_request(raw: dict) -> None:
    _finite_json(raw, "request")
    _validate(raw, _schema()["$defs"]["solve_request"], "request")
    _source_profile_version(raw["compiled_system"])
    _graph(raw["compiled_system"])
    _component_support(raw["compiled_system"])
    _references(
        raw["excitation_port_ids"],
        {port["id"]: port for port in raw["compiled_system"]["excitation_ports"]},
        "request.excitation_port_ids",
    )
    _unique([output["id"] for output in raw["outputs"]], "request.outputs")
    _impedance_outputs(raw)
    _exterior_bem_options(raw)
