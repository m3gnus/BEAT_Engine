# Exterior formulations, absorbing walls and infinite baffles

These options apply to exterior compiled systems on the CPU backend with
`burton_miller_assembly: "direct_system"` (the default). Every other
combination is refused, except that `x_ground` and `near_correction_above_band` also accept
`operator_matrices` and that coupled FEM-BEM systems accept [the formulation](#coupled-systems). They work with `off`, `x` and `xy` symmetry; `ground`
and `x_ground` work with everything except a baffle.
Requests with `incident_plane_wave` components refuse these
options except `near_correction_above_band`; their absorbing surfaces come from `wall_impedance`, see
[exterior scattering](ExteriorScattering.md).

| solver option | default | meaning |
|---|---|---|
| `formulation` | `burton_miller` | `burton_miller`, `standard` or `complex_k` |
| `complex_k_shift` | `0.005` | relative imaginary part of k; only with `complex_k` |
| `boundary_admittance` | none | object of boundary ID to `rho c / Z`, a number or `[re, im]` |
| `infinite_baffle_boundary_id` | none | the boundary that closes the horn's mouth |
| `near_correction_above_band` | `refuse` | with `near_correction_enabled`, `skip` solves frequencies above the [static near correction](near-correction-static.md)'s range without it |

A worker lists the options it supports per backend under
`exterior_bem_options`. The client refuses a request that uses one the worker
does not list, because an older worker would ignore it.

## Half a model above the ground

`symmetry: "x_ground"` solves the X >= 0 half of a symmetric radiator standing
above a rigid floor at Y = 0. It equals `ground` with the whole radiator, at half
the unknowns. Impedance counts both halves but not the reflection in the floor.
It needs the CPU backend. Coupled interiors are refused.

## Formulations

- `burton_miller` has a unique solution at every frequency. Use it unless there
  is a reason not to.
- `standard` needs only the single and double layer, so it assembles fastest. A
  free-standing body fails near the resonances of its enclosed volume.
- `complex_k` is the standard equation at `k (1 + i shift)`, which moves those
  resonances away from real frequencies. It also damps real sound: a wave loses
  `8.7 * shift * k * L` dB over a length `L`. At the default shift that is
  1.3 dB along a 0.3 m horn at 5.5 kHz, and more at higher frequency. The field
  is evaluated at the real k.

### Coupled systems

A system with enclosed air (`coupled_fem_bem_lem`) takes `formulation` and
`complex_k_shift` too, on the CPU backend, with or without electrodynamic
transducers. Workers announce this separately under `coupled_bem_options`.
Without an exterior region there is no boundary equation, so the options are
refused. Coupled systems have no large-panel rules: each frequency uses one
regular quadrature order, `quadrature_order` unless `regular_quadrature_mode`
selects it by wavelength.

With `complex_k` only the kernels of the boundary integrals use the shifted k.
The enclosed air, the interface conditions, the source scaling, the lumped
parts and the field use the real k. The shift is there to move the false
resonances of the boundary equation, which the FEM equation does not have; in
the enclosed air it would add loss to a real cavity, and a model that wants loss
there has `bulk_loss_factor`. Sound on the exterior side, such as in a horn
meshed as boundary, is damped as described above.

On the coupled test models the three formulations agree within 1% in pressure,
net flow through the interface, cone velocity and current. Flux at single points
of the interface differs by about 10% on a coarse mesh, because it is singular at
the rim; on refined meshes all of these gaps shrink with the element size.

The diagnostic `formulation` names how the FEM unknowns were eliminated, so the
boundary equation is reported as `bem_formulation`, with `complex_k_shift`.

## Absorbing walls

`dp/dn = -i k beta p` for `exp(-i omega t)`, with the normal into the air. A
positive real part absorbs, and 1 matches a plane wave at normal incidence. A
complex value follows the request's phasor convention, so a reactive wall needs
its conjugate when the convention changes. A boundary that belongs to a
component has a prescribed velocity and cannot also have an admittance.

## Infinite baffle

The mesh is the closed cavity: walls, sources and a flat patch across the whole
mouth, all with normals pointing into the cavity. The solver couples the cavity
to the half-space in front through the patch without adding unknowns. The mouth
must be perpendicular to every symmetry plane.

Field outputs are zero at every point behind the baffle, including inside the
horn, where the real pressure is not zero; `bem_boundary_pressure` has it on the
walls. `bem_field` does not know about the baffle: given the solved traces it
returns a wrong field. Request the points with the solve instead.
The field uses a fixed rule, so points within about one panel of the mouth are
inaccurate. Ground planes are not supported together with a baffle.

## Drivers with a baffle or `x_ground`

Electrodynamic transducers work with both on the CPU backend. A worker lists the
two options under `exterior_transducer_options` when it supports them together
with drivers; older workers refuse the combination.

The load on a diaphragm is `Z = F' p`, its force per unit velocity of each
driver in turn. Behind a baffle, each of those solves already contains the
mouth: eliminating the aperture is linear, so pressure, flux and field
superpose with the solved velocities.

- **Baffle.** The load is that of the cavity side, which radiates through the
  mouth. The rear of the driver is not part of the model; use the sealed rear
  chamber for its stiffness. The mouth cannot be part of a driver, so a
  diaphragm flush with the baffle needs a shallow recess. Solid bodies inside
  the cavity are wound outward, the cavity itself inward. Nothing may lie behind
  the baffle outside the cavity; this is not checked.
- **`x_ground`.** `surface_completion_factor * physical_driver_orbit_count` is 2:
  a driver cut by X = 0 has completion 2, a driver beside it has orbit 2. The
  image in the ground adds pressure but is not another driver, so it enters
  neither factor.
- The motion axis must lie in every active mirror plane (X = 0 for `x` and
  `x_ground`; X = 0 and Y = 0 for `xy`). Sideways motion is refused: its mirror
  image moves the other way. Motion towards the ground is allowed.
- Driving one of two mirrored drivers alone needs the full model.

## Far pairs

Pairs that are at least two element lengths apart, and have `k h <= 1.5`, are
integrated with three points instead of six. This applies to the vectorised
kernel at quadrature order 4. `BLAB_BEAT_CPU_FAR_PAIRS=off` restores six points
everywhere.
The `cpu_far_pairs` diagnostic says whether it was enabled, not how many pairs
qualified.

Plane-wave scattering on the CPU uses these far pairs and the
[large-panel rule](Large%20Panels.md) too. Against the exact series for a rigid
sphere the errors agree with the six-point rules to four digits up to
`k h = 2.4`, and are slightly smaller above the large-panel limit. Set
`BLAB_BEAT_CPU_FAR_PAIRS=off` and `BLAB_BEAT_LARGE_PANEL_KH=0` for the plain rules.

## Tests

`coupled_formulation_tests.jl` compares the three formulations on a coupled
model with a transducer, and the condensed with the full coupled system.
`cpu_boundary_condition_tests.jl` compares all three formulations with plane
waves in a tube, with the end correction of a flanged pipe, with energy balance
and with a mirrored full mesh. `tests/test_exterior_bem_options.py` runs the
same cases through the Python client when `BEAT_TEST_JULIA` names a Julia
executable.
`exterior_transducer_boundary_tests.jl` compares a driver in a flanged tube with
duct modes matched to the impedance of a flanged opening, `x_ground` with
free-space models of every copy and image at a higher quadrature order, and electrical input less the driver's
losses with the power in the far field.
