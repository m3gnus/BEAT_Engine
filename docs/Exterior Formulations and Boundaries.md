# Exterior formulations, absorbing walls and infinite baffles

These options apply to exterior compiled systems on the CPU backend with
`burton_miller_assembly: "direct_system"` (the default). Every other
combination is refused, except that `x_ground` also accepts `operator_matrices` and that
coupled FEM-BEM systems accept [the formulation](#coupled-systems). They work with `off`, `x` and `xy` symmetry; `ground`
and `x_ground` work with everything except a baffle.

| solver option | default | meaning |
|---|---|---|
| `formulation` | `burton_miller` | `burton_miller`, `standard` or `complex_k` |
| `complex_k_shift` | `0.005` | relative imaginary part of k; only with `complex_k` |
| `boundary_admittance` | none | object of boundary ID to `rho c / Z`, a number or `[re, im]` |
| `infinite_baffle_boundary_id` | none | the boundary that closes the horn's mouth |

A worker lists the options it supports per backend under
`exterior_bem_options`. The client refuses a request that uses one the worker
does not list, because an older worker would ignore it.

## Half a model above the ground

`symmetry: "x_ground"` solves the X >= 0 half of a symmetric radiator standing
above a rigid floor at Y = 0. It equals `ground` with the whole radiator, at half
the unknowns. Impedance counts both halves but not the reflection in the floor.
It needs the CPU backend and prescribed-velocity sources; electrodynamic
transducers and coupled interiors are refused.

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
refused. Coupled systems always use the fixed quadrature rules.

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

Pressure is zero at every point behind the baffle, including inside the horn.
The field uses a fixed rule, so points within about one panel of the mouth are
inaccurate. Electrodynamic transducers and ground planes are not supported
together with a baffle.

## Far pairs

Pairs that are at least two element lengths apart, and have `k h <= 1.5`, are
integrated with three points instead of six. This applies to the vectorised
kernel at quadrature order 4. `BLAB_BEAT_CPU_FAR_PAIRS=off` restores six points
everywhere.
The `cpu_far_pairs` diagnostic says whether it was enabled, not how many pairs
qualified.

## Tests

`coupled_formulation_tests.jl` compares the three formulations on a coupled
model with a transducer, and the condensed with the full coupled system.
`cpu_boundary_condition_tests.jl` compares all three formulations with plane
waves in a tube, with the end correction of a flanged pipe, with energy balance
and with a mirrored full mesh. `tests/test_exterior_bem_options.py` runs the
same cases through the Python client when `BEAT_TEST_JULIA` names a Julia
executable.
