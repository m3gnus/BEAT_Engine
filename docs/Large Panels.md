# Large panels

The regular rule has six points per triangle and the singular rule is a fixed
order. Both assume the kernel is smooth across a panel, and at high frequency it
is not: its phase moves by up to `k * h` across a panel with longest edge `h`.
Past about one wavelength per panel the rule no longer resolves it. Blocks on two
far-apart panels are off by several hundred percent at `k * h = 16`, whatever the
aspect ratio. Field evaluation sums over the same six points and has the same
problem.

## The rule

A panel with `k * h` above the limit gets its own quadrature order. The limit is 6
on Metal and 4 on every other backend and in the verified Metal solve
(`metal_verified_solve`); CUDA and ROCm only count panels against it.
The order is

```text
n = max(4, ceil(k * h / 2) + 1)
```

capped at 24 (`k * h` about 46). The rule is a collapsed Gauss rule with `n` lines
of constant `u`, each thinned in proportion to its length, which keeps the
accuracy of the full `n` by `n` tensor rule on oscillating kernels with about 60%
of its points. Each panel decides from its own size:

- a regular pair uses the test panel's rule on the test side and the trial
  panel's rule on the trial side, so a large panel next to a small one pays for
  one fine rule, not two;
- a touching pair uses a Duffy order of `n + 1`, capped at 16, from the larger
  of its panels, and never below the request's `singular_order`;
- field evaluation uses each panel's rule for its sources.

The solver option `large_panel_kh_limit` sets the limit for one exterior compiled request on CPU or
Metal; give a `bem_field` pressure request the same value to evaluate its field with the same rules.
`BLAB_BEAT_LARGE_PANEL_KH` overrides the limit on every backend, including a request's own. `0` turns
this off in either, which is how to reproduce the fixed-rule numbers.

## How it is applied

CPU fused Burton-Miller assembly with the vectorised kernel (the default in
compiled and source requests) integrates each regular pair once, under its own
panels' rules. Every other path adds a correction after its base-rule passes,

```text
operator += I(fine, fine) - I(base, base)
```

so the regular, singular and image kernels are untouched either way. A frequency with no
panel above the limit has no plan and runs the same code as before, bit for bit,
on every backend. At a frequency with a plan, a pair of two small panels keeps
the base rule.

| Stage | CPU | Metal |
|---|---|---|
| Regular pairs, fused | the SIMD kernels, called with each class of panels' rule | `_metal_large_panel_blocks_kernel!`, into the pair blocks before the gathers; `panel_blocks` in a verified solve, into the reciprocal tiles' scratch, once for both directions |
| Regular pairs, four operators | the SIMD kernels | the CPU pass on the host |
| Touching pairs | the Duffy kernels, with a second order's rules | the same CPU pass on the host; on the GPU in a verified solve (`Metal Backend.md`) |
| Field | a per-frequency source list | the same list on the device |

The subtracted term is the same kernel with negated weights. Image-touching pairs
take the form the CPU assembly already uses: the regular pass or correction leaves
them under the fine rule,
then `(Duffy fine - regular fine) - (Duffy base - regular base)` finishes them.
A verified Metal solve that integrates touching pairs on the GPU subtracts
nothing for them, image-touching pairs included: the regular kernels skip these
pairs, and the singular pass adds their Duffy blocks with the fine rule once.

## What it covers

CPU and Metal exterior solves, in compiled and source requests, including retained
field evaluation of pressure. These stay on the fixed rules:

- CUDA and ROCm, so they will disagree with CPU and Metal on large panels until
  they are ported. The correction's Metal kernel is the model to follow.
- The BEM half of coupled FEM-BEM solves, which assembles through its own cache.
- Deploy solves: `deploy_solver.jl` does not receive a large-panel plan.
- Source requests with `near_correction_enabled` (the tensor near-pair
  correction): it replaces the regular rule pair by pair, and a second
  correction on top would count those pairs twice. The assemblies refuse a
  plan beside it.
- Pressure gradients from retained fields.

The static near correction (`near_correction_scheme` `static`) runs beside this
one. Its pairs P are its own, rebuilt from moments that are exact in `k`, so the
correction here leaves them out, in the regular, touching and image passes on
CPU and Metal, and corrects every other pair as it would without it; see
"Large panels" in `docs/near-correction-static.md`.

## Diagnostics

Every exterior, coupled and Deploy result reports, per frequency:

| Field | Meaning |
|---|---|
| `large_panel_correction` | `applied`; `not_needed` (no panel above the limit); `disabled` (limit set to `0`); `unsupported_backend` (CUDA, ROCm, the BEM half of a coupled solve); `near_correction` (tensor near corrections are on, which includes every Deploy solve; an exterior solve with the static near correction reports `applied`) |
| `large_panel_count` | panels above the limit, corrected or not |
| `large_panel_max_order` | the largest rule order used, `0` when the correction did not run |
| `large_panel_max_kh` | the mesh's largest `k * h` at this frequency |

When a panel exceeds both the limit and `k * h` = 6, and the correction does not
run because of the backend, the solve path or near corrections, the request emits
one warning, at the first such frequency: a `status` event with
`level: "warning"`, or a line on stderr for a compiled request outside event
mode.

## Close panels

This rule is sized for phase, not for distance. Two panels that nearly touch
without sharing a vertex are still under-integrated, as they always were: the
near-singular `1/r` needs a separate treatment. Measured on 16 random pairs per
gap at `k * h = 16` against partitioned panels, worst block error, median:

| Gap / h | Base rule | Large-panel rule |
|---|---|---|
| 0.3 | 54% | 0.0005% |
| 0.1 | 134% | 0.2% |
| 0.03 | 230% | 3.7% |
| 0.01 | 353% | 6.7% |

The rule was better on all 64 pairs. Below a gap of about 1e-3 of the panel size a
pair of quadrature points can line up, and the sum then depends on where they
fall: over 6,000 random shifts the largest single-layer block was 5 to 9 times the
median under this rule, and 55 to 96 times under the base rule.

## Choosing the numbers

Measured on the R-OSSE fixture from the study that found this (7,348 triangles,
longest edge 52.6 mm, 680 panels above `k * h` = 6 at 16 kHz, `k * h` up to 15.4),
Float32, normalised RMS over 0 to 60 degrees, horizontal / vertical / diagonal:

| Change | Field moves, dB |
|---|---|
| `n = ceil(k*h/2)` against order 12 | 0.12 / 0.04 / 0.09 |
| `n = ceil(k*h/2) + 1` (the rule) against order 12 | 0.03 / 0.01 / 0.01 |
| Duffy order 8 against order 12 | 0.01 / 0.01 / 0.01 |
| Limit 4 against limit 6 | 0.18 / 0.17 / 0.19 |

The last row compares two limits, not a limit against a reference.
Against a reference with rules one order higher (at least 5), 16 points on the other
panels and Duffy order 6, a limit of 4 removes most of the remaining error. CPU,
Float32, far pairs on, quarter models, polar points in two planes. The error is the
largest within 20 dB of the peak; assembly is the median of three interleaved runs:

| Mesh | Frequency | Error at limit 6 / 4 / 3 | Assembly at limit 6 / 4 / 3 |
|---|---|---|---|
| 7,386 triangles, longest edge 34.7 mm | 8 kHz | 0.104 / 0.025 / 0.004 dB | 2.8 / 3.1 / 3.0 s |
| | 16 kHz | 0.281 / 0.023 / 0.028 dB | 3.3 / 3.4 / 3.5 s |
| 7,374 triangles, longest edge 52.6 mm | 8 kHz | 0.871 / 0.075 / 0.128 dB | 5.7 / 6.4 / 6.4 s |
| | 16 kHz | 0.327 / 0.041 / 0.014 dB | 11.0 / 17.6 / 20.8 s |

The cost follows the share of panels above the limit: 3,782 of 7,374 in the last row,
against 680 at a limit of 6. A limit of 3 is not consistently better near the peak and
takes in more. Below order 4 a rule would be no better than the base rule, so order 4
is the lowest used.

The stock Metal solve keeps a limit of 6, because the correction costs more there and gained little on the
mesh measured: `julia_local/test_meshes/sample_detailed.msh` (7,000 triangles), Float32, full model, on one
Apple GPU on a busy machine. The error is the largest within 20 dB of the peak against a limit
of 2, and assembly is the median of three interleaved runs:

| Frequency | Error at limit 6 / 4 | Assembly at limit 6 / 4 |
|---|---|---|
| 8 kHz | 0.004 / 0.004 dB | 0.45 / 0.62 s |
| 12 kHz | 0.029 / 0.033 dB | 0.56 / 1.39 s |
| 16 kHz | 0.084 / 0.034 dB | 1.55 / 1.84 s |

With panels between the two limits, Metal and CPU results differ by the error that a limit of 6
leaves: up to 0.9 dB on the meshes in the table before this one. Set
`large_panel_kh_limit` to run both under one limit. The verified Metal solve corrects large
panels on the GPU, where a limit of 4 costs little more than 6 (`Metal Backend.md`), so it uses 4. A
field request for retained boundary data does not say how it was solved: without its own
`large_panel_kh_limit` it uses the limit of its backend.

## Gates

`tests/large_panel_tests.jl` compares every block with partitioned panels: each
panel cut into 1,024 parts, integrated with the base rule and projected back onto
the original basis, which shares no code with the rule under test. It also holds
fused against four-operator assembly under every symmetry, reduced against
explicit full meshes, touching pairs against order 16, and field sources against
the same partitioned reference. `tests/metal_large_panel_tests.jl` holds Metal to
the CPU on hardware, and `tests/metal_touching_panel_tests.jl` holds the GPU's
touching pairs to CPU Float64.
