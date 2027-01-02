# Static near correction: two-tier pairs and Taylor moments

The `static` near-correction scheme re-integrates the face pairs that BEAT's
fixed rules (the 6-point regular rule and Duffy order 4) get wrong on
thin-walled exterior surfaces: faces of two walls a fraction of an element
apart, caps of a wall end, and slivers. It selects those pairs once per mesh,
integrates them once per request in Float64 as Taylor moments in the
wavenumber, and rebuilds their operator blocks at each frequency by a short
contraction, with no quadrature per frequency.

This document is the BEAT side of the scheme: what is selected, what is
stored, how the moments are integrated, and how the assembly routes use them.
The code is `src/BeatEngineNearSelection.jl` (selection),
`src/BeatEngineNearStatic.jl` (moments, contraction) and
`src/BeatEngineNearRoutes.jl` (exclusion, addition, request options); the
tests are `tests/near_correction_static_tests.jl`,
`tests/near_correction_routes_tests.jl`,
`tests/metal_near_correction_routes_tests.jl` (Metal hardware),
`tests/compiled_near_correction_tests.jl` (the compiled driver) and
`tests/metal_compiled_near_correction_tests.jl` (the compiled Metal worker:
sweep pipelines, rigid ground on the coupled route, readiness).

## Pair classification

Both measures are scale-free. The diameter of a face is its longest edge.

- **s**, for faces that share no vertex: the exact triangle-to-triangle
  distance over the larger diameter of the two faces. Faces that cross are at
  distance zero.
- **closeness**, for faces that share a vertex, an edge or the whole face:
  the smallest of the two faces' inverse aspects `2A/diameter^2` and the
  distance of every non-shared vertex of either face to the other face over
  the larger diameter. A coincident pair's closeness is its inverse aspect.

The identity domain uses the mesh topology (shared vertex indices), as the
singular cache does. Mirror images (`x`, `xy`, `ground`, `x_ground`) are classified with
`geometric_adjacency_info` at an absolute tolerance of 1e-8, the criterion the
image singular caches route by. (Those caches first gather candidates by
rounding vertices to 1e-8 cells, so two vertices within 1e-8 of each other
across a cell boundary are touching here but not there; that needs an
unsnapped, non-conforming mesh.)

`near_correction_static_selection(mesh, symmetry_mode; separation=0.5,
singular_closeness=0.3, tier1_separation=0.1, tier1_closeness=0.15,
band_tensor_split=nothing (0.25, clamped into the band), image_tolerance=1e-8)` returns
the set P of ordered pairs (each with its transform), in two tiers:

| Tier | Pairs | Integration |
|---|---|---|
| 1 | s < 0.1; closeness < 0.15; folds (below) | Exact static inner integrals, adaptive outer rule (below) |
| band | 0.1 <= s < 0.25 | Conical tensor rule of order 16 on each face |
| band | 0.25 <= s < 0.5 | Conical tensor rule of order 8 |
| band | 0.15 <= closeness < 0.3 | Sauter-Schwab (Duffy) rule of order 12 |
| outside P | everything else | BEAT's rules, unchanged |

The band rules are the cheapest fixed rules that meet 1e-4 per block against
a converged float64 reference in their ranges. Below s = 0.1 and closeness =
0.15 no fixed rule does, which is why tier 1 exists.

**Folds.** Closeness looks at vertices only. Two touching faces whose
interiors fold close onto each other (a fin) while their free vertices
project outside the other face keep a closeness in the band, where no Duffy
order converges on them; skewed contacts near a right angle also miss 1e-4
with Duffy 12. So a touching pair of the band goes to tier 1 when it folds:

- a vertex contact whose *fold distance*, the smaller of each face's far edge
  (the edge opposite the shared vertex) to the other face over the larger
  diameter, is below `tier1_closeness`;
- an edge contact whose faces open less than a right angle (the angle
  between the half-planes about the shared edge: 0 folded flat, 180 degrees
  coplanar), or open at a right angle (within about 0.06 degrees) with
  closeness below 0.2.

The fold tests only move band pairs to tier 1; P itself is selected by
closeness and s as above. They were set on a synthetic probe of 377 touching
band pairs (260 random vertex contacts, 117 skewed edge contacts from 20 to
140 degrees) against the exact reference: every pair above 1e-4 with Duffy 12
had a fold distance below 0.13 or an opening of at most 90 degrees (at 90
degrees, closeness below 0.2), and 7 of the 205 passing vertex contacts are
promoted with them. On the thin-walled horn of the threshold sweep (4,090
faces) they promote 26 of its 3,341 band touching pairs (22 edge and 4 vertex
contacts) and leave P as it was (67,688 pairs).
The golden vectors hold the 11 synthetic pairs that motivated them (three
folds, eight skewed contacts), now tier 1 and within its gate.

## Moments

With `G = exp(ikr)/(4 pi r)`, every Burton-Miller pair term is `exp(ikr)`
times a k-independent factor:

    exp(ikr)/r           = sum_n (ik)^n/n! r^(n-1)
    exp(ikr)(ikr - 1)/r^3 = sum_n (n-1)(ik)^n/n! r^(n-3)

so per pair and term n the scheme stores, in Float64 and each over 4 pi
(`phi_i` the P1 test bases, `psi_j` the P1 trial bases, in vertex order):

| Values | Moment |
|---|---|
| 1-9 | `Md[i,j] = int int phi_i psi_j r^(n-3) (y-x).n_y` (row-major) |
| 10-12 | `Mk[i] = int int phi_i r^(n-3) (x-y).n_x` |
| 13-21 | `Mg[i,j] = int int phi_i psi_j r^(n-1)` (row-major) |

The full 25-value schema adds the row sums of `Mg` (values 22-24) and its total
(25), which follow because the P1 bases sum to one. The `r^(n-3)` moments of
n = 1 have the coefficient `n - 1 = 0` and are stored as zero.

At signed wavenumber k (the outgoing wavenumber BEAT's pair kernel takes),
`alpha_n = (ik)^n/n!` and `beta_n = (n-1) alpha_n`:

    S   = row sums of sum_n alpha_n Mg          (P1 x DP0)
    K'  = sum_n beta_n Mk                        (P1 x DP0)
    D   = sum_n beta_n Md                        (P1 x P1)
    H   = (curl_i . curl_j) total(sum alpha Mg) - k^2 (n_x . n_y) sum alpha Mg

which is `_beat_cpu_accumulate_pair!` term by term; the tests check both
phasor conventions. The moments are real; the phasor enters only through the
sign of k.

**Term count.** A pair with `x = k_max * reach` (reach: the largest
vertex-to-vertex distance of the two faces) keeps the smallest `N > x` terms
whose omitted tail `x^N/(N-1)!/(1 - x/N)` is below 1e-9 of the static term.
**One real band** about k0 = 0 covers `k_max * reach <= 12`: at most 51
terms, and series cancellation below `exp(12) x 1e-16`, about 2e-11. Beyond it
the build refuses, naming the remedy; complex bands about k0 != 0 are not
implemented. `near_correction_static_blocks` refuses `|k| > k_max`.

## Tier 1: exact statics

For a test point x, the trial face's inner integrals are exact (Wilton et al.
1984; Graglia 1993). With `d` the height of x over the trial plane along
`n_y`, `rho0` its projection, and per edge e its outward in-plane normal
`m_e`, the signed distance `P0_e` from `rho0` to the edge line, the edge
coordinates `l-`, `l+` of its ends and `R0^2 = P0^2 + d^2`:

    K_-1 = log((R+ + l+)/(R- + l-)),  K_0 = length,
    K_q  = (q R0^2 K_(q-2) + l+ R+^q - l- R-^q)/(q+1)        (per edge)
    Omega = sum_e [atan(P0 l+, R0^2 + |d| R+) - atan(P0 l-, R0^2 + |d| R-)]
    I_-1 = -|d| Omega + sum_e P0_e K_-1,e
    I_q  = (q d^2 I_(q-2) + sum_e P0_e K_q,e)/(q+2)            q >= 0
    V_-3 = -sum_e m_e K_-1,e,   V_q = sum_e m_e K_(q+2),e/(q+2)  q >= -1

where `I_q = int R^q` and `V_q = int (rho - rho0) R^q` over the trial face and
`d I_-3 = sign(d) Omega` (zero in the trial plane). The P1 trial basis is
affine, `psi_j(rho) = psi_j(rho0) + grad psi_j . (rho - rho0)`, so

    int psi_j R^(n-1)                = psi_j(rho0) I_(n-1) + grad psi_j . V_(n-1)
    int psi_j R^(n-3) (y-x).n_y      = -d [psi_j(rho0) I_(n-3) + grad psi_j . V_(n-3)]
    int       R^(n-3) (x-y).n_x      = d (n_x.n_y) I_(n-3) - n_x . V_(n-3)

for every term, the static ones (the solid angle and the edge-log terms
included) and the higher ones alike. Degeneracies: the log takes the
cancellation-free form on whichever side of the edge's foot `rho0` lies; an
edge line through `rho0` contributes no angle; `|d|` below 1e-12 of the face
size is the plane itself.

Heights are measured along the face's own unit normal (on the side of the
given one), so a normal carried in Float32 cannot move the face's own points
off its plane. The outer integral runs over fans of the test face anchored where the
integrand is singular: the third vertex for an edge contact (the contact edge
opposite it, approached with `v = 1 - (1 - s)^2` so the edge-log becomes
`t log t`), the shared vertex for a vertex contact, the centroid for a
coincident pair, and the test face's closest point to the trial face for a
separated pair. Each fan is a unit square of tensor Gauss-Kronrod 7/15
panels, split in the direction whose embedded Gauss rule disagrees, until the
summed static-term estimate is below 3e-7 (relative to the static `Mg`, and
for the `r^-3` moments to the larger of their size and `Mg` over the
diameter), and never below a contact floor of 1e-6 of the smaller face
height. A floor of 1e-4 leaves up to 3e-6 on a vertex contact folded over a
sliver; at 1e-6 every tier 1 golden pair is within 5e-8 of its reference.
Terms n >= 1 are integrated once more on the final panels with the
Kronrod 15 rule.

## Golden pair vectors

`tests/fixtures/near_correction_static_golden.json` holds about 200 synthetic
pairs (coincident slivers down to aspect 50, edge contacts from 3-degree folds
to coplanar fans and 90-degree caps, vertex contacts, parallel walls at gaps
down to s = 0.005, coplanar gaps across slivers, and mirror images at a
symmetry plane), each with its geometry as integrated, its classification and
the first eight terms of its 25-value moments. The references use the exact
inner integrals with an outer tolerance of 1e-11 and a contact floor of 1e-9;
each pair also records an independent check where one converges (Duffy 24
against 32 for touching pairs with closeness >= 0.15, tensor 40 against 48 for
separated pairs with s >= 0.1). `scripts/near_correction_static_golden.jl`
regenerates the file; a regenerated file is a new baseline and goes through
the fixture manifest like any other.

The tests require, per pair and at k times the diameter of 0.05, 0.3 and 1,
Burton-Miller blocks `A = -D + (i/k) H` and `C = S + (i/k) K'` within 1e-6 of
the reference for tier 1 and 1e-4 for the band, except the flagged gaps.

## Cache and diagnostics

`build_near_correction_static_moments(mesh, selection; k_max)` integrates
every pair of P, largest first on all Julia threads, and returns a
`NearCorrectionStaticMoments` with the per-pair term counts and offsets, the
curl and normal products the contraction needs, and `build_seconds` (wall),
`tier1_seconds` and `band_seconds` (summed over threads), tier 1 panel
counts, panels left at the contact floor and pairs whose estimate did not
converge within 4,000 panels. Faces without area are refused, naming the
face.

## On the assembly routes

`build_near_correction_static_plan(mesh, symmetry_mode; k_max, separation,
singular_closeness)` selects P, builds the moment cache for |k| <= `k_max`
and lists, per transform and test face, the trial faces of P. Every route
then does two things:

1. **Exclude.** The regular pass skips each pair of P (identity and every
   image transform), and the order-4 Duffy caches lose P's touching pairs
   (`near_correction_static_filter_singular_cache`; the image caches are
   filtered when the CPU or Metal assembly cache is built with the plan).
   A pair of P reaches the operators from nowhere else.
2. **Add.** At each frequency the cache contracts P's blocks at the signed
   wavenumber (into a buffer the plan keeps for the next frequency; a sweep
   pipeline's producer takes a second one) and the route adds them, before the symmetry row weights, in
   the form it assembles: S, K', D and H for the four-operator routes;
   `-D + (i/k) H` and `(-S - (i/k) K') q` for the fused Burton-Miller
   system; `-D + (i/k) H` and `-S - (i/k) K'` (that is, -dC) for the combined
   coupled assembly, which holds -C until its row weighting.

The fused CPU system also solves the standard and complex-k equations
(`docs/Exterior Formulations and Boundaries.md`). They take `-D` and `-S` from
the same moments; complex k contracts them at `k + i shift |k|`, and the plan's
`k_max` covers its modulus. Far pairs never hold a pair of P, absorbing walls
and the throat-side operators of an infinite baffle use the corrected blocks,
and the aperture's own single layer keeps its separate rules.

| Route | Exclusion | Addition |
|---|---|---|
| CPU four operators, scalar and SIMD regular kernels | per-test sorted lists | host scatter |
| CPU fused Burton-Miller (WG's default exterior), scalar and SIMD | per-test sorted lists | host scatter with q |
| CPU condensed coupled, Burton-Miller (own regular fork) | per-test lists, per transform | host scatter |
| CPU monolithic coupled, Burton-Miller | through the four-operator assembly | host scatter |
| CPU coupled, standard and complex k (condensed and monolithic) | through the fused assembly, per-test sorted lists | host scatter |
| Metal four operators (pair_gather) | one bit per pair and transform | host edit of the device operators |
| Metal fused Burton-Miller | same bitmap | host edit of the system and right-hand side |
| Metal combined coupled | same bitmap | host edit of A and the retained -C |

The Metal bitmap holds one bit per ordered (test, trial) face pair, a row of
`ceil(faces/32)` words per test face, one bitmap per transform, read in O(1)
by the pair kernels (meshes up to about 262,000 faces). With no plan the
kernels get a one-word placeholder and a row width of 0, and every route
assembles exactly what it did before; a plan of zero pairs is bit-identical
too.

**Large panels.** The large-panel correction (`docs/Large Panels.md`) also
replaces BEAT's fixed rules, on pairs with a panel above its `k * h` limit (4 on
the CPU and in the verified Metal solve, 6 in the stock Metal solve, unless the
request sets `large_panel_kh_limit`), by adding
`I(fine, fine) - I(base, base)` after the base passes; the vectorised fused CPU
system applies the fine rules directly instead. The two run together, and
neither turns the other off:

- **P is the static correction's alone.** Its moments are exact in `k` up to
  the real band (`k * reach <= 12`), whatever the panels' electrical size, so
  the large-panel correction leaves P out exactly as the base passes do: its
  regular pass reads the same exclusion lists (re-indexed to each panel class,
  `near_correction_static_excluded_positions`) and on Metal the same bitmap;
  its raised-order Duffy caches and its base caches are filtered for P
  (`near_correction_static_filter_singular_cache`), and so are its image
  caches. Adding `I(fine) - I(base)` to a pair of P would count it a second
  time, against a base term the exclusion has already taken out.
- **Every pair outside P gets the panel rules,** regular, touching and image,
  exactly as without the static correction. Field evaluation is not part of
  P and keeps its per-panel source rules.

So a pair of P with a large panel is integrated by its moments, and a large
pair outside P by the panel rules; exterior results report both
(`large_panel_correction` `applied` beside `near_correction`; the BEM half of
a coupled solve reports `unsupported_backend`, as without the static
correction). The real band bounds what that covers: a pair of P can only hold
a panel above the limit if it reaches less than about 3 face sizes at a limit of 4
(`12 / 4`) or 2 at a limit of 6 (`12 / 6`): tier 1 pairs such as close facing panels,
folds and image folds, and at a limit of 4, up to about `k * h = 4.8`, also band
pairs of uniform faces, which reach about 2.5 face sizes. Beyond that the moment cache refuses the request, naming the
remedies: a lower highest frequency, smaller
`near_correction_separation` and `near_correction_singular_closeness`, a finer
mesh, or `near_correction_enabled = false`. Tested in
`near_correction_routes_tests.jl` (every CPU route and symmetry against a
pair-by-pair reference, with checks that counting P twice or leaving the panel
rules out fails it), `metal_near_correction_routes_tests.jl` (Metal against
the CPU, with the same double-count check) and `compiled_near_correction_tests.jl`
(both through the driver, and the band refusal). The assemblies refuse a
large-panel plan beside the tensor near-pair correction; source requests with
it report `near_correction` and warn.

**Requests.** `solver_options.near_correction_enabled` (default false),
`near_correction_scheme` (`"static"`, the only scheme compiled solves run),
`near_correction_separation` (0.5) and `near_correction_singular_closeness`
(0.3); `near_correction_above_band` (`"refuse"`, or `"skip"` on the exterior
CPU backend); the tier 1 split (0.1, 0.15) is fixed, pulled down with a smaller
band limit. The worker advertises `near_correction_schemes` per backend (CPU
and Metal: `static`) and lists none for a backend it cannot run the scheme on:
CUDA, ROCm, Metal in a worker that has not loaded it, and Metal when
`BLAB_METAL_*` selects a mode without the exclusion bitmap. Negotiation then
refuses the request before submission. Results carry the selection counts, thresholds, `k_max`,
term count and build time in `diagnostics.near_correction`.

**Skip mode.** With `near_correction_above_band: "skip"`, low
frequencies get the correction and the others are solved without it: up to
`k * reach = 4` for the longest pair, or to k = 37 (2 kHz in air) if that is
higher and within the moments' limit of 12.
`diagnostics.near_correction.applied` says which. On a quarter horn with a 5 mm
wall (7,400 triangles, longest pair 104 mm, so up to 2.1 kHz) the standard
equation's largest difference from Burton-Miller within 60 degrees fell from
1.35 to 0.06 dB at 140 Hz and from 0.13 to 0.05 dB at 2 kHz; Burton-Miller itself
moved by less than 0.01 dB. The plan covers that fixed band whatever the
request's frequencies, and the worker keeps the last one, so the batches of a
sweep build it once. A solve without skip mode frees it. Workers list `near_correction_above_band` under
`exterior_bem_options`.

Both compiled bundles' precompile workloads solve near-on requests (a thin
slab with tier 1 and band pairs, both exterior assemblies and precisions, and
the small coupled request on CPU BEM), and the Metal kernel inventory is
observed with the correction on as well as off.

**Refusals**, each naming the remedy: CUDA and ROCm; host-staged Metal
assembly and Metal's non-default regular or singular kernel modes; interior
FEM solves; a coupled request without the frequency-invariant cache; a
plan for another mesh, symmetry or a partial element set; an assembly cache
built for another plan; the tensor near correction alongside it; and a
wavenumber beyond the cache's `k_max`.
