# Static near correction: qualification record (C4)

Status: **every gate passes as the owner amended them, except G-speed, which
waits for an idle machine.** Q0-Q8, G-phasor, G-near and G-routes (CPU at
1e-12; Metal at 2e-5 under the seventh amendment) pass. This record is the
evidence for the decision. The raw results and the
harness are kept with the project's qualification records, outside this
repository; the numbers here are copied from them.

## What was qualified

| Item | Value |
|---|---|
| Engine under test | this branch, rebased onto `0a8afd0` (large panels). Q0 and Q5 ran on the tree of `1f3b62a` plus the C3 test commits (commit `3a61cc6`, since replaced by the rebase below) |
| Reference ("pin") | BEAT `0a8afd0`, correction off |
| Oracle | Metal-BEM: an independent float32 Burton-Miller solver (not published; its records are reused from the 27-28 Nov runs: same oracle, same meshes) |
| Engines | BEAT CPU float64 and BEAT Metal float32, correction off and on (`static`, P(0.5, 0.3)) |
| Meshes | fixed: no refinement and no mesh changes |

What differs since then changes no number in these cases: a cache key (not
reached without large panels) and an error message in the large-panel
reconcile's review fixes, test helpers, docs, and the Metal kernel inventory
(precompile only). Neither case reaches `k * h = 6` (Q0: about 0.8 at 4.9
kHz), so the large-panel correction does not run in them.

## Gates

As frozen on 27 Nov, with the owner's amendments of 28 Nov (three rounds):

- **Same-mesh energy rule.** At a frequency above the Re Zii floor where the
  fixed energy limit is missed, BEAT's energy error with the correction on
  must be at most 1.1 times Metal-BEM's on the same mesh. (No Q4 case needs
  it.)
- **G-routes Metal, seventh round, decided after its result and changing its
  verdict:** Metal against CPU Float32 operators within 2e-5 (frozen at 1e-6), BEAT's
  existing Metal route unit-test tolerance.
- **Tubes (Q1), fourth round, decided after Q1's result and changing its
  verdict:** the analytic gate is judged against Metal-BEM on the same mesh,
  Re z_L within 2% for ka <= 0.3 above the Re Zii floor (below it, G-small's
  2e-4 of |Zii| applies, as for every Re Z gate). (ka)^2/4 and the end
  corrections remain as information.
- **Thin-walled horn (Q5) only:** where both of those are missed outside
  20-45 Hz, BEAT passes if its energy balance is within 1e-2 absolute of
  Metal-BEM's on the same mesh.
- **Thin-walled horn residual.** From 20 to 45 Hz the following are accepted:
  - energy down to 0.93, with the owner naming 0.928 at 33 Hz as covered
    (applied as 0.928 or more, the narrowest reading of that answer);
  - Re Z up to 3.6e-2 above the floor;
  - Re Z up to 3.5e-4 of |Z| below the floor.

  Outside 20-45 Hz every gate applies as written.
- **No other gate is loosened.**

The fixed limits:

| Gate | Limit |
|---|---|
| G-self | Zii within 5e-3 |
| G-small | Re Zii within 2e-2 above the floor (2e-4 of \|Zii\| below it), Im Zii within 2e-2 |
| G-energy | 1e-3 on Q0, 3e-2 on Q5, 1e-2 elsewhere |
| G-noreg-off | correction off is bit-identical to the pin |
| G-noreg-on | Q8 bit-identical to the pin; the two smooth FEM exteriors within 2e-3 |
| G-analytic, Q1 | as frozen: Re z_L / ((ka)^2/4) within 2% for ka <= 0.3, secondary end correction against 0.660, 0.640, 0.630 within 3%; replaced by the fourth round above |
| G-analytic, Q2 | first three cavity modes within 0.5% |
| G-analytic, Q3 | Re Z and Im Z within 2e-2 of the tube's, with the G-small floors |
| G-phasor | exp(+iwt) result is the conjugate of exp(-iwt): CPU 1e-10, Metal 1e-5 |

## Q0: sphere, a = 50 mm, 1,080 faces whole (540 on the x half, 270 on the xy quarter)

Two sources, pulsating and translating, at 11 frequencies from 20 Hz to
4.9 kHz. The correction selects 3,692 pairs on the quarter.

| Gate | Result | Pass |
|---|---|---|
| G-noreg-off | bit-identical to `0a8afd0`; CPU and Metal; 3 cuts x 2 sources | yes |
| G-self, correction on | at most 2.2e-4 (off: 7.9e-4) | yes |
| G-small, correction on | Re Z at most 1.1e-2 above the floor (off: 4.2e-2, a failure) | yes |
| G-energy, amended | fixed 1e-3 missed at the lowest frequencies above the floor on every engine, the oracle included; BEAT on is at most 1.085x the oracle there (worst: Metal, xy cut, pulsating, 20 Hz) | yes |
| G-passive | every engine | yes |
| Analytic, on not worse than off | \|dZ\|/\|Z\|: 0.0098 vs 0.0099 pulsating, 0.0186 vs 0.0187 translating. Re Z: 1.44e-2 vs 4.1e-2, and 2.92e-2 vs 2.95e-2 | yes |
| On vs pin, \|dZii\|/\|Zii\| | at most 5.8e-4 | (info) |

## Q5: thin-walled horn, 4,090 faces, 24 frequencies from 20 to 200 Hz

The correction selects 67,688 pairs:

- tier 1: 2,238 regular and 3,851 singular;
- band: 58,284 regular and 3,315 singular.

Results on this branch are bit-identical to the pre-rebase branch.

| Gate | CPU on | Metal on | Pass |
|---|---|---|---|
| G-noreg-off vs `0a8afd0` | bit-identical | bit-identical | yes |
| G-self vs Metal-BEM | 4.04e-3 | 4.01e-3 | yes |
| G-small outside 20-45 Hz | Re Z at most 1.23e-2 | 1.23e-2 | yes |
| G-small within 20-45 Hz | Re Z 3.6e-2 above the floor; 3.5e-4 below it | same | accepted residual |
| G-energy within 20-45 Hz, above the floor | 0.928 at 33.0 Hz, 0.943 at 36.5 Hz, 0.957 at 40.3 Hz (20-30 Hz is below the floor, not gated) | same | yes (third amendment; under the second round's 0.957 it was open, see note) |
| G-energy outside 20-45 Hz | \|E - 1\| up to 3.59e-2 at 90-121 Hz; 1.12-1.18x the oracle; within 5.6e-3 of the oracle's balance | same | yes (third amendment; no under the second round) |
| G-passive | yes | yes | yes |

Note on the 20-45 Hz rows (an open question for the owner):

- Re Z inside the window stays within the residual's bounds: 3.59e-2 above
  the floor (bound 3.6e-2) and 3.47e-4 of |Z| below it (bound 3.5e-4).
- From 20 to 30 Hz Re Zii is below the floor, so G-energy does not apply there.
- Above the floor inside the window, the energy is 0.928 at 33.0 Hz and 0.943
  at 36.5 Hz. Under the second round's 0.957 these were open; the owner's
  third round (energy down to 0.93, 0.928 named as covered) accepts them.

Without the correction, Q5's energy error reaches 5.5 (that is, 550%) and its Re Z
error 1.8 (180%).

### Energy balance, correction on (CPU; Metal agrees to 3e-4)

| f, Hz | BEAT | Metal-BEM | \|E - 1\| | Ratio to oracle | Verdict |
|---:|---:|---:|---:|---:|---|
| 81.2 | 0.9743 | 0.9771 | 0.0257 | 1.12 | pass (under 3e-2) |
| 89.8 | 0.9680 | 0.9715 | 0.0320 | 1.12 | **fail** |
| 99.2 | 0.9645 | 0.9688 | 0.0355 | 1.14 | **fail** |
| 109.7 | 0.9641 | 0.9697 | 0.0359 | 1.18 | **fail** |
| 121.2 | 0.9678 | 0.9722 | 0.0323 | 1.16 | **fail** |
| 134.0 | 0.9771 | 0.9798 | 0.0229 | 1.13 | pass (under 3e-2) |

What the table shows:

- **The oracle also misses the fixed limit at 99-110 Hz.** Its \|E - 1\| is
  3.1e-2 there.
- **BEAT tracks it closely, but with a consistent offset.** BEAT's energy is
  within 0.6% of the oracle's across 66-200 Hz, slightly on the side away from
  1, so the ratio of the two errors exceeds 1.1 at most of those frequencies.
- **Earlier reports missed this band.** The 28 Nov report gave Q5's largest
  energy error outside 32-37 Hz as the single value at 40 Hz, and so missed
  90-121 Hz.

## Q5 under the third amendment

The third round was decided after Q5's result was known, and it changes Q5's
verdict from fail to pass. Read against it, Q5 passes:

- Outside the window, the four points that miss both 3e-2 and the 1.1x
  ratio (89.8-121 Hz) are within 5.6e-3 of Metal-BEM's balance (bound 1e-2).
- Inside the window, the lowest gated energy is 0.928 at 33.0 Hz (bound 0.93,
  0.928 named as covered); Re Z holds its figures.

## Q8, Q1 and Q4

Ran at `0db6abe` (code as at `6f447ce`).

| Case | Gate | CPU on | Metal on | Pass |
|---|---|---|---|---|
| Q8 (zero selection) | G-noreg-on: on bit-identical to the pin | yes | yes | yes |
| Q8 | G-noreg-off, energy, passive | bit-identical; \|E-1\| 7.3e-5 | 7.5e-5 | yes |
| Q1 tubes, t/a = 0.05, 0.02, 0.01, whole and quarter | G-noreg-off | bit-identical | bit-identical | yes |
| Q1 | G-self vs Metal-BEM | at most 1.1e-3 | 1.1e-3 | yes |
| Q1 | G-small, G-energy (1e-2), passive | pass; \|E-1\| at most 4.5e-3 | 5.4e-3 | yes |
| Q1, t/a = 0.01, quarter | G-phasor | 0 | 5.4e-6 | yes |
| Q1 | G-analytic, fourth round: Re z_L vs Metal-BEM, ka <= 0.3, above the floor | at most 0.48% | at most 0.59% | yes |
| Q1 | information: vs Metal-BEM at every ka (0.05-0.1 are below the floor) | up to 5.1% | up to 4.9% | (info) |
| Q1 | information: Re z_L / ((ka)^2/4) | worst 2.3-2.8% off (ka 0.25-0.3) | 2.2-2.7% | (info; failed the frozen gate) |
| Q1 | information: end correction | 0.630-0.635, 0.616-0.622, 0.609-0.616 against the plan's 0.660, 0.640, 0.630 (Levine-Schwinger, zero thickness: 0.6133) | same | (info) |
| Q4, two smooth FEM exteriors | G-self, G-small, G-energy | at most 1.4e-3; pass; at most 2.7e-3 | same | yes |
| Q4, the same two | G-noreg-on (within 2e-3 of the pin) | 2.7e-7 | | yes |
| Q4, four-driver FEM exterior | G-energy (fixed 1e-2) | 0.9999-1.0004 (Metal-BEM 0.9976-1.0004) | same | yes |
| Q4 | G-noreg-off, passive | bit-identical; yes | same | yes |

This model carries its own medium (rho 1.18, c 345); its energies are computed
with it. A first report used the default air and showed a flat 1.4% deficit
on every engine, which was that mismatch, not a solver property.

### Q1's analytic miss

- **It is not the correction's doing.** With the correction off, Re z_L
  comes out negative (ratio -0.84 to -567): the uncorrected thin-walled tube is
  unusable. With it on, the ratio is 0.97-1.01.
- **Every engine misses, the oracle by more.** Metal-BEM's ratio is
  0.953-0.987 (worst 3.2-4.7% off). BEAT on agrees with Metal-BEM's end
  correction to 1e-3 at every thickness.
- **The miss grows smoothly with ka** from ka = 0.1 (about -0.5%) to -2.8%
  at 0.3, as a higher-order term would (below ka = 0.1, Re Z is about 1e-3 of
  \|Z\| and CPU and Metal differ by up to 1.3%), and both references are leading-order or
  quoted, not computed: (ka)^2/4 is the low-ka limit for a thin unflanged
  pipe, and the plan marked the end-correction values "not verified".
- **Superseded by the fourth round.** Before it, whether to judge Q1 against a computed
  reference (Levine-Schwinger with wall thickness) or against the oracle on
  the same mesh is the owner's decision.

## Coupled cases (Q2, Q3, Q6, Q7)

Q3 and Q7 ran at `2ea03dc`, Q2 (all six engines) at `eac6670`, Q6 at
`2612da1`; code as at `6f447ce`. The sixth amendment (owner, after the Q2
result) drops Q2's analytic mode check from this qualification and judges Q2
on its no-regression, parity and energy gates, which pass; the cavity is to be
investigated separately.

| Case | Gate | CPU on | Metal on | Pass |
|---|---|---|---|---|
| Q7 thin baffle and FEM chamber, whole and x half | G-energy (1e-2) | \|E-1\| at most 2.9e-3 (off: up to 0.60) | 2.5e-3 | yes |
| Q7 | G-noreg-off; Metal vs CPU (on) | bit-identical; 1.1e-7 | | yes |
| Q3 tube with FEM interior | G-analytic (Re and Im within 2e-2, floors) | Re at most 1.10e-2, Im 6.2e-3 | same | yes |
| Q3 | G-energy; G-noreg-off | \|E-1\| 1.8e-3; bit-identical | 2.0e-3 | yes |
| Q2 cavity | G-noreg-off (CPU and Metal); on vs pin; Metal vs CPU (on) | bit-identical; 4.7e-10; 1.6e-7 | bit-identical; 0 (below Float32 resolution; 98 pairs selected) | yes |
| Q2 | G-energy (1e-2) | \|E-1\| 4.1e-3 | 7.8e-3 | yes |
| Q2 | information (sixth round dropped the mode check): modes within 5% of analytic | no resonance located within +-5% of any mode | same | (info) |
| Q6 single-driver FEM model (regression case) | G-energy (1e-2); within 2e-3 of the pin; G-noreg-off | 0.9997-0.9999; 4.5e-5; bit-identical | same; Metal vs CPU 1.7e-5 | yes |

### Q2: no cavity resonance near the analytic modes

- **The search.** After the first run (nine points within +-1.2% of each mode,
  where the response had no peak), the harness was changed: a +-5% scan at 1%
  steps, then +-1% at 0.25% steps around each engine's own coarse maximum. A
  mode counts as located only with an interior |p| peak at least 10% above
  both band edges and a phase swing of at least 90 degrees. The 0.5% gate
  was then made information only by the owner, provided no mode is more than
  5% off.
- **The result.** On every engine, correction on or off, no band holds a
  resonance. At the loudest node, |p| across +-5% of the first mode rises
  smoothly by 11% with 2 degrees of phase change; across the second and third
  it has broad minima near -1% and -4% and rises to the band edges, with no
  sharp peak. The refined bands sit at the coarse edges and stay flat.
- **It is not the correction's doing.** On Q2 the correction moves the
  driver's velocity and current by 4.7e-10 against the pin.
- **What it means is open.** The response does not show the rigid-box modes
  the gate assumes; whether the case (driver-loaded cavity, damping, the
  analytic box dimensions) or the coupled solve is the cause is not settled
  here; it is a separate investigation.

## G-near and G-routes (code as at `2612da1`; the correction-off run at `23ad84b`, docs only since)

| Gate | Result | Pass |
|---|---|---|
| G-near, tubes (t/a = 0.01), thin-walled horn, thin baffle: tier 1 within 1e-6 of a converged reference | at most 9.1e-9 (150 sampled pairs per tier and k) | yes |
| G-near, band within 1e-4 | at most 7.5e-5 (thin-walled horn) | yes |
| G-routes, CPU routes against each other (Float64), tube quarter and baffle half | at most 6.6e-15 | yes |
| G-routes, Metal against CPU Float32 operators, within 2e-5 (seventh round; frozen at 1e-6) | H, fused LHS and combined A up to 1.0e-5; S, D up to 1.3e-6; K', RHS and C below 1e-6 | yes (no at 1e-6) |

- On H, Metal is 1.4e-6 (tube quarter) and 1.3e-6 (baffle half) from the CPU
  Float64 operators. CPU Float32 against Float64 was not measured; by the
  triangle inequality it is at least 8.8e-6 and 4.9e-6 there, so for H Metal
  is the closer of the two Float32 engines and most of the 1.0e-5 between them
  is CPU Float32 rounding. For K', Metal is nearer CPU Float32 (2-4e-7) than
  Float64 (1.2-3.4e-6), as expected when both share a Float32 error.
- Against Float64, Metal misses 1e-6 too (up to 3.4e-6), so the frozen gate
  fails against either reference.
- **With the correction off the gap is the same or larger** (owner's request,
  29 Nov; same script and cases, run at `23ad84b`, whose correction-off path is
  bit-identical to the pin by G-noreg-off): Metal against CPU Float32 is 1.37e-5 on H,
  the fused LHS and combined A on the tube quarter (on: 1.02e-5) and 6.2-6.3e-6
  on the baffle half (on: 6.1-6.2e-6); S and D 1.1-3.5e-6 (on: 1.1-1.3e-6). The
  1e-6 miss is consistent with Float32 rounding in the base Metal and CPU
  kernels and predates the correction, which slightly reduces it. Against CPU
  Float64 the correction helps more on the baffle half: D and K' are
  2.1-2.3e-5 off, 2.4-3.4e-6 on.
- The Metal route unit tests hold Metal to the CPU at 2e-5; the frozen C4 gate
  is 1e-6.
- **Seventh amendment (owner, 29 Nov, after this result and the correction-off
  run):** Metal against CPU Float32 is judged at 2e-5, the tolerance BEAT's Metal route
  unit tests already use. It turns G-routes Metal from fail to pass; with the
  correction off Metal also stays within 2e-5 of CPU Float32 (1.37e-5), though
  not of CPU Float64 on the baffle half (D, K' 2.1-2.35e-5).


## Not run

- G-speed: it waits for an idle machine (the owner, 29 Nov). Its harness is
  ready.

What has run instead:

- **Unit tests.** On the CPU at this branch: G-routes, Q8 bit-identity, both
  phasor conventions and the refusals.
- **On Metal hardware**, at `6f447ce`: the Metal route tests (including the
  large-panel combination) 176 passed, the large-panel tests 151, the host
  tests 1,387, kernel coverage 84 after regenerating the inventory, and the
  compiled Metal near-correction tests 23.
