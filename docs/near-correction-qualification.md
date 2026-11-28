# Static near correction: qualification record (C4)

Status: **stopped at the thin-walled horn (Q5) by the stop rule.** Q0 passes;
Q5 misses the energy gate at 90-121 Hz, outside the accepted 20-45 Hz
residual. Q1-Q4, Q6-Q8, G-routes, G-near, G-phasor and G-speed were not run
on this branch, by that rule. This record is the evidence for the decision. The raw results and the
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

As frozen on 27 Nov, with the owner's amendments of 28 Nov:

- **Same-mesh energy rule.** At a frequency above the Re Zii floor where the
  fixed energy limit is missed, BEAT's energy error with the correction on
  must be at most 1.1 times Metal-BEM's on the same mesh.
- **Thin-walled horn residual.** From 20 to 45 Hz the following are accepted:
  - energy down to 0.957;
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
| G-energy within 20-45 Hz, above the floor | 0.928 at 33.0 Hz, 0.943 at 36.5 Hz, 0.957 at 40.3 Hz (20-30 Hz is below the floor, not gated) | same | open: below the stated 0.957 at 33-36 Hz, see note |
| **G-energy outside 20-45 Hz** | **\|E - 1\| up to 3.59e-2 at 90-121 Hz; 1.12-1.18x the oracle** | **same** | **no** |
| G-passive | yes | yes | yes |

Note on the 20-45 Hz rows (an open question for the owner):

- Re Z inside the window stays within the residual's bounds: 3.59e-2 above
  the floor (bound 3.6e-2) and 3.47e-4 of |Z| below it (bound 3.5e-4).
- From 20 to 30 Hz Re Zii is below the floor, so G-energy does not apply there.
- Above the floor inside the window, the energy is 0.928 at 33.0 Hz and 0.943
  at 36.5 Hz, below the residual's stated 0.957. The 27 Nov residual named
  0.93 at 33-36 Hz; whether "down to 0.957" was meant to cover these points is
  the owner's call. Read literally, they are a second miss.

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

## Not run

By the stop rule, none of the following ran on this branch:

- Q1 (tubes), Q2, Q3, Q4 (real FEM exteriors), Q6, Q7 and Q8;
- G-routes, G-near and G-phasor on real meshes;
- G-speed.

Their harness is ready.

What has run instead:

- **Unit tests.** On the CPU at this branch: G-routes, Q8 bit-identity, both
  phasor conventions and the refusals.
- **On Metal hardware**, at `6f447ce`: the Metal route tests (including the
  large-panel combination) 176 passed, the large-panel tests 151, the host
  tests 1,387, kernel coverage 84 after regenerating the inventory, and the
  compiled Metal near-correction tests 23.
