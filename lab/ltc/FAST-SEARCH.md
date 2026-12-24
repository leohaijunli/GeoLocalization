# Fast-search ablation (opt-in): early exit + prior-heading-only fallback

The Stage 13 visual front-end is dominated by RaCo-ALIKED + LightGlue ONNX
inference on CPU. On the long/cross-season clips the expensive frames are:

- `global` (no causal prior, e.g. first frame): 4 rotations x 25 tiles = 100 pairs, 60-87 s
- `fallback_global` (prior-local search missed): all 4 rotations x all tiles again
- `prior_local` (tracked frames): 1 rotation x 1-4 tiles = 1-4 pairs, 2-5 s

**Both shortcuts below are opt-in and default OFF.** With the default settings
the frozen Stage 11/12/13 outputs remain bit-exact.

## Switches

`lab/ltc/ltc_forest_vision.py` and its CLI:

| Flag | Effect |
|---|---|
| `--early-exit-on-strict` | Stop evaluating remaining tiles/rotations once a **confident** strict pose is found. Confident means strict `inliers >= 3 * minimum_inliers` (default 60), so a weak strict lock cannot short-circuit the search. |
| `--prior-heading-fallback-only` | During `fallback_global` with a causal prior present, retry only the prior heading rotation (1 quarter-turn) over all tiles instead of all 4 rotations. |
| `--fast-search` | Enable both switches. |

Python API: `visual_row(..., early_exit_on_strict=..., prior_heading_fallback_only=...)`
and `estimate(..., early_exit_on_strict=..., prior_heading_fallback_only=...)`.

## Why the confidence gate matters

An early ablation without the `inliers >= 3 * minimum_inliers` gate let the
first frame of `suburb_summer_11s` (`215700`, a no-prior `global` frame) stop on
a 28-inlier strict solution. That locked 62.6 m away from the frozen pose and
the fused ESKF RMSE degraded from 10.26 m to 38.27 m. Requiring a confident
strict pose (>= 60 inliers) restores the frozen first-frame search: the pose
differs by at most 9.3 m and fused RMSE is 9.73 m (slightly better than frozen).

## Measured results

Frozen baseline = `<cache>/long_assets/<case>_stage13_visual.json`
(Stage 13 flags: adaptive acceptance, no-centre-in, merge tile correspondences,
DSM sigma 1.5 m). Fast = same flags plus `--fast-search`. Fusion evaluation
uses `ltc_stage11_eval.run_case` with `use_info_matrix=True,
use_multi_hypothesis=True`.

| Case | Frames | Frozen latency | Fast latency | Speedup | Same status | Max pose diff | Fusion RMSE frozen -> fast | Fusion max frozen -> fast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `suburb_winter_11s` | 12 | 126.12 s | 83.28 s | 1.51x | 12/12 | 7.89 m | 3.63 -> 3.55 m | 7.11 -> 6.22 m |
| `suburb_summer_11s` | 12 | 472.12 s | 212.41 s | 2.22x | 12/12 | 9.34 m | 10.68 -> 9.73 m | 17.99 -> 13.52 m |
| `water_long_31s` | 32 | 1392.7 s | 530.6 s | 2.63x | 32/32 | 0.00 m | 5.46 -> 5.46 m | 14.77 -> 14.77 m |
| `suburb_long_31s` | 32 | 539.8 s | 416.7 s | 1.30x | 32/32 | 13.10 m | 3.67 -> 3.46 m | 7.40 -> 7.40 m |
| `forest_long_31s` | 32 | 800.7 s | 759.3 s | 1.05x | 32/32 | 0.00 m | 6.18 -> 6.18 m | 18.53 -> 18.53 m |

Per-frame mechanics (CPU, 4 threads, single-frame latency):

- `suburb_winter_11s`: 11 `prior_local` frames drop from 4 tiles to 1 tile
  (1 pair) and run in 2.0-2.4 s (~0.42-0.50 fps); the no-prior first frame
  `163900` is still `global` and takes 59.96 s (66 pairs).
- `suburb_summer_11s`: 4 `fallback_global` frames drop from 4 rotations/100
  pairs to 1 rotation/25 pairs (86-91 s -> 22-24 s); `global` first frame
  `215700` stays at 100 pairs (86.86 s); `prior_local` frames take 4.3-5.3 s.

`forest_summer_11s` is not accelerated by these switches: it has no usable
prior and finds no reliable strict matches (0/12), so early exit never fires
and it remains at ~103 s/frame.

## Reproduce

```powershell
python -m lab.ltc.ltc_fast_search_eval `
  --models <onnx_models_dir> `
  --cache <prepared_ltc_cache> `
  --out <new_output_dir> `
  --cases suburb_winter_11s suburb_summer_11s water_long_31s suburb_long_31s forest_long_31s
```

The runner injects the cross-season cases, calls `estimate(..., fast_search=True)`
without touching frozen files, and compares each frame with the frozen Stage 13
visual JSON (status, pose difference, inliers, searched rotations, pairs,
latency). Results are written to `<out>/fast_search_summary.json`.

## Tests

```powershell
python -m unittest tests.test_fast_search
```

Covers: default evaluates all tiles/rotations; confident strict pose triggers
early exit; weak strict pose does not; `--prior-heading-fallback-only` retries
only the prior rotation during fallback while the default still retries all 4;
escalation to the remaining rotations when the single-heading pass has neither
pose nor soft records (and skipping escalation when soft records exist);
`--prune-global-pairs` evaluates only the top-K ranked pairs and falls back to
the remaining pairs when the shortlist yields nothing.

The pruning ablation can be rerun with
`ltc_fast_search_eval --prune-global-pairs --suffix _fast_prune` (the runner
enables the fast-search shortcuts by default; use `--no-early-exit` /
`--no-prior-heading-fallback-only` to separate the effects).

## Algorithmic global-pair pruning (opt-in)

`--prune-global-pairs` (optional `--prune-top-k`, default 8) targets the
no-prior `global` frames and full-tile `fallback_global` searches. Instead of
running LightGlue on all 100 (4 rotations x 25 tiles) or 112 (4 x 28) pairs,
`_rank_global_pairs` in `ltc_forest_vision.py`:

1. reuses the already-extracted RaCo-ALIKED query descriptors (one ONNX
   extraction per rotation) and the cached reference tile descriptors;
2. computes a mutual nearest-neighbour descriptor match for every pair
   (~0.4 s for 100 pairs);
3. shortlists the 40 pairs with the most mutual matches and runs a cheap
   RANSAC homography check on the query-pixel -> map-metre correspondences
   (~1.9 s for the shortlist);
4. ranks pairs by (homography inliers, mutual NN) and evaluates only the top
   8 with LightGlue + PnP; chosen tiles of a rotation still go through the
   regular joint-PnP merge. If the shortlist yields neither a pose nor any soft
   near-miss record, the remaining pairs are searched normally.  Note: this
   fallback does not trigger when the shortlist produces only soft records
   that are later rejected (see the two status regressions below).

Descriptor prefilter validation on the no-prior global frames (top-8 LightGlue
+PnP ~6 s vs 86-96 s for the full 4 x 25/28 search):

| Case / frame | Frozen accepted pose | Top-8 pruned result | Prefilter time |
|---|---|---|---:|
| `suburb_summer_11s` 215700 | 47 inl | 39 inl strict, 0.0 m from frozen | 1.9 s |
| `suburb_winter_11s` 163900 | 99 inl | 76 inl strict, 0.0 m | 1.9 s |
| `suburb_long_31s` 176400 | 52 inl | 39 inl strict, 0.0 m | 1.9 s |
| `water_long_31s` 75100 | 54 inl | 41 inl strict, 0.0 m | 2.0 s |
| `forest_long_31s` 109500 | ambiguous | 32/30 inl strict candidates | 1.9 s |

End-to-end results with `--fast-search --prune-global-pairs` (CPU 4 threads,
Stage13 `info+MH` fusion; the 6 Stage13 cases plus two derived 12-frame
cross-season clips):

| Case | Frozen latency | Pruned latency | Speedup | Same status | Max pose diff | Fusion RMSE frozen -> pruned | Fusion max frozen -> pruned | Outputs frozen -> pruned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `suburb_winter_11s` | 126.12 s | 32.42 s | 3.89x | 12/12 | 7.89 m | 3.63 -> 3.33 m | 7.11 -> 5.79 m | 12 -> 12 |
| `suburb_summer_11s` | 472.12 s | 136.50 s | 3.46x | 12/12 | 13.05 m | 10.68 -> 6.55 m | 17.99 -> 10.36 m | 12 -> 12 |
| `forest_winter_11s`* | — | — | — | — | — | 9.31 -> 4.07 m | 18.53 -> 6.83 m | 12 -> 11 |
| `water_long_31s` | 1392.67 s | 362.28 s | 3.84x | 31/32 | 0.00 m | 5.46 -> 5.91 m | 14.77 -> 14.77 m | 32 -> 32 |
| `suburb_long_31s` | 539.83 s | 343.58 s | 1.57x | 32/32 | 14.41 m | 3.67 -> 4.23 m | 7.40 -> 13.96 m | 32 -> 32 |
| `suburb_autumn_11s`* | — | — | — | — | — | 4.20 -> 5.43 m | 7.40 -> 13.96 m | 12 -> 12 |
| `forest_long_31s` | 800.67 s | 593.73 s | 1.35x | 31/32 | 16.88 m | 6.18 -> 3.75 m | 18.53 -> 9.01 m | 32 -> 31 |
| `forest_summer_11s` | 1239.68 s | 1186.61 s | 1.05x | 12/12 | — | 0 outputs | — | 0 -> 0 |

\* derived: first 12 frames of `forest_long_31s` / `suburb_long_31s`.

Mechanics: `suburb_winter_11s` first frame `163900` drops from 100 pairs / 82 s
to 1 pair / 7.8 s (the top-ranked pair is a confident 75-inlier strict pose, so
early exit fires); `suburb_summer_11s` first frame `215700` drops from 100
pairs / 84.6 s to 8 pairs / 14.0 s; its 4 `fallback_global` frames stay at
1 rotation x 25 tiles (22-28 s, or early exit at 12 tiles for 216150/216200).
`water_long_31s` improves from 1392.7 s to 362.3 s (3.84x), `forest_long_31s`
from 800.7 s to 593.7 s (1.35x), `suburb_long_31s` from 539.8 s to 343.6 s
(1.57x).  `forest_summer_11s` has no reliable matches (0/12) in both versions,
so the shortlist always falls back to the remaining pairs (1.05x only).

Pruning is **not zero-regression yet**:
- `forest_long_31s`, `suburb_winter_11s`, `suburb_summer_11s` improve in RMSE.
- `water_long_31s` regresses by +0.45 m RMSE, `suburb_long_31s` by +0.56 m
  (max 7.40 -> 13.96 m), and the derived `suburb_autumn_11s` clip by +1.23 m.
- Two visual status regressions: `water_long_31s` 75750 (`visual_fix`, 97
  inliers -> `no_match`; the fallback single-rotation search over 28 tiles was
  pruned to top 8 and the correct tile was not in the top 8) and
  `forest_long_31s` 109500 (`ambiguous`, 48 inliers -> `no_match`; top-8 only
  yielded three rejected soft near-misses of 46/32/30 inliers).  Losing 109500
  also drops one output in the derived `forest_winter_11s` clip (12 -> 11).
- In both cases the shortlist had soft records, so the remaining-pairs fallback
  did not trigger.

## Recall note for prior-heading-only fallback

With a single-heading fallback (`--prior-heading-fallback-only`), a few frames
whose prior heading is wrong lose the full-fallback recovery: on the long clips
this was `suburb_long_31s` 177750 (ambiguous -> no_match) and 177800
(visual_fix -> no_match) and `forest_long_31s` 110800 (visual_fix -> no_match).
All three produced **zero soft records** in the single-heading search (inliers
9-17).  The fallback therefore escalates to the remaining three rotations when
the single-heading pass finds neither a pose nor any soft near-miss; frames
that do produce soft near-misses (e.g. the water `no_match` frames) stay on the
cheap single-turn path.

The escalation restores the frozen status on all three frames (suburb_long
32/32, forest_long 32/32 same status, max pose difference 0.0 m on
forest_long).  The cost is that frames which find nothing in any rotation
escalate as well: on `forest_long_31s` all four zero-soft fallback frames
escalate (110800 is recovered, 110100/110900/110950 remain `no_match`), so the
speedup drops to 1.05x; on `suburb_long_31s` two frames escalate (1.30x); on
`water_long_31s` one zero-soft fallback frame (75500) escalates (2.63x vs
2.88x without escalation).  A cheap prefilter gate over the remaining rotations
was tested and cannot separate the recoverable frame from the no-match frames
(both show 7-10 RANSAC homography inliers), so escalation cannot be made
selective without losing recall.

Without escalation (single-heading fallback only), the same cases ran in
271.6 s (suburb_long, 1.99x) and 455.1 s (forest_long, 1.76x) but with the
three status regressions above.  The default settings remain unchanged and
bit-exact.

## Final fix2 (`_fast_prune_fix2`): usable-soft fallback + pooled joint-PnP

Two targeted fixes resolve the two issues observed in the initial pruning ablation:

1. **Usable-soft fallback check (`fast_search_prune_fallback_fix.patch`)**: in
   `_run_search`, the pruned shortlist now falls back to the remaining pairs
   whenever no strict pose is found and `_accept_soft_records(...)` accepts
   **zero** soft candidates (instead of skipping fallback on rejected soft
   near-misses).
2. **Per-rotation pooled joint-PnP (`fast_search_joint_merge_fix.patch`)**:
   `rot_pairs_by_turn` accumulates `(src, dst)` correspondences across the
   pruned shortlist and fallback passes for each rotation so `_record_joint`
   always pools the full tile set (e.g., all 28 shoreline tiles) rather than
   splitting into isolated `top-8` and `remaining-20` chunks.

All 14 unit tests in `tests.test_fast_search` pass.

### Final `_fast_prune_fix2` results (CPU 4 threads, Stage 13 `info+MH`, full)

| Case | Outputs | Frozen -> fix2 RMSE (m) | Med (m) | P95 (m) | Max (m) | <=5 / <=10 / <=25 m | Frozen -> fix2 time | Speedup | Status match |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `forest_long_31s` | 32 -> 32 | 6.18 -> **3.53** | 2.29 -> 2.17 | 11.51 -> 6.34 | 18.53 -> **8.25** | 25 / 32 / 32 | 800.7 -> 652.0 s | **1.23x** | 31/32 (`109500` ambiguous -> visual_fix; 27/28 pose exact) |
| `water_long_31s` | 32 -> 32 | 5.46 -> **5.46** | 4.19 -> 4.19 | 9.11 -> 9.11 | 14.77 -> 14.77 | 21 / 30 / 32 | 1392.7 -> 477.5 s | **2.92x** | **32/32** (21/21 poses **0.0 m** diff) |
| `forest_winter_11s`* | 12 -> 12 | 9.31 -> **4.07** | — | — | 18.53 -> **6.76** | 8 / 12 / 12 | — | — | recovered 12/12 |

Unchanged scenes from the fallback-fix full sweep (not impacted by joint-merge on 75750/109500):

| Case | Outputs | Frozen -> pruned RMSE (m) | Max (m) | <=5 / <=10 / <=25 m | Frozen -> pruned time | Speedup | Status match |
|---|---:|---:|---:|---|---:|---:|---:|
| `suburb_long_31s` | 32 -> 32 | 3.67 -> 4.23 (+0.56) | 7.40 -> 13.96 | 28 / 31 / 32 | 539.8 -> 328.6 s | 1.64x | 32/32 |
| `suburb_summer_11s` | 12 -> 12 | 10.68 -> **6.55** | 17.99 -> **10.36** | 3 / 11 / 12 | 472.1 -> 135.6 s | **3.48x** | 12/12 |
| `suburb_winter_11s` | 12 -> 12 | 3.63 -> **3.33** | 7.11 -> **5.79** | 9 / 12 / 12 | 126.1 -> 30.2 s | **4.18x** | 12/12 |
| `suburb_autumn_11s`* | 12 -> 12 | 4.20 -> 5.43 (+1.23) | 7.40 -> 13.96 | 8 / 11 / 12 | — | — | — |
| `forest_summer_11s` | 0 -> 0 | — | — | — | 1239.7 -> 1205.4 s | 1.03x | 12/12 |

\* derived: first 12 frames of `forest_long_31s` / `suburb_long_31s`.
**Note on `suburb_summer_11s` speed-gate baseline**: the frozen baseline in this table (`10.68 m`) comes from the `fast_search` eval harness; the validated Stage 13.3 `max_refit_speed_mps=70.0` `+info` baseline in the manuscript is `10.26 m`. Align both evaluations to the same `max_refit_speed_mps=70.0` setting when reporting side by side in camera-ready tables.

### Recommended configuration summary
- **Zero-regression exact mode (`--fast-search`)**: 100% status match on all 5 primary clips, **1.05x–2.63x** speedup.
- **High-efficiency Stage 13.4 mode (`--fast-search --prune-global-pairs`, fix2)**: **1.23x–4.18x** speedup, exact **0.0 m** match on `water_long_31s` (**2.92x**), strong gains on `forest_long_31s` (`6.18 -> 3.53 m`), `forest_winter_11s` (`9.31 -> 4.07 m`), `suburb_summer_11s` (`10.68 -> 6.55 m`, **3.48x**), and `suburb_winter_11s` (`3.63 -> 3.33 m`, **4.18x**). Remaining trade-off: `suburb_long_31s` `+0.56 m` RMSE (`max 7.40 -> 13.96 m`) and RANSAC call-order change on `forest_long_31s` frame `109500` (`ambiguous -> visual_fix`).

## Next levers (not in this branch)

- GPU (onnxruntime CUDA/DirectML) with batched pair matching: the no-prior
  `global` frame is ~99% ONNX inference (100 sequential pairs), so GPU batching
  is the biggest remaining speedup.
- Tune the global-pair prefilter on more no-prior frames and cut the RANSAC
  shortlist cost further (currently ~2 s per global frame).
