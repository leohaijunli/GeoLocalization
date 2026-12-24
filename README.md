# LTC Stage 11 Geolocalization

This repository contains only the **Stage 11 LTC geolocalization algorithm, LTC simulation/evaluation code, and frozen results**. The localization task is **1 Hz global absolute geolocalization against an existing orthophoto + DSM**, not high-rate local VIO.

## What is kept

- `trailfix/core/` — Stage 11 online localization core:
  - `filter.py`: 15-state ESKF / robust filter, delayed-state buffer
  - `online.py`: async online coordinator, 40 s latency horizon, quality/velocity/heading/NIS gating
  - `online_refit.py`: IMU-preintegrated velocity refit + DSM-VO fast path
  - `dsm_vo.py`: DSM-raycast KLT visual odometry (31 px window, 4 pyramid levels, low-texture pre-gate)
  - `scene_gate.py`: low-texture water detector and `default` / `water_landmark` visual routing
  - `map_store.py`, `matcher.py`, `pregate.py`, `xfeat.py`, `vo_bridge.py`: map/matching support used by the LTC simulation
- `lab/ltc/` — LTC dataset preparation, visual/landmark experiments, replay utilities, docs, and `results/`
- `lab/ltc/stage11_assets/` — frozen visual-observation JSONs and INS reference slices used by the Stage 11 evaluation
- `lab/ltc/stage11_results/` — reproducible Stage 11 evaluation results (`summary.json`, per-scene JSONs)
- `tests/` — Stage 1–11 and LTC unit tests

## Stage 11 results (LTC)

| Scene | Visual branch | Outputs | Median | RMSE | P95 | Max | ≤5 / ≤10 / ≤25 m |
|---|---|---:|---:|---:|---:|---:|---|
| `forest01` | default | 13 | 6.85 m | **8.92 m** | 16.10 m | 18.06 m | 3 / 10 / 13 |
| `suburb01` | default | 14 | 2.39 m | **2.84 m** | 4.63 m | 4.69 m | 14 / 14 / 14 |
| `urban01` | default | 14 | 1.94 m | **2.30 m** | 3.72 m | 4.41 m | 14 / 14 / 14 |
| `forest02` | default | 14 | 7.05 m | **6.56 m** | 8.81 m | 9.71 m | 5 / 14 / 14 |
| `water_base` | water_landmark (auto) | 14 | 11.72 m | **13.53 m** | 20.15 m | 23.60 m | 3 / 5 / 14 |
| `water_landmark` | default (landmark visual input) | 14 | 11.72 m | **13.53 m** | 20.15 m | 23.60 m | 3 / 5 / 14 |

The `water_base` row is routed automatically from its low-texture water score (median 0.647 vs threshold 0.35) to the landmark visual branch.

See `lab/ltc/stage11_results/README.md` for the full table, timing/gating counters, and notes.

## Run the Stage 11 simulation

Prepared LTC case directories are expected under `--cache` (created by `lab.ltc.ltc_forest_inputs` and `lab.ltc.ltc_forest_map`; see `lab/ltc/` docs and `TECHNICAL.md`):

```powershell
# from repository root, using a Python environment with requirements.txt installed
python -m lab.ltc.ltc_stage11_eval `
  --cache <prepared_ltc_cache> `
  --assets lab/ltc/stage11_assets `
  --out <new_output_dir>
```

To reproduce the committed `lab/ltc/stage11_results`:

```powershell
python -m lab.ltc.ltc_stage11_eval `
  --cache <prepared_ltc_cache> `
  --assets lab/ltc/stage11_assets `
  --out lab/ltc/stage11_results_repro
```

## Stage 11 design summary

1. **1 Hz absolute global update** with continuous 200 Hz IMU preintegration / ESKF propagation.
2. **Async delayed visual fixes**: 40 s snapshot horizon with uniform snapshot decimation; fixes arriving later than the horizon count as out-of-window and request a `global_full` reacquisition job.
3. **Quality-scaled fix covariance**: raw LTC pose quality (`inliers`, `hull_fraction`, `median_px`) maps through `observation_cov()` and `pose_quality=`.
4. **Joint fix gate**: speed, heading and prior+measurement Mahalanobis NIS gates before fusion/refit.
5. **DSM-raycast KLT VO**: 31 px / 4-level KLT tracks on 1 Hz forest frames; skips frames that already have a visual fix; low-texture water pre-gate avoids expensive raycasting on water.
6. **Water fallback routing**: low-texture fraction ≥ 0.35 routes to the `water_landmark` visual branch.
7. **No GTSAM dependency** in the retained algorithm path.

## Fast-search ablation (opt-in)

The visual front-end CLI (`lab/ltc/ltc_forest_vision.py`) exposes opt-in
switches that speed up the expensive no-prior/fallback searches while keeping
the default path bit-exact: `--early-exit-on-strict` (stop once a confident
strict pose with `>= 3 * minimum_inliers` inliers is found),
`--prior-heading-fallback-only` (retry only the prior heading rotation during
global fallback, escalating to the remaining rotations if the single-heading
pass finds neither a pose nor any soft near-miss), and `--prune-global-pairs`
(rank full-tile global candidates with a cheap descriptor-NN + RANSAC
homography prefilter and run LightGlue only on the top `--prune-top-k` pairs).
The first two can be enabled together with `--fast-search`. See
`lab/ltc/FAST-SEARCH.md` for the ablation protocol and measured results.

## Tests

```powershell
python -m unittest discover -s tests
```

The retained LTC/Stage11 test suite covers Stage 1–8, Stage 10–11 robustness, and the LTC forest/water simulation helpers; GTSAM/Stage9 experiments and non-LTC TrailFix web/guide code were removed during repository cleanup.
