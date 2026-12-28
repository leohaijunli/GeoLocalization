# Conditional Cross-Tile Joint PnP and Anisotropic Information-Matrix ESKF Fusion for Cross-Terrain Aerial Visual Geo-Localization

**Authors:** [Author 1]$^{1,*}$, [Author 2]$^{1}$

$^{1}$ [Affiliation, Department, City, Country]; [email@domain.com]  
$^{*}$ Correspondence: [email@domain.com]

*(Formatted for MDPI Sensors — Draft v1.0, grounded in frozen Stage 13.3 experimental logs and the validated `max_refit_speed_mps = 70.0 m/s` sweep.)*

---

## Abstract

Visual geo-localization against archival orthophotos and digital surface models (DSMs) provides drift-free absolute positioning for aerial vehicles operating without GNSS, yet its reliability collapses outside structured urban areas due to sparse textures, partial overlap, and seasonal appearance shifts. We present a geometry- and fusion-centric aerial localization pipeline evaluated on the *Leaving the City* (LTC) benchmark across forest, shoreline water, suburban, and urban sequences, including multi-season revisits over identical archival map tiles. Rather than retraining front-end feature networks, we freeze pretrained RaCo-ALIKED and LightGlue weights and introduce three tightly coupled upgrades: (1) a causal prior-local search with adaptive near-miss acceptance and Schur-complement PnP observability gating; (2) conditional cross-tile correspondence pooling triggered only when single-tile strict solutions are absent or have fewer than $3 \times \text{MIN\_INLIERS}$ (60) inliers; and (3) first-order DSM vertical uncertainty propagation into an anisotropic $6\times6$ Fisher information matrix fused inside an asynchronous delayed-state Error-State Kalman Filter (ESKF) with on-demand multi-hypothesis (MH) branching. A 70 m/s startup velocity-refit ceiling, calibrated against 24 clip-configuration runs with zero regressions, is used throughout as an implementation setting. On 31 s long clips, horizontal RMSE drops from 21.59 m to 6.18 m in winter forest, 31.86 m to 5.46 m over shoreline water (recovering 17 shoreline frames with zero $>25\text{ m}$ false accepts), and 7.62 m to 3.67 m in autumn suburbs. On same-map cross-season 11 s suburban flights, RMSE reaches 10.26 m in summer (down from 25.45 m baseline, max error cut from 56.66 m to 16.14 m) and 1.74 m raw median / 3.29 m ESKF in winter at $7.7\times$ lower matching latency than global search. We also report dense-matcher diagnostics on summer forest (0/12 recovered by sparse matching), establishing an honest operational boundary for cross-season aerial geo-localization.

**Keywords:** aerial visual geo-localization; GNSS-denied navigation; orthophoto; digital surface model (DSM); Error-State Kalman Filter (ESKF); Fisher information matrix; cross-season localization; *Leaving the City* (LTC)

---

## 1. Introduction

Reliable global positioning in GNSS-denied environments is essential for autonomous unmanned aerial vehicles (UAVs) and light aircraft performing inspection, mapping, and emergency response. While visual-inertial odometry (VIO) provides accurate short-term relative motion, it inevitably accumulates unbounded drift without global anchors. Matching live downward-looking aerial imagery against archival georeferenced orthophotos and digital surface models (DSMs) enables drift-free 6-DoF localization without ground infrastructure [1,2].

However, real-world flights frequently transition from structured cities into unstructured natural landscapes—dense forests, shorelines, agricultural fields, and seasonal suburbs. As recently quantified by the *Leaving the City* (LTC) benchmark [3], state-of-the-art matchers trained primarily on urban imagery exhibit severe terrain-dependent degradation: even the strongest rotation-equivariant dense matcher (SE2-LoFTR) achieves only 33.3% recall at $(5\text{ m}, 5^\circ)$ over forest and 20.0% over water, while sparse matchers drop to 0.0–3.3% over water.

Analyzing failure logs on LTC reveals three distinct root causes beyond raw feature quality:
1. **Partial-footprint geometry rejection and tile fragmentation:** Over shorelines and forest clearings, valid features cluster near one edge of the frame (failing hard image-center coverage checks) and split across overlapping 550 m map tiles so that no single tile gathers enough PnP inliers.
2. **Unconditional pooling degradation on clean scenes:** Conversely, blindly pooling correspondences across overlapping tiles on well-textured winter suburban frames allows lower-quality boundary tiles to pull joint PnP poses away from cleaner single-tile fixes.
3. **Isotropic fusion:** Compressing an anisotropic PnP pose constraint into a scalar covariance discards directional observability (e.g., weak depth/along-shoreline axes). Separately, development logs surfaced an overly tight startup velocity-refit ceiling that rejected an accurate strict fix during high-speed cruise; this is a parameter-calibration issue rather than a methodological contribution, corrected in Section 3.6 and documented as a regression ablation (Table 5).

To address these system-level bottlenecks without overfitting or fine-tuning on LTC imagery, we construct a frozen-matcher, geometry- and fusion-centric localization pipeline and evaluate it under a rigorous asynchronous 1 Hz delayed-fusion protocol. **The main methodological contributions of this work are:**

1. **Conditional cross-tile joint PnP with a principled quality gate:** We pool 2D–3D correspondences across overlapping reference tiles only when a rotation yields no single-tile strict solution or when every single-tile strict pose has fewer than $3 \times \text{MIN\_INLIERS}$ (60) inliers. Isolated ablations show this recovers 17 true shoreline frames on `water_long_31s` (RMSE 31.86 m $\to$ 5.46 m, zero $>25\text{ m}$ false accepts, $1.8\times$ faster than global search) while preserving clean-scene accuracy on `suburb_winter_11s` (raw median 1.74 m vs. 4.21 m with unconditional pooling, $7.7\times$ faster than global search).
2. **Causal prior-guided recovery, DSM-uncertainty-aware anisotropic information fusion, and on-demand multi-hypothesis ESKF:** We exploit causal ESKF priors to restrict search locally and recover near-misses with acceptance-mode-inflated covariance, replace hard image-center gating with Schur-complement PnP observability, propagate first-order vertical DSM uncertainty ($\sigma_z$) via a Sherman–Morrison rank-1 update into the $6\times6$ Fisher information matrix, and gate multi-hypothesis (MH) branching behind velocity-refit completion and multimodal separation so unimodal frames preserve full delayed-refit fidelity.

Beyond these algorithmic contributions, our evaluation is terrain-stratified, multi-season, and transparent about intermediates: it reports visual match counts, raw pose error breakdowns by acceptance mode, single-factor ablations, same-map cross-season comparisons, and dense summer forest failure diagnostics including dense-matcher (LoFTR) oracle results. We likewise record a startup velocity-refit calibration fix (60 m/s $\to$ 70 m/s, zero regressions over 24 runs) purely as an engineering regression check; neither the evaluation protocol nor this threshold calibration is claimed as a methodological innovation.

---

## 2. Related Work

### 2.1. The *Leaving the City* (LTC) Benchmark and Aerial Map Matching

Schleiss et al. [3] introduced *Leaving the City* (LTC), a large-scale aerial benchmark comprising 1379 km of microlight flight trajectories across western Germany spanning multiple seasons (summer, autumn, winter), 1.65 million global-shutter grayscale images, 200 Hz IMU measurements, archival orthophotos, DSMs, and semantic land-cover masks. Crucially, LTC established a terrain-stratified evaluation protocol exposing massive recall gaps between artificial surfaces and natural environments. Under known camera-footprint crops (~33,000 queries), table-level $R_{5/5}$ (3D translation $\le 5\text{ m}$ and rotation $\le 5^\circ$) drops from 45.0–66.1% on man-made surfaces to 16.7–33.3% on forests, 5.3–9.4% on agriculture, and 0.0–20.0% on water across SIFT+LightGlue, SuperPoint+LightGlue, LoFTR, and SE2-LoFTR. LTC evaluates single-frame map localization, image retrieval (AnyLoc), and relative VO/VIO (VINS-Mono, ORB-SLAM, DROID-SLAM) separately; **it does not benchmark an end-to-end map-anchored visual-inertial ESKF navigation loop**, nor does it provide multi-tile recovery mechanisms for partial-footprint scenes.

Earlier orthophoto localization work established the core downward-looking paradigm: Kinnari et al. [1] matched UAV imagery to orthophotos within a Monte Carlo localization framework, and later addressed extreme winter–summer appearance changes through season-invariant CNN descriptors [4,5]. More recently, an ISPRS study [6] paired satellite orthophotos and DSMs with SuperPoint, LightGlue, and IRLS spatial resection for GNSS-denied relocalization. In contrast to feature-level retraining [4,5] or single-frame resection [6], our work freezes pretrained rotation-robust sparse matchers (RaCo-ALIKED [7,8] + LightGlue [9]) for zero-shot generalization and targets geometry-level pooling, observability gating, and asynchronous IMU fusion.

### 2.2. Sequence Fusion, Uncertainty Calibration, and Failure-Aware Localization

The closest temporal fusion work is Günel [10], who fuses cross-view satellite retrieval matches with VO inside a particle filter featuring failure awareness and match-rate availability prediction across 10 real UAV flights (406–2572 m altitude). While conceptually aligned in exploiting temporal priors and failure awareness, Günel uses retrieval over satellite tiles and particle filtering, whereas we operate directly on orthophoto+DSM 2D–3D PnP poses fused into a deterministic ESKF with on-demand multi-hypothesis branching.

For uncertainty modeling, Yin et al. [11] investigated base-anchored covariance calibration for DSM-assisted aerial localization across 13 covariance models, reducing update risk by 7.7% and improving negative log-likelihood by 2.57 nats. Notably, Yin et al. evaluate only already-accepted single-frame observations and explicitly note that *end-to-end navigation gains and real temporal accumulation remain untested*. Our pipeline directly fills this gap by propagating first-order DSM vertical uncertainty into a $6\times6$ Fisher information matrix and quantifying trajectory-level RMSE reductions inside an ESKF across multiple terrains and seasons. Importantly, our construction is **not** one of the 13 residual-fitted $2\times2$ covariance models in [11]: we do not fit coefficients on reference residuals or configuration ensembles, and the operational $6\times6$ information matrix uses a physically linearized, hand-set DSM uncertainty rather than a residual-calibrated observation model. For transparency, Section 5.8 reports an offline leave-one-clip-out residual-calibration diagnostic and coverage comparison against the hand-set acceptance scales; this diagnostic does not alter any default and is not claimed as the proposed model.

### 2.3. Rejected-Candidate Recovery

In visual object tracking, He and Wang [12] proposed P-SRM to selectively recover true candidates mistakenly rejected by a tracker's native gate while preserving native accepted outputs untouched. We adapt this *lossless-native-path* philosophy to aerial PnP localization: strict single-tile fixes remain unaltered, while near-miss relaxed poses are recovered only when gated by causal motion-prior consistency and/or multi-tile spatial consensus, with covariance inflated by acceptance mode. Table 1 summarizes the positioning of our work relative to the closest literature.

**Table 1.** Positioning of the proposed system relative to representative related studies.

| Study | Venue / Year | Core Paradigm | Map / Reference | Temporal Fusion | Uncertainty / Recovery | Key Difference vs. Ours |
|---|---|---|---|---|---|---|
| Schleiss et al. (LTC) [3] | ECCV 2026 | Benchmark & terrain-stratified eval | Orthophoto + DSM (footprint crop) | Evaluated separately (VO/VIO only) | None (single-frame $R_{5/5}$) | Benchmarks matchers; no map-anchored ESKF or tile pooling |
| Kinnari et al. [1] | 2022 | UAV orthophoto matching | Orthophoto | Monte Carlo filter | Particle spread | No DSM PnP, no weak-frame recovery or $6\times6$ info fusion |
| Kinnari et al. (LSVL) [4,5] | 2021–2022 | Season-invariant CNN matching | Satellite / map | Random-init recovery | Feature-level invariance | Requires learned seasonal invariance; ours is zero-shot |
| ISPRS Arch. [6] | ISPRS 2026 | SuperPoint + LightGlue + IRLS | Orthophoto + DSM | Single-frame | IRLS outlier downweighting | No conditional cross-tile pooling or ESKF fusion |
| Günel [10] | arXiv 2026 | Failure-aware cross-view + VO | Satellite retrieval | Particle filter | Match-rate prediction | Retrieval + PF vs. DSM PnP + ESKF + conditional merge |
| Yin et al. [11] | arXiv 2026 | DSM observation quality calibration | Orthophoto + DSM | Not tested (single-frame) | 13 cov. models (NLL/risk) | Explicitly leaves navigation-level gains untested |
| He & Wang (P-SRM) [12] | arXiv 2026 | Selective recovery of rejected preds | N/A (tracking) | Track history | Spatial margin re-scoring | Tracking bbox vs. geometric 6-DoF PnP + IMU |
| **Ours (Stage 13.3)** | **Draft** | **Conditional merge + info-ESKF** | **Orthophoto + DSM (fixed region)** | **Delayed-state ESKF + on-demand MH** | **Schur + DSM $\sigma_z$ + causal/consensus gate** | **Unifies recall recovery, anisotropy, and honest LTC failure analysis** |

---

## 3. Materials and Methods

### 3.1. System Overview

Figure 1 illustrates the two-stage asynchronous architecture: a *visual front-end* that produces 6-DoF camera pose candidates with per-pose geometry diagnostics and $6\times6$ Fisher information matrices, and an *inertial back-end* (`VelocityRefitOnlineLocalizer` coupled with an on-demand `MultiHypothesisESKF`) that propagates 200 Hz IMU readings (plus DSM-aided visual odometry during visual dropouts) and performs delayed-state updates at historical query timestamps.

> **[Figure 1 Placeholder]** *System architecture diagram showing: (a) archival orthophoto/DSM tiled at 550 m (stride 275 m), (b) causal prior-local vs. global fallback search with frozen RaCo-ALIKED + LightGlue, (c) conditional cross-tile correspondence pooling triggered when no strict single-tile pose has $\ge 3\times\text{MIN\_INLIERS}$ (60) inliers, (d) Schur-complement observability + DSM $\sigma_z$ propagation to $\mathbf{I}_{6\times6}$, and (e) asynchronous delayed-state ESKF with velocity refit (70 m/s ceiling) and on-demand MH branching.*

### 3.2. Causal Prior-Local Search and Adaptive Near-Miss Recovery

Each fixed search region is partitioned into $550\text{ m} \times 550\text{ m}$ tiles with a maximum stride of 275 m (50% overlap). All four orthogonal orientations ($\{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$) are queried without reading heading labels. When a causal prior estimate $(\hat{\mathbf{p}}, \hat{\mathbf{R}}, \hat{\boldsymbol{\Sigma}})$ from the preceding timestamp is available, search first restricts to at most 4 tiles inside the $3\sigma$ prior footprint (`prior_local`); if no qualifying pose is found (or if a prior-only soft pose has insufficient convex-hull coverage $<0.30$), search falls back to all tiles (`fallback_global`).

Strict poses must satisfy `inliers >= 20` (`MIN_INLIERS = 20`), strict inlier ratio, reprojection error, and spatial coverage checks, and are left bit-exact untouched. When no strict pose is present, near-miss relaxed PnP poses are categorized into three acceptance modes: `relaxed_prior` (consistent with the causal prior within $\min(100, \max(50, 3\sigma))\text{ m}$ and heading gate), `relaxed_consensus` ($\ge 2$ distinct tiles agreeing within 20 m), or `relaxed_prior_consensus` (both). Each accepted relaxed pose receives an inflated measurement variance scale reflecting its weaker provenance.

### 3.3. Conditional Cross-Tile Joint PnP

Let $\mathcal{P}_r = \{(\mathbf{u}_{i,k}, \mathbf{X}_{i,k})\}$ denote the matched 2D image pixels and DSM-back-projected 3D world points across all evaluated tiles $i$ for rotation $r$. Duplicate correspondences across overlapping tiles (same quantized query pixel) are deduplicated while rejecting conflicting world projections (`merge_correspondences`).

Early ablations revealed a sharp regime split: unconditional joint PnP dramatically improves low-overlap shoreline/forest scenes, yet degrades well-textured winter suburban frames when noisy boundary tiles outweigh a clean single-tile solution. We therefore trigger joint PnP **conditionally** (`merge_only_on_weak=True`). Specifically, after evaluating all pending single tiles at rotation $r$, joint PnP is skipped if at least one single-tile strict pose exists satisfying:

$$\text{mode}(p) = \text{strict} \quad \land \quad N_{\text{inliers}}(p) \ge \tau_{\text{skip}}, \qquad \tau_{\text{skip}} = 3 \cdot N_{\min} = 60, \tag{1}$$

where $N_{\min} = \text{MIN\_INLIERS} = 20$. Tying $\tau_{\text{skip}}$ directly to $3 N_{\min}$ avoids scene-specific tuning while separating sparse/marginal shoreline frames from high-texture urban/suburban frames.

### 3.4. Schur-Complement Observability and First-Order DSM Uncertainty

Hard image-center coverage gates (`centre_in`) systematically reject valid shoreline poses where all landmarks lie on one side of the nadir point. We replace `centre_in` in adaptive mode with a Schur-complement observability check on the $6\times6$ PnP Gauss–Newton Fisher information matrix $\mathbf{F} = \mathbf{J}^\top \mathbf{W} \mathbf{J} \in \mathbb{R}^{6\times6}$, verifying positive definiteness and minimum positional observability rank $\ge 2$.

To prevent overconfident fusion over noisy canopy/terrain elevation models, we propagate first-order vertical DSM uncertainty $\sigma_z$ (m) for each inlier correspondence via its vertical Jacobian $\mathbf{j}_{z,k}$ using a rank-1 covariance correction (Sherman–Morrison update) to the pixel variance:

$$\sigma_{\text{eff},k}^2 = \sigma_{\text{px}}^2 + \|\mathbf{j}_{z,k}\|_2^2 \sigma_z^2, \qquad \mathbf{F}_{\text{DSM}} = \sum_{k \in \mathcal{I}} \frac{1}{\sigma_{\text{eff},k}^2} \mathbf{J}_k^\top \mathbf{J}_k. \tag{2}$$

Increasing $\sigma_z$ monotonically lowers the Fisher information along axes sensitive to elevation errors (we evaluate $\sigma_z = 0.0\text{ m}$ vs. $1.5\text{ m}$).

### 3.5. Anisotropic $6\times6$ Information Fusion and On-Demand Multi-Hypothesis ESKF

The camera-frame information matrix $\mathbf{F}_{\text{DSM}}$ is transformed to the body frame using the calibrated camera-to-body extrinsic matrix $\mathbf{T}_{bc}$, scaled by the pose's acceptance-mode confidence factor, and fused directly via the information-form ESKF update (`correct_information`). When multiple deduplicated position candidates ($\ge 5\text{ m}$ separation, up to 4 per frame) exist, we fuse them with weighted information averaging; if velocity refit has completed (`refit_count >= 2`) and at least two geometrically distinct modes survive (`count_modes >= 2`), execution temporarily switches to `MultiHypothesisESKF`.

Each hypothesis propagates independently with IMU and optional DSM-VO velocity updates, scores candidate observations using the exact regularized marginal log-likelihood:

$$\ell = -\frac{1}{2}\left[\mathbf{r}^\top \mathbf{S}^{-1} \mathbf{r} + \log|\boldsymbol{\Lambda} + \mathbf{F}| - \log|\boldsymbol{\Lambda}|\right], \tag{3}$$

with floor $\boldsymbol{\Lambda}_{\text{floor}} = \operatorname{diag}(100^{-2}\mathbf{I}_3, (30^\circ)^{-2}\mathbf{I}_3)$, and retains newly split branches for one observation step before pruning/collapsing so transient ambiguities can resolve cleanly without bypassing the velocity-refit localizer on unimodal frames.

### 3.6. Startup Velocity-Refit Gating and Implementation Details

Within the initial 4.0 s window (`init_window_s = 4.0`), `VelocityRefitOnlineLocalizer` estimates initial velocity from the first 2–4 fixes and replays them with velocity-variance deduplication. To prevent single-frame gross outliers from poisoning startup, the refit velocity is gated against `max_refit_speed_mps`. Previously hardcoded to 60.0 m/s (35.0 m/s tighter than the main joint fix gate `fix_gate_max_speed_mps = 95.0`), it inadvertently clipped borderline airborne cruise plus small initial-fix error (`60.58 m/s` on `suburb_summer_11s`). Following a 24-run regression sweep (Section 5.3), we set `max_refit_speed_mps = 70.0 m/s` and also retain a pending-seed corroboration mechanism for truly poisoned frame-0 initializations.

**Software and Model Reproducibility.** All experiments run on CPU (4 threads, OpenCV single-threaded) using frozen Kornia pretrained ONNX models via ONNX Runtime—no weights were trained or fine-tuned on LTC:
- `raco_aliked_extractor_k512.onnx` (`kornia/raco-aliked`, commit `8f251612206a539335b62671c970bd80911495e3`, SHA-256 `83209276023a54ff4e820cb69900aed4ecc3cc39b072411ff20fe0062e4c2026`);
- `lightglue_matcher_k512.onnx` (`kornia/lightglue`, commit `68c04837a6fe52a082beb1fecded7438a99c8496`, SHA-256 `4e5348ecffd09e428ae3368a44e5b6c8800a45ae2d2b3a72691a6504dc2138fe`).

An optional SE2-LoFTR dense cascade hook is implemented in the codebase, but `se2_loftr.onnx` was unavailable locally and was skipped across all reported runs. All Stage 13.3 upgrades and the `max_refit_speed_mps = 70.0` default are verified by 133 passing unit tests (`unittest discover`).

---

## 4. Experimental Setup and Evaluation Protocol

### 4.1. Dataset, Sensors, and Evaluated Scenarios

Experiments use public flights from LTC [3] equipped with a global-shutter camera (50 Hz), an SBG Systems Ellipse2-D IMU (200 Hz; accelerometer noise density $\approx 6.44 \times 10^{-4}\text{ m/s}^2/\sqrt{\text{Hz}}$, gyroscope $\approx 8.34 \times 10^{-5}\text{ rad/s}/\sqrt{\text{Hz}}$), and dual-antenna RTK-GNSS/EKF reference output (200 Hz, ETRS89 `EPSG:4258`, projected to UTM `EPSG:25832`). Reference INS coordinates are used **exclusively for scoring** after outputs are frozen.

We evaluate three scenario tiers covering diverse terrains and seasons over archival 2023 orthophoto/DSM tiles:
- **Long clips (32 frames / 31 s at 1 Hz):** `forest_long_31s` (winter forest), `water_long_31s` (shoreline water), and `suburb_long_31s` (autumn suburbs).
- **Same-map cross-season clips (12 frames / 11 s at 1 Hz):** Three revisits over the *identical* cached suburban map tiles—`suburb_summer_11s` (2022-06-14), `suburb_autumn_11s` (first 12 frames of `suburb_long_31s`, 2022-10-19), and `suburb_winter_11s` (2024-01-29)—plus two forest seasons (`forest_winter_11s`, first 12 frames of `forest_long_31s`, 2022-02-23; and `forest_summer_11s`, 2022-06-10).
- **Short diagnostic clips (14 frames):** `forest02` (summer, 2022-06-14; used to validate the Stage 13.1 MH bug fix) and 6 Stage 11 short sequences used in the `60 vs. 70 m/s` regression sweep.

### 4.2. Metrics and Asynchronous 1 Hz Protocol

Consistent with the repository's `parse_reference` + `body_fix` convention, we report horizontal body-frame error against interpolated RTK-INS ground truth using RMSE, median, P95, maximum error, and inlier counts within $\le 5\text{ m}$, $\le 10\text{ m}$, and $\le 25\text{ m}$. For **intermediate pure-visual audits** (before ESKF smoothing), we additionally report accepted frame count, per-`acceptance_mode` error breakdown, newly recovered frames relative to baseline, and $>25\text{ m}$ false accepts.

Note that **1 Hz denotes the trajectory query sampling rate** (every 50th camera frame), *not* real-time 1 Hz CPU execution. Visual matching is evaluated offline and fed into the ESKF via `DelayedStateBuffer` (`max_horizon_s = 40 s`); we therefore characterize the protocol as **1 Hz trajectory-rate, asynchronous delayed-fusion evaluation**. Water evaluations explicitly set `landmark_visual = None` so auto-routing never masks the tested visual pipeline.

![Figure 2. Real-world LTC scene montage](fig2_real_scenes.png)

**Figure 2.** *Real-world LTC scene montage comparing query images projected north-up using RTK-INS attitude (top) and archival 2023 orthophoto patches covering the identical ground footprint and scale (bottom), with RANSAC-filtered RaCo-ALIKED+LightGlue correspondence lines and red `+` marking the RTK-INS ground-truth crop center: (a) winter forest `forest_long_31s` (`frame 110300`, $273\times154\text{ m}$), (b) shoreline water `water_long_31s` (`frame 75900`, $358\times201\text{ m}$, showing asymmetric shoreline-only matches), (c) summer suburb `suburb_summer_11s` (`frame 216000`, $354\times199\text{ m}$), (d) winter suburb `suburb_winter_11s` (`frame 164200`, $278\times157\text{ m}$), and (e) dense summer forest `forest_summer_11s` (`frame 167700`, $289\times163\text{ m}$, no reliable feature matches). Residual panel shifts reflect projection/georeferencing error.*

### 4.3. Parameter Selection, Development–Evaluation Overlap, and Held-Out Protocol

To make the default configuration auditable, Section 5.8 (Table 9) lists each threshold, its selection provenance, and the sensitivity evidence available from the reproducible audit script `run_stage13_parameter_audit.py` (artifacts: `replay_gate_sweep.csv`, `accepted_candidate_retention.csv`, `speed_gate_sweep.csv`, `covariance_scale_sweep.csv`, and `calibration_comparison.csv`). Where a continuous end-to-end sweep would require re-running ONNX matching, we report only the cached endpoint evidence and label it as such rather than implying an exhaustive sweep.

**Development–evaluation overlap disclosure.** The Phase-4 acceptance gates were hand-tuned on the `forest_long_31s` replay, while `water_long_31s` and `suburb_long_31s` were frozen as cross-terrain evaluation for those gates. The Stage 13.3 conditional-merge setting was tuned on `suburb_winter_11s`, and the 60→70 m/s startup speed gate was motivated by `suburb_summer_11s`; `forest_winter_11s` is the first 12 frames of `forest_long_31s`. Consequently, the long clips and the cross-season clips are not a fully untouched holdout. To reduce optimism we additionally evaluate spatially held-out clips from the same LTC archive: `forest02` (summer forest, 2022-06-14), `suburb01` (suburb, 2024-01-29), `urban01` (urban, 2024-01-29), and `forest_summer_11s` (negative control, 2022-06-10). `suburb01` lies ~10.6 km east-northeast of the `suburb_long/winter/summer` map bounds, and `urban01` is adjacent but non-overlapping (350 m easting gap); neither was used for threshold selection. However, `suburb01` and `urban01` share the same flight campaign/date (2024-01-29) as `suburb_winter_11s` and share frame-ID/INS timestamp metadata with other clips, and `forest02` shares the 2022-06-14 date with `suburb_summer_11s`. No truly independent external region/platform dataset is available in this environment; the held-out results in §5.8 must be read with these campaign/date caveats.

---

## 5. Results and Analysis

### 5.1. Long-Sequence Navigation Performance (31 s / 32 Frames)

Table 2 compares the Stage 11 baseline (`strict-only`, scalar covariance ESKF) against the upgraded visual front-end fused with scalar ESKF (`base`), $6\times6$ Fisher information ESKF (`+info`), and on-demand multi-hypothesis (`+info+MH`).

**Table 2.** Navigation-level performance on 31 s long clips (32 frames at 1 Hz; `water_long_31s` reported with final Stage 13.3 conditional merge `skip=60`; `forest_long_31s` and `suburb_long_31s` from Stage 13.1 full).

| Scenario | Visual Frontend | Fusion | Fix / Amb / No-Match | RMSE (m) | Median (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ |
|---|---|---|---:|---:|---:|---:|---:|---|
| `forest_long_31s` | Baseline | base | 11 / 0 / 21 | 21.59 | 12.83 | 34.20 | 80.90 | 1 / 12 / 29 |
| `forest_long_31s` | Stage 13 | base | 28 / 1 / 3 | 7.60 | 4.46 | 15.95 | 18.83 | 18 / 27 / 32 |
| `forest_long_31s` | Stage 13 | **+info** | 28 / 1 / 3 | **6.18** | **2.29** | **11.51** | **18.53** | **20 / 30 / 32** |
| `forest_long_31s` | Stage 13 | +info+MH | 28 / 1 / 3 | 6.18 | 2.29 | 11.51 | 18.53 | 20 / 30 / 32 |
| `water_long_31s` | Baseline | base | 4 / 0 / 28 | 31.86 | 20.83 | 59.42 | 71.73 | 6 / 9 / 18 |
| `water_long_31s` | Stage 13.3 | base | 21 / 0 / 11 | 7.87 | 7.19 | 12.58 | 15.31 | 11 / 25 / 32 |
| `water_long_31s` | Stage 13.3 | **+info** | 21 / 0 / 11 | **5.46** | **4.19** | **9.11** | **14.77** | **21 / 30 / 32** |
| `water_long_31s` | Stage 13.3 | +info+MH | 21 / 0 / 11 | 5.46 | 4.19 | 9.11 | 14.77 | 21 / 30 / 32 |
| `suburb_long_31s` | Baseline | base | 28 / 3 / 1 | 7.62 | 4.13 | 17.39 | 22.88 | 18 / 29 / 32 |
| `suburb_long_31s` | Stage 13 | base | 29 / 2 / 1 | 5.51 | 4.56 | 9.63 | 10.02 | 18 / 31 / 32 |
| `suburb_long_31s` | Stage 13 | **+info** | 29 / 2 / 1 | **3.67** | **3.18** | **5.85** | **7.40** | **28 / 32 / 32** |
| `suburb_long_31s` | Stage 13 | +info+MH | 29 / 2 / 1 | 3.67 | 3.18 | 5.85 | 7.40 | 28 / 32 / 32 |

Across all three long sequences, visual recovery plus anisotropic $6\times6$ information fusion yields substantial, consistent gains: **−71.4% RMSE** on `forest_long_31s`, **−82.9% RMSE** on `water_long_31s`, and **−51.8% RMSE** on `suburb_long_31s`, with **32/32 (100%)** frames localized within 25 m and maximum errors reduced from 22.88–80.90 m to **7.40–18.53 m**. Notice that switching from scalar covariance (`base`) to the $6\times6$ Fisher information matrix (`+info`) contributes an additional **−18.7% to −33.4%** RMSE reduction on identical visual JSONs (forest: 7.60 $\to$ 6.18 m; water: 7.87 $\to$ 5.46 m; suburb: 5.51 $\to$ 3.67 m). On these three long clips, Stage 13 visual outputs triggered zero MH splits (`splits = 0`, `max_active = 1`), making `+info+MH` identical to `+info`.

![Figure 3. Long-sequence trajectories and horizontal error curves](fig3_long_trajectories_errors.png)

**Figure 3.** *Horizontal trajectory overlays (left) and per-frame error curves (right) for `forest_long_31s`, `water_long_31s`, and `suburb_long_31s` comparing RTK-INS ground truth, baseline ESKF, Stage 13.3 `base`, and Stage 13.3 `+info`, with 5/10/25 m reference thresholds highlighting visual outage intervals and newly recovered shoreline fixes.*

### 5.2. Intermediate Results: Raw Visual Pose Audit (Before ESKF Smoothing)

To verify that accuracy gains originate from genuine geometric matches rather than prior pull or smoother interpolation, we audited raw camera-to-body pose errors prior to ESKF filtering.

**`water_long_31s` shoreline recovery audit.** Stage 13 expands raw visual outputs from 4/32 (`baseline`, RMSE 5.32 m, median 4.68 m, max 7.28 m) to **21/32** (overall RMSE 8.33 m, median 6.79 m, max 18.00 m, **zero $>25\text{ m}$ false accepts**). Table 3 isolates the **17 newly recovered frames** that baseline had rejected as `no_match`.

**Table 3.** Pre-ESKF raw visual error breakdown of the 17 newly recovered frames on `water_long_31s`.

| Subset | Frames | Median (m) | RMSE (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ | $>25\text{ m}$ FA |
|---|---:|---:|---:|---:|---:|---|---:|
| `strict` | 2 | — | 5.36 | — | — | — | 0 |
| `relaxed_prior` | 13 | — | 8.31 | — | — | — | 0 |
| `relaxed_prior_consensus` | 2 | — | 9.69 | — | — | — | 0 |
| **All newly recovered** | **17** | **6.85** | **8.20** | **13.23** | **18.00** | **5 / 13 / 17** | **0** |

Every newly recovered shoreline frame falls within 18.00 m (13/17 within 10 m, zero false accepts $>25\text{ m}$), proving that cross-tile correspondence pooling produces genuine geometric constraints which the `+info` ESKF then fuses down from 8.33 m raw RMSE to 5.46 m trajectory RMSE.

**`suburb_summer_11s` raw audit vs. back-end lock-out.** Before ESKF filtering, Stage 13 outputs 12/12 poses with raw RMSE **14.73 m** (vs. baseline 9/12, RMSE 19.29 m) and only **one** $>25\text{ m}$ frame (`216250`, strict, 35 inliers, 34.18 m—also present in baseline, which had two $>25\text{ m}$ frames). Crucially, frame **`215750`**, which caused the ESKF peak error of **56.66 m**, actually achieved a **4.09 m raw visual error** (`strict`, 22 inliers, `hull = 0.1675`, `median_px = 2.67`, `observability_rank = 3`, `pos_sigma_range = 1.73–16.42 m`). Because frame 0 had a 12.63 m initial offset combined with fast cruise, the frame $0 \to 1$ body displacement reached **60.58 m / 0.999988 s = 60.58 m/s**, tripping the legacy `max_refit_speed_mps = 60.0` gate and discarding the valid strict fix.

### 5.3. Isolated Component Ablations and Bug-Fix Verification

**1) Disentangling `merge`, `no_centre_in`, `dsm_sigma_m`, and `merge_skip_min_inliers`.** Table 4 isolates each front-end component on `water_long_31s` and `suburb_winter_11s`.

**Table 4.** Isolated front-end component ablation on `water_long_31s` (32 frames) and `suburb_winter_11s` (12 frames).

| Case | Variant | Time (s) | Raw Out | Cands | Raw Med / RMSE / Max (m) | $>25\text{ m}$ | base RMSE/Med | +info RMSE/Med | +info+MH (splits) |
|---|---|---:|---:|---:|---|---:|---|---|---|
| `water_long_31s` | Baseline (`global`) | 2858.3 | 4/32 | 0 | 4.68 / 5.32 / 7.28 | 0 | 31.86 / 20.83 | 31.86 / 20.83 | 31.86 / 20.83 (0) |
| `water_long_31s` | `no_centre_only` (merge=0, $\sigma_z=0$) | 2782.1 | 5/32 | — | 7.28 / 7.44 / 9.98 | 0 | 15.76 / 10.86 | 10.04 / 6.29 | 10.04 / 6.29 (0) |
| `water_long_31s` | Stage 13.1 (`always merge`, $\sigma_z=1.5$) | 1401.6 | 21/32 | 23 | 6.79 / 8.33 / 18.00 | 0 | 7.87 / 7.19 | **5.46 / 4.19** | **5.46 / 4.19 (0)** |
| `water_long_31s` | Stage 13.2 (`cond any strict`, $\sigma_z=1.5$) | 1322.0 | 21/32 | 22 | 6.85 / 8.35 / 18.00 | 0 | 7.99 / 6.89 | 6.13 / 4.38 | 6.13 / 4.38 (0) |
| `water_long_31s` | Stage 13.2 (`cond any strict`, $\sigma_z=0.0$) | 1266.1 | 21/32 | 22 | 6.85 / 8.35 / 18.00 | 0 | 7.99 / 6.89 | 6.11 / 4.14 | 6.11 / 4.14 (0) |
| `water_long_31s` | **Stage 13.3 (`skip=60`, $\sigma_z=1.5$)** | **1604.2** | **21/32** | **23** | **6.79 / 8.33 / 18.00** | **0** | **7.87 / 7.19** | **5.46 / 4.19** | **5.46 / 4.19 (0)** |
| `suburb_winter_11s` | Baseline (`global`) | 1119.1 | 12/12 | 43 | 2.24 / 4.91 / 9.79 | 0 | 3.31 / 2.55 | 3.31 / 2.55 | **2.47 / 1.98 (3)** |
| `suburb_winter_11s` | `no_centre_only` (merge=0, $\sigma_z=0$) | — | 12/12 | 27 | 1.74 / 4.87 / — | 0 | 3.42 / 1.94 | 3.27 / 2.34 | 3.29 / 2.56 (1) |
| `suburb_winter_11s` | Stage 13.1 (`always merge`, $\sigma_z=1.5$) | 131.9 | 12/12 | 28 | 4.21 / 5.71 / 9.79 | 0 | 3.67 / 2.55 | 3.63 / 2.79 | 3.63 / 2.79 (0) |
| `suburb_winter_11s` | Stage 13.2 (`cond any strict`, $\sigma_z=1.5$) | 139.8 | 12/12 | 27 | 1.74 / 4.87 / 9.79 | 0 | 3.42 / 1.94 | 3.30 / 2.38 | 3.29 / 2.62 (1) |
| `suburb_winter_11s` | **Stage 13.3 (`skip=60`, $\sigma_z=1.5$)** | **145.2** | **12/12** | **27** | **1.74 / 4.87 / 9.79** | **0** | **3.42 / 1.94** | **3.30 / 2.38** | **3.29 / 2.62 (1)** |

Four causal findings emerge directly from Table 4:
- **Pooling (`merge`), not `no_centre_in`, drives shoreline recovery and efficiency:** Disabling `merge` collapses `water_long_31s` output from 21/32 to 5/32 (+1 frame), pushes 27 frames into global fallback (2782.1 s vs. 1401.6 s), and degrades `+info` RMSE from 5.46 m to 10.04 m.
- **DSM uncertainty ($\sigma_z$) is a calibration knob, not a recall driver:** Comparing Stage 13.2 with $\sigma_z=1.5\text{ m}$ vs. $0.0\text{ m}$ yields identical 21/32 outputs and nearly identical `+info` RMSE (6.13 m vs. 6.11 m).
- **Unconditional `merge` harms clean winter suburban frames:** On `suburb_winter_11s`, `always merge` raises raw median error from 1.74 m to 4.21 m, whereas skipping merge for strong single-tile strict poses recovers **1.74 m** (better than baseline global's 2.24 m) at **$7.7\times$ lower runtime** (145.2 s vs. 1119.1 s).
- **The principled $3\times\text{MIN\_INLIERS}$ (60) gate achieves both optima simultaneously:** Skipping merge for *any* strict pose (Stage 13.2) skipped three weak strict shoreline frames (`75100`: 54$\to$41 inliers, `75200`: 50$\to$29, `75900`: 88$\to$59), nudging water RMSE from 5.46 m to 6.13 m. Tightening the skip threshold to 60 inliers preserves winter suburban frames (all $\ge 71$ inliers, 1.74 m median) while re-enabling pooling on the weak shoreline frames—reproducing Stage 13.1 full identically on all 32 water frames (**5.46 m**).

*(Note: The `43 → 27/28` candidate drop on `suburb_winter_11s` stems from `prior_local` search replacing 12-frame global search—not from `merge`, as `no_centre_only` yields 27 vs. 28—explaining why global baseline MH with 3 splits still sets the lower-latency-free accuracy ceiling at 2.47 m.)*

**2) Multi-hypothesis gating fix (summer `forest02`, 2022-06-14, 14 frames).** Before gating MH behind `refit_count >= 2` and multimodal mode detection and fixing the marginal log-likelihood determinant term (Stage 13.1), `+info+MH` degraded summer `forest02` from 4.63 m (`base`) / 4.49 m (`+info`, median 2.56 m) to 6.35 m (median 5.62 m). After the fix, `+info+MH` reaches **4.59 m** (median **2.87 m**, 12/13/14 within 5/10/25 m, 13 total info updates: 9 ESKF / 4 MH, 2 splits, 4 prunes, 2 collapses), eliminating the regression while preserving multimodal capability.

**3) Startup speed-gate ablation (`60 vs. 70 m/s`, 24 clip-configuration runs).** On `suburb_summer_11s`, pending-seed corroboration (`s13_2_corroborated`, 60.0 m/s) alone did *not* alter frame 1 (`215750`), because causal 1 Hz output emits at $t=1.0\text{ s}$ before $t=2.0\text{ s}$ arrives and frame $0 \to 2$ subsequently passed normal refit (`NIS = 0.66`). Raising `max_refit_speed_mps` to **70.0 m/s** accepted `215750` immediately (Table 5). Sweeping `60 vs. 70 m/s` across **all 24 prepared base/`+info` runs** (short Stage 11 clips, long clips, and cross-season clips) produced **0 regressions** ($\Delta = 0.00\text{ m}$ on every sequence except `suburb_summer_11s`).

**Table 5.** Startup speed-gate ablation on `suburb_summer_11s` (12 frames; frames 0–3 per-frame error shown).

| Config | Fusion | RMSE (m) | Median (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ | Speed Rej. | Refits | Frames 0 / 1 / 2 / 3 (m) |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| 60 m/s (no rec. / corr.) | base | 20.16 | 10.21 | 38.34 | 56.66 | 1 / 5 / 11 | 1 | 2 | 12.63 / 56.66 / 10.32 / 1.75 |
| **70 m/s** | base | **10.87** | **9.41** | **16.28** | **19.67** | **2 / 8 / 12** | **0** | 2 | 12.63 / **4.20** / 9.46 / 2.20 |
| 60 m/s (no rec. / corr.) | +info | 19.68 | 10.97 | 35.58 | 56.66 | 1 / 6 / 11 | 1 | 1 | 12.63 / 56.66 / 9.12 / 1.33 |
| **70 m/s** | +info | **10.26** | 9.82 | **15.03** | **16.14** | **3 / 7 / 12** | **0** | 2 | 12.63 / **3.37** / **4.58** / 1.73 |

![Figure 4. Water audit, isolated ablation, and summer-suburb startup gate](fig5_ablation_and_audit.png)

**Figure 4.** *Three-panel quantitative audit and ablation (`fig5_ablation_and_audit.{png,pdf}`): (a) raw pre-ESKF horizontal error of the 17 newly recovered `water_long_31s` shoreline frames colored by `acceptance_mode` (0 false accepts $>25\text{ m}$), (b) isolated `water_long_31s` ablation plotting ESKF `+info` RMSE against wall-clock matching runtime, and (c) first 6 frames of `suburb_summer_11s` contrasting the 60 vs. 70 m/s startup velocity-refit gate on frame `215750` (56.66 $\to$ 3.37 m).*

### 5.4. Cross-Season and Cross-Terrain Evaluation (11 s / 12 Frames)

Table 6 summarizes all five cross-season 12-frame slices across identical cached 2023 orthophoto/DSM tiles for suburbs (summer/autumn/winter) and forest (winter/summer).

**Table 6.** Cross-season performance across 12-frame (11 s) clips (`suburb_summer_11s` shown at both 60 m/s and validated 70 m/s; `suburb_winter_11s` shows Stage 13.3).

| Season / Terrain | Pipeline / Config | Visual Fix | RMSE (m) | Median (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ |
|---|---|---:|---:|---:|---:|---:|---|
| Winter forest (`forest_winter_11s`) | Baseline | 2/12 | 29.20 | 9.93 | 63.04 | 80.90 | 0 / 6 / 9 |
| Winter forest (`forest_winter_11s`) | Stage 13 base | — | **9.23** | **7.13** | **15.95** | **18.53** | 3 / 9 / 12 |
| Winter forest (`forest_winter_11s`) | Stage 13 +info | — | 9.31 | 7.41 | 16.02 | 18.53 | 2 / 10 / 12 |
| Summer forest (`forest_summer_11s`) | Baseline / Stage 13 | **0/12** | — | — | — | — | 0 / 0 / 0 (no init) |
| Autumn suburb (`suburb_autumn_11s`) | Baseline | 12/12 | **3.62** | **3.13** | **5.78** | **6.14** | 9 / 12 / 12 |
| Autumn suburb (`suburb_autumn_11s`) | Stage 13 base | — | 4.95 | 4.13 | 7.77 | 9.76 | 8 / 12 / 12 |
| Autumn suburb (`suburb_autumn_11s`) | Stage 13 +info | — | 4.20 | 3.17 | 6.71 | 7.40 | 8 / 12 / 12 |
| Summer suburb (`suburb_summer_11s`) | Baseline | 9/12 | 25.45 | 16.42 | 44.36 | 56.66 | 1 / 2 / 8 |
| Summer suburb (`suburb_summer_11s`) | Stage 13 +info (60 m/s) | 12/12 | 19.68 | 10.97 | 35.58 | 56.66 | 1 / 6 / 11 |
| Summer suburb (`suburb_summer_11s`) | **Stage 13 +info (70 m/s)** | **12/12** | **10.26** | **9.82** | **15.03** | **16.14** | **3 / 7 / 12** |
| Winter suburb (`suburb_winter_11s`) | Baseline (`global`, +info+MH) | 12/12 (43 cands) | **2.47** | **1.98** | — | — | 12 / 12 / 12 |
| Winter suburb (`suburb_winter_11s`) | Stage 13.3 (`skip=60`, +info+MH) | 12/12 (27 cands) | 3.29 | 2.62 | — | — | 10–12 / 12 / 12 |

*(Note: Fill exact autumn/winter P95/max and `≤5/≤10/≤25` counts for Stage 13.3 from `stage13_3_verify_summary.json` prior to submission. Note that `suburb_winter_11s` baseline `+info+MH` printed 2.46 m in the earlier cross-season runner and 2.47 m in Stage 13.3 verification due to floating-point rounding.)*

![Figure 5. Cross-season RMSE and empirical horizontal error CDF](fig4_cross_season_cdf.png)

**Figure 5.** *(a) Cross-season 11 s horizontal RMSE comparing `Baseline base (60 m/s)` against `Stage 13.3 +info (70 m/s)` across `forest_winter_11s`, `suburb_autumn_11s`, `suburb_summer_11s`, and `suburb_winter_11s` (with the winter-suburb global-vs-`prior_local` MH trade-off annotated as `2.46 vs. 3.29 m`, and `forest_summer_11s` noted as `0/12`), and (b) empirical horizontal error CDFs (0–75 m, showing full convergence to 1.00) across long clips and `suburb_summer_11s` at 60 vs. 70 m/s.*

### 5.5. Directional Comparison Against LTC Benchmarks and Summer-Forest Boundary

Because the original LTC paper [3] evaluates single-frame $R_{5/5}$ (3D translation $\le 5\text{ m}$ and rotation $\le 5^\circ$) under known camera-footprint crops across ~33,000 frames, direct numerical ranking against our fixed-region clips would be protocol-inconsistent. For directional context, pre-Stage-13 pure-visual $R_{5/5}$ recomputed on 56 short-clip frames matches the same order of magnitude as SE2-LoFTR (summer `forest02` [2022-06-14]: 35.7% vs. 33.3% forest/semi-natural; `suburb01`/`urban01`: 71.4% vs. 66.1%), while lagging over water without shoreline landmarks (0.0% $\to$ 14.3% vs. 20.0%).

Crucially, **`forest_summer_11s` defines an honest sparse-feature boundary:** all 12 query frames remain `no_match` (`max_pnp_inliers = [10, 9, 10, 12, 0, 5, 5, 5, 6, 6, 6, 6]`, all $< 20$), so relaxed acceptance receives zero soft candidates (`0 soft / 0 accepted`), the ESKF never initializes, and total matching time increases slightly from 1140.7 s to 1239.7 s (+8.7%). Note that this failure is driven by *query-to-map cross-season phenology mismatch* rather than the "summer forest" label alone: summer `forest02` (2022-06-14) is also labeled 100% forest yet achieves 4.59 m RMSE (`+info+MH`), because it lies in a separate region (~45–112 km away) with different imaging conditions and NRW orthophoto dates. To verify whether dense matching overcomes the `forest_summer_11s` canopy shift, an oracle feasibility diagnostic using Kornia `LoFTR` (ground-truth 550 m tile selection, four $90^\circ$ rotations, `conf >= 0.2`, ~52 s/frame CPU) on the first 4 frames raised candidate matches to 141–210, yet achieved an inlier ratio of only **0.13–0.16** (below both strict `0.30` and relaxed `0.20`). Relaxing the PnP ratio gate to `0.10` yielded only 2 accurate poses (5.48 m, 10.54 m), 1 insufficient-inlier frame (19 inliers), and **1 gross false lock (45.06 m)**. Thus, geometry- and fusion-level improvements recover marginal correspondences (water, winter forest, summer suburb) but cannot replace cross-season dense/foundation-model matchers—and even dense matchers require recalibrated acceptance gates and temporal disambiguation.

![Figure 6. Summer-forest cross-season failure diagnostic](fig6_summer_forest_diag.png)

**Figure 6.** *Summer-forest cross-season failure diagnostic (`fig6_summer_forest_diag.{png,pdf}`): (a–b) north-up INS-aligned `forest_summer_11s` frame `167700` (dense leaf-on canopy) vs. archival 2023 winter/early-spring orthophoto patch at RTK-INS ground truth, (c) per-frame sparse `max_pnp_inliers` across all 12 frames against the `MIN_INLIERS = 20` gate, and (d) first 4 frames comparing sparse RaCo-ALIKED+LG against the Kornia LoFTR oracle upper bound (annotated with pose errors and 0.13–0.16 inlier ratio).*

### 5.6. Opt-In Search Acceleration: Fast-Search and Global-Pair Pruning (Stage 13.4)

Because global and fallback searches dominate CPU wall time (4 rotations $\times$ 25–28 tiles = 100–112 LightGlue pairs, 60–96 s/frame), we evaluate two opt-in acceleration tiers on top of Stage 13.3 (`info+MH`, CPU 4 threads; defaults remain OFF for bit-exact frozen baselines):

- **`--fast-search`** combines confident strict early exit (`inliers >= 3 × MIN_INLIERS = 60`, preventing weak false locks such as the 28-inlier `suburb_summer_11s` frame `215700` that degraded RMSE from 10.26 m to 38.27 m) with prior-heading-only global fallback (retrying only the prior quarter-turn first, escalating to the remaining three quarter-turns if zero poses and zero soft records are returned).
- **`--fast-search --prune-global-pairs` (Stage 13.4, `fix2`)** reuses the already-extracted RaCo-ALIKED query descriptors and cached tile descriptors to rank full-tile global candidates via mutual nearest-neighbor matching (~0.4 s) and a Top-40 RANSAC homography check (~1.9 s), evaluating only the **Top-8** pairs with LightGlue+PnP. Two targeted fixes proved essential for recall: (1) falling back to the remaining pairs whenever `_accept_soft_records(...)` accepts **zero** soft candidates (not merely when `soft_records` is empty), and (2) accumulating `(src, dst)` correspondences across shortlist and fallback passes per rotation (`rot_pairs_by_turn`) so joint PnP always pools the complete tile set rather than splitting into isolated `top-8` and `remaining-20` chunks.

**Table 7.** Efficiency–accuracy Pareto ablation comparing frozen Stage 13.3 (`info+MH`, full) against `--fast-search` and Stage 13.4 (`--fast-search --prune-global-pairs`, `fix2`).

| Case | Outputs | Stage 13.3 Time / RMSE (m) | `--fast-search` Time (Speedup) / RMSE | Stage 13.4 `fix2` Time (Speedup) / RMSE / Max (m) | `fix2` Status Match |
|---|---:|---|---|---|---|
| `water_long_31s` | 32 | 1392.7 s / 5.46 | 530.6 s (2.63$\times$) / 5.46 | **477.5 s (2.92$\times$) / 5.46 / 14.77** | **32/32** (21/21 **0.0 m** diff) |
| `forest_long_31s` | 32 | 800.7 s / 6.18 | 759.3 s (1.05$\times$) / 6.18 | **652.0 s (1.23$\times$) / 3.53 / 8.25** | 31/32 (`109500` amb.$\to$fix) |
| `suburb_long_31s` | 32 | 539.8 s / 3.67 | 416.7 s (1.30$\times$) / **3.46** | 328.6 s (1.64$\times$) / 4.23 / 13.96 | **32/32** |
| `suburb_summer_11s`\* | 12 | 472.1 s / 10.68 | 212.4 s (2.22$\times$) / 9.73 | **135.6 s (3.48$\times$) / 6.55 / 10.36** | **12/12** |
| `suburb_winter_11s` | 12 | 126.1 s / 3.63 | 83.3 s (1.51$\times$) / 3.55 | **30.2 s (4.18$\times$) / 3.33 / 5.79** | **12/12** |
| `forest_winter_11s`† | 12 | — / 9.31 | — | — / **4.07 / 6.76** | 12/12 outputs |
| `suburb_autumn_11s`† | 12 | — / 4.20 | — | — / 5.43 / 13.96 | 12/12 outputs |
| `forest_summer_11s` | 0 | 1239.7 s / — | — | 1205.4 s (1.03$\times$) / — | 12/12 (`0/12` fix) |

*\* Note: In the `fast_search` evaluation harness, the frozen `suburb_summer_11s` baseline prints 10.68 m RMSE (vs. 10.26 m under the validated Stage 13.3 `max_refit_speed_mps=70.0` `+info` harness in Table 6). Re-align both columns to 70.0 m/s in camera-ready tables. † Derived from the first 12 frames of `forest_long_31s` / `suburb_long_31s`.*

On `water_long_31s`, Stage 13.4 `fix2` achieves exact bit-identical pose parity across all 21 matched frames (0.0 m difference, 32/32 status match, identical 5.46 / 4.19 / 9.11 / 14.77 m error quantiles) at **2.92$\times$** lower CPU time. Without pooled joint PnP, frame `75750` remained `no_match` (`5.91 m` RMSE). The sole remaining trade-offs are `+0.56 m` RMSE on `suburb_long_31s` (`max 7.40 → 13.96 m`) and a RANSAC call-order shift on `forest_long_31s` frame `109500` (`ambiguous → visual_fix`, lowering RMSE from 6.18 m to 3.53 m).

### 5.7. Same-Protocol External Matcher Comparison

To place our frozen front-end against alternatives without confounding it with our pipeline design, we swap **only the matcher backend** while holding the tiles (550 m, 275 m stride), DSM, PnP gates (`MIN_INLIERS = 20`), and asynchronous ESKF (`max_refit_speed_mps = 70.0`) fixed. We compare our frozen **RaCo-ALIKED+LightGlue** against OpenCV **SIFT**, **XFeat** (PyTorch), and Kornia **DISK+LightGlue**, plus a **RaCo-ALIKED+MNN** ablation that replaces LightGlue with vectorised mutual-NN cosine matching on the same descriptors. Each matcher runs under three protocols: `strict-global` (strict-only PnP, no priors — isolates raw matcher geometry), `stage13_3` (our relaxed pipeline acceptance, no priors), and `e2e` (the full pipeline: each matcher first runs a prior-free pass whose ESKF trajectory becomes **its own** causal prior for a second, prior-guided `prior_local` pass; there is no cross-matcher prior leakage).

**Table 8.** Same-protocol external-matcher comparison on `water_long_31s`, `suburb_winter_11s`, and `suburb_summer_11s`. Cells are ESKF `+info` horizontal RMSE (m) with the visual-fix count; `e2e` is the full pipeline with the matcher's own causal prior, `np` is pipeline acceptance without a prior (raw-matcher isolation). SIFT and RaCo-ALIKED+MNN are omitted because they yield **0 fixes in every scene and protocol** (see text).

| Case | Matcher | `e2e` RMSE (fix) | `np` (stage13_3) RMSE (fix) |
|---|---|---:|---:|
| `water_long_31s` | **RaCo-ALIKED+LG (ours)** | **4.18 (21/32)** | 29.75 (4/32) |
| | DISK+LightGlue | 70.50 (2/32) | 70.50 (2/32) |
| | XFeat | — (0/32) | — (0/32) |
| `suburb_winter_11s` | **RaCo-ALIKED+LG (ours)** | **2.90 (12/12)** | 3.33 (12/12) |
| | DISK+LightGlue | 5.81 (10/12) | 5.68 (11/12) |
| | XFeat | 9.60 (8/12) | 11.69 (6/12) |
| `suburb_summer_11s` | **RaCo-ALIKED+LG (ours)** | **10.19 (11/12)** | 13.55 (9/12) |
| | DISK+LightGlue | 109.84 (4/12) | 83.27 (2/12) |
| | XFeat | — (0/12) | — (0/12) |

Three findings emerge. **(1) The frozen learned matcher dominates.** RaCo-ALIKED+LightGlue is best or tied-best in every scene under both `e2e` and `np`; under the strictest `strict-global` protocol it is one of only two backends (with DISK+LightGlue) to produce any fix at all. **(2) Prior-guided search is the single largest gain.** Giving each matcher its own causal prior lifts our water RMSE from 29.75 m to 4.18 m (4 → 21 fixes) and summer from 13.55 m to 10.19 m, while cutting CPU time 2.4–5.7×; this is exactly the bootstrapping behaviour the deployed pipeline relies on. **(3) The alternatives fail outside their comfort zone.** SIFT recovers no pose anywhere (its hand-crafted descriptors yield only ~10–20 raw correspondences per tile, below the 20-inlier PnP gate even under relaxed acceptance); RaCo-ALIKED+MNN collapses because the RaCo-ALIKED descriptors are trained for LightGlue's attention matcher, not cosine geometry (true-match cosine peaks near 0.6, under the 0.80 mutual-NN threshold); XFeat is usable only on winter suburb (9.60 m) and fails on water and summer; DISK+LightGlue is competitive on winter (5.81 m) but degrades sharply on water and summer, where its prior provides no rescue. These results support the central claim that, for cross-season aerial geo-localisation against archival orthophotos, a frozen attention-based learned matcher coupled with prior-guided search is necessary; lightweight or hand-crafted alternatives are either ineffective or scene-limited.

### 5.8. Parameter Sensitivity, Spatially Held-Out Validation, and Covariance Calibration

**Continuous sensitivity and evidence tiers.** Figure 7 and Table 9 summarize the sensitivity evidence produced by `run_stage13_parameter_audit.py`; the exact CSVs are preserved with the evaluation artifacts. On the `forest_long_31s` raw replay (17 frames, 63 records, no re-matching; `require_centre_in=True` because replay records predate `info_6x6`), the default configuration recovers 12 soft frames (plus 5 strict frames) with 0 candidate-level $>25$ m errors (median 6.40 m, RMSE 9.61 m, P95 16.85 m, max 23.28 m). The heading gate is on a plateau for 4–10°; $\ge 12°$ adds one candidate with $>25$ m error while leaving chosen-frame counts unchanged. The prior-radius cap is flat over 70–120 m, whereas 60/50 m lose 1/2 recovered frames; `consensus_radius_m` is flat over 15–30 m, while 10 m yields 18 accepted candidates and 40 m lowers max error to 16.30 m. Soft ratio 0.15–0.25 and hull 0.04–0.10 are flat, whereas ratio 0.30 or median 5.0 px loses two frames. Disabling the prior cuts recovered frames from 12 to 6; disabling consensus cuts them to 11 and introduces one candidate-level $>25$ m error. `prior_k_sigma`, `prior_min_radius_m`, and `prior_min_sigma_m` are inert at defaults (the 100 m cap binds because $3\times\max(\sigma,40)\ge120$ m); the accepted-candidate retention curves (85 already-accepted Phase-4 candidates / 63 frames) are one-sided and therefore cannot discover candidates rejected by default gates. `merge_skip_min_inliers` and `dsm_sigma_m` have only cached endpoint ablations (Tables 4–5) and are explicitly not continuously swept offline. In the cached-visual ESKF speed sweep, all evaluated clips are flat over 55–80 m/s except `suburb_summer_11s`, which jumps from 19.68 m RMSE at 60 m/s (one speed rejection) to 10.26 m at 65 m/s (zero rejections) and remains flat through 80 m/s, placing the 70 m/s default inside a broad plateau. At speed 70 m/s, patching both `filter` and `online` covariance-scale bindings shows only modest sensitivity for the evaluated clips: with other mode scales at hand-set defaults, varying the `relaxed_prior` scale over 1.0–2.0 changes `forest_long_31s` RMSE within 6.18–6.28 m, `water_long_31s` within 5.20–6.12 m, and `suburb_summer_11s` within 9.31–11.10 m (hand-set 1.6: 6.18 / 5.46 / 10.26 m), while strict-only clips (`suburb_winter_11s`, `suburb01`, `urban01`) are unchanged; varying the `relaxed_prior_consensus` scale over 1.0–2.0 trades `forest_long_31s` 6.11 $\to$ 6.69 m against `water_long_31s` 5.65 $\to$ 5.20 m and `suburb_summer_11s` 10.37 $\to$ 10.15 m, and the `relaxed_consensus` scale has no effect on these clips. Setting all scales to 1.0 yields 6.14 / 5.27 / 9.41 m on forest/water/summer, slightly lower RMSE than the hand-set scales but with the raw-covariance overconfidence documented below; we therefore retain the hand-set conservative scales as defaults.

**Table 9.** Default parameters, selection basis, and sensitivity evidence. "Exact replay" denotes raw PnP replay on `forest_long_31s` without re-matching (17 frames, 63 records, `require_centre_in=True` because replay records lack `info_6x6`); "cached endpoints" denotes existing visual/ESKF ablations; "ESKF sweep" denotes cached-visual ESKF evaluation at explicit speed/scales (§5.8).

| Parameter | Default | Selection basis | Sensitivity and evidence tier |
|---|---:|---|---|
| `prior_min_heading_deg` | 10° | Hand-tuned on `forest_long_31s` Phase-4 replay | Exact replay: 4–10° plateau (12 recovered soft frames, 0 false accepts $>25$ m); $\ge 12°$ adds one candidate with $>25$ m error (candidate-level; chosen-frame count unchanged). |
| `prior_max_radius_m` | 100 m | Hand-tuned on `forest_long_31s` replay | Exact replay: 70–120 m identical (12 recovered, 0 FA); 60/50 m lose 1/2 frames. Effective radius is capped at 100 m at defaults. |
| `prior_k_sigma` | 3.0 | Hand-set conservative multiplier | Exact replay: $k=1$ recovers 10 frames; $k=2$ already saturates at 12 on this replay; at defaults the 100 m cap makes $k\ge 2.5$ inert when $\sigma\ge 40$ m. |
| `prior_min_radius_m` | 50 m | Hand-set floor | Exact replay: 0–75 m identical because the $\sigma$ floor and $k$ dominate; inert at defaults. |
| `prior_min_sigma_m` | 40 m | Conservative ESKF-sigma floor | Exact replay: 10–60 m identical on this replay; floor binds only when prior $\sigma<40$ m. |
| `consensus_radius_m` | 20 m | $4\times$ 5 m candidate-dedup spacing | Exact replay: 15–30 m identical (12 recovered, 0 FA); 10 m yields 18 accepted candidates, 40 m lowers max error 23.28→16.30 m. |
| `min_consensus_tiles` | 2 | Minimum independent-tile agreement | Exact replay: 3 changes the accepted set to 17 candidates and adds 1 candidate-level $>25$ m error. |
| Soft ratio / median / hull / cells | 0.20 / 7.0 px / 0.06 / 3 | Normalized to strict gates (2/3 ratio, 1.75× median, 0.6× hull, cells−1) | Exact replay: ratio 0.15–0.25 and hull 0.04–0.10 are flat; ratio 0.30 loses 2 frames; median 5.0 loses 2 frames. |
| `merge_skip_min_inliers` | 60 | $3\times\text{MIN\_INLIERS}$ (confident-strict rule) | Cached endpoint ablations only (skip=60 vs always merge, Tables 4–5); continuous sweep not available offline. |
| `dsm_sigma_m` | 1.5 m | Hand-set; endpoint check 0.0 vs 1.5 m | Cached endpoint ablations only (Tables 4–5); continuous sweep not available offline. |
| `max_refit_speed_mps` | 70 m/s | 60→70 m/s regression over 24 runs; motivated by `suburb_summer_11s` | ESKF sweep on cached visuals over 55–80 m/s (§5.8); 70 m/s leaves 25 m/s margin to the 95 m/s joint gate. |
| `fix_gate_max_speed_mps` | 95 m/s | Main joint fix gate | Not swept; exceeds observed platform cruise speeds; 70 m/s refit ceiling retains 25 m/s margin. |
| `ACCEPTANCE_COV_SCALES` | 1.0 / 1.2 / 1.4 / 1.6 | Hand-set per acceptance mode (`strict` / `prior_consensus` / `consensus` / `prior`) | ESKF sweep on cached visuals (§5.8) and offline residual-calibration diagnostic (§5.8); defaults unchanged. |

**Spatially held-out validation.** Table 10 evaluates four clips that were not used for threshold selection at explicit `max_refit_speed_mps = 70.0`, using causal priors generated from each clip's own trajectory. Because the baseline visual JSONs lack `info_6x6`, their `+info` results equal scalar `base`; adaptive visuals include `info_6x6` and perform 13 information updates per clip. On `forest02`, adaptive recovery raises raw visual outputs from 12/14 to 13/14 and improves `+info` ESKF RMSE from 6.56 m to 4.49 m (median 7.05 $\to$ 2.56 m; within 5/14/14 $\to$ 12/13/14). On `urban01`, adaptive `+info` improves ESKF RMSE from 2.30 m to 1.99 m (median 1.94 $\to$ 1.71 m). Conversely, on the already strong `suburb01` baseline, adaptive acceptance slightly degrades ESKF RMSE from 2.84 m to 3.88 m (raw audit remains 14/14; one relocalized strict frame, `177400`, has a 4.953 m pose shift). `forest_summer_11s` remains 0/12 `no_match` under both pipelines. These held-out results are therefore deliberately mixed: adaptive recovery helps weak-baseline forest and urban clips but does not improve every scene, and we do not claim universal improvement. As disclosed in Section 4.3, `suburb01`/`urban01` share the 2024-01-29 flight campaign/date with `suburb_winter_11s` and frame-ID/INS timestamp metadata with other clips, and `forest02` shares the 2022-06-14 date with `suburb_summer_11s`; no truly independent external region/platform dataset is available here.

**Residual-covariance calibration diagnostic.** To address the overconfidence of the raw PnP covariance without changing the operational model, Table 11 compares unscaled PnP, uniform/hand-set acceptance scales, and leave-one-clip-out residual-fitted covariance models over 276 accepted raw candidates with `info_6x6` from eight clips (228 strict, 26 `relaxed_prior`, 20 `relaxed_prior_consensus`, 2 `relaxed_consensus`). The raw PnP covariance is markedly overconfident: NLL 8.095 and 50/90/95% coverage of 22.1/47.5/54.0%. Hand-set mode scales improve this only modestly (NLL 7.884; coverage 24.6/50.0/57.3%), while uniform scaling by 1.6 reaches NLL 6.570 and coverage 40.2/79.3/85.1%. A leave-one-clip-out scalar multiplier on the raw covariance achieves the best NLL (6.489) with coverage 51.8/88.0/93.8%; isotropic, diagonal, and full $2\times2$ residual models reach good coverage (~70/90/91%) but worse NLL (7.236–7.263) because they discard the anisotropic PnP covariance shape. This diagnostic uses only already-accepted candidates, includes map/georeferencing error in the residuals, does not alter any default, and is not one of the 13 residual-fitted $2\times2$ models of Yin et al. [11].

**Table 10.** Spatially held-out validation at explicit `max_refit_speed_mps = 70.0`. "Raw audit" reports outputs/frames and median/RMSE/max raw visual error (m); ESKF columns report RMSE (m) with $\le 5 / \le 10 / \le 25$ m counts, and adaptive `+info` information-update counts. Baseline visuals lack `info_6x6`, so baseline `+info` equals `base`.

| Case | Front-end | Raw audit (out/frames; med/RMSE/max) | ESKF base | ESKF +info | ESKF +info+MH |
|---|---|---|---:|---:|---:|
| `forest02` | baseline | 12/14; 6.30 / 6.54 / 10.11 | 6.56 (5/14/14) | 6.56 (5/14/14; 0 upd) | 6.56 (5/14/14) |
| `forest02` | adaptive | 13/14; 5.45 / 7.07 / 13.85 | 4.63 (12/13/14) | **4.49** (12/13/14; 13 upd) | 4.59 (12/13/14) |
| `suburb01` | baseline | 14/14; 3.51 / 4.44 / 9.45 | **2.84** (14/14/14) | 2.84 (14/14/14; 0 upd) | 2.84 (14/14/14) |
| `suburb01` | adaptive | 14/14; 3.51 / 4.45 / 9.45 | 3.89 (11/14/14) | 3.88 (11/14/14; 13 upd) | 3.88 (11/14/14) |
| `urban01` | baseline | 14/14; 1.96 / 4.21 / 8.93 | 2.30 (14/14/14) | 2.30 (14/14/14; 0 upd) | 2.30 (14/14/14) |
| `urban01` | adaptive | 14/14; 2.49 / 4.97 / 11.32 | 2.39 (14/14/14) | **1.99** (14/14/14; 13 upd) | 2.14 (14/14/14) |
| `forest_summer_11s` | baseline | 0/12; — / — / — | — (0/0/0) | — (0/0/0; 0 upd) | — (0/0/0) |
| `forest_summer_11s` | adaptive | 0/12; — / — / — | — (0/0/0) | — (0/0/0; 0 upd) | — (0/0/0) |

**Table 11.** Offline residual-covariance calibration diagnostic on 276 accepted raw candidates with `info_6x6` (eight clips). Lower NLL is better; nominal Gaussian coverage is 50/90/95%. Fitted models are leave-one-clip-out (LOCO); no fitted model is adopted as a default.

| Method | Fit / evaluation | N | NLL | 50 / 90 / 95% coverage | Median Mahalanobis$^2$ |
|---|---|---:|---:|---|---:|
| Raw PnP (scale 1.0) | in-sample diagnostic | 276 | 8.095 | 0.221 / 0.475 / 0.540 | 5.33 |
| Uniform $\times 1.2$ | in-sample diagnostic | 276 | 7.224 | 0.254 / 0.562 / 0.659 | 3.70 |
| Uniform $\times 1.4$ | in-sample diagnostic | 276 | 6.787 | 0.323 / 0.670 / 0.790 | 2.72 |
| Uniform $\times 1.6$ | in-sample diagnostic | 276 | 6.570 | 0.402 / 0.793 / 0.851 | 2.08 |
| Hand mode scales (1.0/1.2/1.4/1.6) | operational default | 276 | 7.884 | 0.246 / 0.500 / 0.573 | 4.62 |
| LOCO scalar multiplier | leave-one-clip-out | 276 | **6.489** | 0.518 / 0.880 / 0.938 | 1.32 |
| LOCO isotropic residual | leave-one-clip-out | 276 | 7.236 | 0.714 / 0.902 / 0.917 | 0.62 |
| LOCO diagonal residual | leave-one-clip-out | 276 | 7.257 | 0.696 / 0.899 / 0.909 | 0.63 |
| LOCO full $2\times2$ residual | leave-one-clip-out | 276 | 7.263 | 0.696 / 0.899 / 0.913 | 0.62 |

![Figure 7. Parameter-selection sensitivity curves](fig7_parameter_sensitivity.png)

**Figure 7.** *Parameter-selection sensitivity curves from `run_stage13_parameter_audit.py`: (a) exact `forest_long_31s` replay recovered soft frames and candidate-level $>25$ m errors vs. `prior_min_heading_deg`; (b) replay recovered frames vs. `prior_max_radius_m` and `consensus_radius_m`; (c,d) one-sided retention of the 85 already-accepted Phase-4 candidates vs. prior distance/yaw thresholds (cannot recover candidates rejected by default gates); (e) cached-visual ESKF `+info` RMSE vs. `max_refit_speed_mps`; (f) cached-visual ESKF `+info` RMSE vs. the `relaxed_prior` covariance scale at speed 70 m/s (other mode scales at hand-set defaults; both `filter` and `online` bindings patched). Dotted vertical lines mark defaults. Full curves are in the four audit CSV files.*

---

## 6. Discussion

1. **Speed–diversity trade-off in `prior_local` search:** On `suburb_winter_11s`, `prior_local` search delivers a $7.7\times$ speedup (1119.1 s $\to$ 145.2 s) and Stage 13.3 restores raw median error to 1.74 m, yet restricts total deduplicated candidates from 43 to 27. Consequently, on-demand MH splits drop from 3 to 1 (3.29 m vs. 2.47 m global ceiling). Hybrid triggering—expanding to global candidate discovery only on ambiguous or low-confidence frames—is a promising follow-up to capture both speed and multi-modal accuracy.
2. **Protocol clarity (asynchronous 1 Hz vs. real-time):** CPU-only matching latency varies strongly with fallback frequency (median ~5 s/frame on `prior_local`, down to 2.0–2.4 s/frame with `--fast-search`, and up to ~85–96 s/frame on unpruned global fallback tails; Stage 13.4 `fix2` cuts total CPU time by 1.23–4.18$\times$ across trackable scenes). Our evaluation therefore represents **asynchronous delayed fusion at a 1 Hz trajectory rate**, not real-time 1 Hz embedded execution; GPU acceleration or lighter descriptors are required for onboard real-time deployment.
3. **External-matcher baseline — now provided, with scope limits:** Section 5.7 (Table 8) adds the previously-missing same-protocol comparison that swaps only the matcher backend (SIFT, XFeat, DISK+LightGlue, and a RaCo-ALIKED+MNN ablation against our frozen RaCo-ALIKED+LightGlue) on identical tiles, DSM, PnP gates, and ESKF. Three scope limits remain: (i) SuperPoint+LightGlue and SE2-LoFTR are not included because no verified SE2-LoFTR ONNX export is available in this environment; (ii) external backends use their default hyper-parameters (e.g., XFeat/DISK keypoint counts, SIFT ratio test) and were **not** tuned per scene, so the comparison is deliberately conservative toward the alternatives; (iii) it covers three representative scenes rather than the full terrain-stratified suite. A tuned, wider external-matcher sweep is left to future work.
4. **Generalization scope:** Evaluating the `3 × MIN_INLIERS` skip threshold and 70.0 m/s velocity-refit ceiling on longer multi-kilometer LTC flights—including agriculture, which scored only 5.3–9.4% $R_{5/5}$ in [3]—is an important next step.
5. **Why a frozen front-end instead of retraining or updating it:** Freezing the public pretrained RaCo-ALIKED (arXiv 2026) and LightGlue (ICCV 2023) weights (exact commits and SHA-256 checksums listed in Section 3.6) is a deliberate scope and reproducibility choice, not an omission of the front-end. The contributions of this work are geometry recovery (conditional cross-tile joint PnP), acceptance selection (prior/consensus-gated near-miss recovery), and information fusion ($6\times6$ DSM-uncertainty-aware Fisher information inside an asynchronous ESKF/MH), not feature-representation learning. Keeping the matcher frozen yields three concrete benefits: (i) **causal isolation**—gains from geometry and fusion cannot be confounded by a retrained encoder, enabling single-factor ablations; (ii) **no scene–training coupling**—the available labelled LTC clips are limited, and fine-tuning on them would compromise the same-protocol external-matcher comparison and the frozen-output reproducibility; and (iii) **empirical competitiveness**—under the same-protocol comparison of Table 8 (identical tiles, DSM, PnP gates, and ESKF, swapping only the matcher backend), the frozen RaCo-ALIKED+LightGlue front-end is best or tied-best in all three `e2e` scenes against SIFT, XFeat, DISK+LightGlue, and a RaCo-ALIKED+MNN ablation. The limitation is equally clear: the frozen sparse front-end still fails on cross-season dense summer forest (`forest_summer_11s`, 0/12), and the LoFTR oracle diagnostic indicates that swapping to a dense front-end alone is insufficient without recalibrating acceptance gates and temporal disambiguation. Updating the front-end with season-invariant representations would require paired-season training data, cross-region held-out evaluation, and renewed threshold calibration; we therefore treat it as explicitly scoped future work rather than a contribution of this paper.

---

## 7. Conclusions

We presented a geometry- and fusion-centric aerial visual geo-localization pipeline evaluated across forest, shoreline water, suburban, and cross-season *Leaving the City* (LTC) flights using frozen pretrained RaCo-ALIKED and LightGlue weights. Conditional cross-tile correspondence pooling (skipping merge when a strict single-tile fix holds $\ge 3\times\text{MIN\_INLIERS}$ = 60 inliers), Schur-complement observability, and first-order DSM uncertainty propagation into an anisotropic $6\times6$ Fisher information matrix reduce long-clip RMSE by 51.8–82.9% (forest: 6.18 m, water: 5.46 m with 17 zero-false-accept shoreline recoveries, suburb: 3.67 m), cut summer suburban RMSE from 25.45 m to 10.26 m (under an empirically calibrated 70 m/s startup velocity-refit ceiling), and preserve 1.74 m raw median accuracy on winter suburbs at $7.7\times$ lower matching time than global search. Building on this frozen baseline, opt-in Stage 13.4 acceleration (confident early exit, prior-heading-only fallback, and descriptor-ranked Top-8 global-pair pruning with pooled joint PnP) yields an additional 1.23–4.18$\times$ CPU speedup while preserving exact 0.0 m parity on `water_long_31s` (2.92$\times$) and cutting `forest_long_31s` RMSE to 3.53 m. A same-protocol external-matcher comparison (Table 8) confirms this frozen front-end dominates SIFT, XFeat, and DISK+LightGlue across water, winter-suburb, and summer-suburb scenes, with prior-guided search providing the largest single gain (water RMSE 29.75 m $\to$ 4.18 m). Equally important, dense-matcher diagnostics over summer forest demarcate the boundary where geometry and fusion alone fail, motivating recalibrated season-invariant dense front-ends coupled with long-term VIO bridging in future work.

---

## Back Matter (MDPI *Sensors* Format)

- **Author Contributions:** Conceptualization, [X.X.]; methodology, [X.X.]; software, [X.X.]; validation, [X.X.]; writing—original draft preparation, [X.X.]; writing—review and editing, [X.X.]. All authors have read and agreed to the published version of the manuscript.
- **Funding:** [Insert grant number or "This research received no external funding."]
- **Data Availability Statement:** Experiments use the public *Leaving the City* (LTC) dataset [3] and publicly hosted Kornia ONNX weights (`raco-aliked` commit `8f251612206a539335b62671c970bd80911495e3`; `lightglue` commit `68c04837a6fe52a082beb1fecded7438a99c8496`). Source code, patches, and frozen evaluation scripts are available in the project repository [insert URL].
- **Conflicts of Interest:** The authors declare no conflicts of interest.
- **Abbreviations:** DSM: Digital Surface Model; ESKF: Error-State Kalman Filter; GNSS: Global Navigation Satellite System; IMU: Inertial Measurement Unit; LTC: *Leaving the City*; MH: Multi-Hypothesis; NIS: Normalized Innovation Squared; ONNX: Open Neural Network Exchange; PnP: Perspective-n-Point; RMSE: Root Mean Square Error; RTK: Real-Time Kinematic; UAV: Unmanned Aerial Vehicle; VIO: Visual-Inertial Odometry.

---

## References

1. Kinnari, J.; Verdoja, F.; Kyrki, V. GNSS-denied geolocalization of UAVs by visual matching with orthophotos. *Int. J. Robot. Res.* / *Robotics* **2022**. *(Please verify exact venue, volume, and pages before submission.)*
2. [Verify exact citation for standard orthophoto/DSM PnP reference if desired, or merge with [1] and [6].]
3. Schleiss, M.; Hölzemann, H.; Rouatbi, F.; Fiolka, T.; Pany, T.; Förstner, R.; Cremers, D. Leaving the City: A Large-Scale Aerial Dataset for Cross-Season Localization in Unstructured Environments. In *Computer Vision – ECCV 2026*; Springer: Cham, Switzerland, 2026; pp. 96–113. https://doi.org/10.1007/978-3-032-37261-1_7.
4. Kinnari, J.; Verdoja, F.; Kyrki, V. Season-invariant GNSS-denied visual localization for UAVs. *arXiv* **2021**, arXiv:2110.01967.
5. Kinnari, J.; Renzaglia, A.; Kyrki, V. LSVL: Large-scale season-invariant visual localization for UAVs. *arXiv* **2022**, arXiv:2212.03581.
6. [Authors]. Satellite Orthophoto and DSM-Assisted UAV Visual Relocalization Using SuperPoint, LightGlue, and IRLS Spatial Resection. *Int. Arch. Photogramm. Remote Sens. Spatial Inf. Sci.* **2026**, *XLIX-B1-2026*. *(Please fill exact author list and page numbers from ISPRS record.)*
7. Zhao, X.; Wu, X.; Chen, W.; Chen, P.C.Y.; Xu, Q.; Li, Z. ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation. *IEEE Trans. Instrum. Meas.* **2023**, *72*, 1–16. https://doi.org/10.1109/TIM.2023.3271000.
8. RaCo Keypoint / Kornia `raco-aliked` Pretrained Weights. *arXiv* **2026**, arXiv:2602.15755; Hugging Face: `https://huggingface.co/kornia/raco-aliked` (commit `8f251612206a539335b62671c970bd80911495e3`).
9. Lindenberger, P.; Sarlin, P.-E.; Pollefeys, M. LightGlue: Local Feature Matching at Light Speed. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, Paris, France, 2023; pp. 17627–17638.
10. Günel, [Initial]. Knowing When You Do Not Know: Failure-Aware Cross-View Aerial Localization. *arXiv* **2026**, arXiv:2612.00042. *(Verify exact author initial/full title before submission.)*
11. Yin, [Initials]; et al. Observation Quality in DSM-Assisted Aerial Localization. *arXiv* **2026**, arXiv:2610.18564. *(Verify exact author list/full title before submission.)*
12. He, [Initial]; Wang, [Initial]. P-SRM: Selective Recovery of Rejected Predictions. *arXiv* **2026**, arXiv:2609.39832. *(Verify exact author list/full title before submission.)*
