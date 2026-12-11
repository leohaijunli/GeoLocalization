# Leaving the City · Vision + IMU replay

One English MP4 per terrain, plus the manifest that fingerprints every input and output:

- Forest — [`ltc-forest-vision-imu.en.mp4`](ltc-forest-vision-imu.en.mp4)
- Suburban — [`ltc-suburb-vision-imu.en.mp4`](ltc-suburb-vision-imu.en.mp4)
- Urban — [`ltc-urban-vision-imu.en.mp4`](ltc-urban-vision-imu.en.mp4)
- Water (Plan A + robust fusion, primary candidate only) — [`ltc-water-vision-imu.en.mp4`](ltc-water-vision-imu.en.mp4)
- [Manifest and per-case statistics](ltc-vision-imu-replay.json)
- [Flight altitude, ground speed, hardware and methods](../TECHNICAL.md)

Each 1920 × 1080 H.264 file is **372 frames at 24 fps (15.5 s)**. Every second of flight advances one keyframe; the final keyframe is held a little longer to read the totals. All four offline clips use **robust fusion, continuous IMU fallback, and navigation health**. Forest, suburban and urban keep their original 20-inlier visual observations. Water uses **Plan A shoreline verification**, passing only the primary candidate to the same fusion. Shoreline screening is enabled for this water case explicitly, not automatically inferred from the image. RTK/INS is used only for scoring and visualization; it never feeds the estimate or navigation health.

## What the three panels show

| Panel | What it shows |
| --- | --- |
| **01 — Onboard image** | The real nadir keyframe (1600 × 1100 source). The **white cross** marks the calibrated optical centre, not a surveyed ground nadir. The trail and **cyan travel arrow** meet at the cross in camera axes; this is not terrain registration or aircraft heading. **Purple dashes** mark IMU-only estimates. Water shows the primary pose's PnP and shoreline diagnostics; other clips show their ALIKED, LightGlue and PnP match overlays. |
| **02 — Map** | North-up NRW DOP10 orthophoto crop. **Gold** is the fused track, **purple dashed** marks IMU-only estimates, and **mint dashed** is the full RTK reference. The connector is the horizontal deviation at the current camera time. Grid and scale bar are in metres. |
| **03 — Deviation** | Per-second horizontal error against RTK. Purple outlines mark IMU-only estimates. **Navigation health** shows age of the last accepted visual update and model-based horizontal uncertainty; neither uses RTK. |

## Cases and frozen results

| Terrain | Case and per-frame scores | Positions | IMU-only | Median | RMSE | P95 | Max | ≤5 m | ≤10 m | ≤25 m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | [`forest02`](../results/ltc-robust-forest02-continuous-scores.json) | 14/14 | 2 | 6.20 m | 5.82 m | 7.91 m | 7.99 m | 5 | 14 | 14 |
| Suburban | [`suburb01`](../results/ltc-robust-suburb01-continuous-scores.json) | 14/14 | 0 | 2.29 m | 2.91 m | 4.56 m | 4.76 m | 14 | 14 | 14 |
| Urban | [`urban01`](../results/ltc-robust-urban01-continuous-scores.json) | 14/14 | 0 | 1.95 m | 2.28 m | 3.48 m | 4.45 m | 14 | 14 | 14 |
| Water (Plan A) | [`random-water01`](../results/ltc-landmark-primary-continuous-scores.json) | 14/14 | 2 | 14.28 m | 18.86 m | 33.61 m | 33.95 m | 1 | 4 | 11 |

Threshold columns use **all 14 query frames as the denominator**; RMSE uses frames with a position. Relative to the original results on the same timestamps, horizontal RMSE improves in forest (**6.34 → 5.82 m**) and urban (**2.36 → 2.28 m**), and increases slightly in suburban (**2.79 → 2.91 m**). On water's seven shared output frames it falls from **80.15 to 15.21 m**; the **18.86 m** in the table includes all 14 estimates. Water changes both the visual validation and fusion. See the [water report](../LTC-WATER-LANDMARK.md) for the archived comparisons.

Forest and water each have two natural IMU-only frames; suburban and urban have visual updates throughout these clips. Continuous IMU keeps estimates visible after initialization while the IMU remains valid. After **5.01 s** without an accepted visual update, health marks the estimate **unreliable**, not missing. The natural gaps here are short; these clips do not validate accuracy in longer outages. All panels were regenerated from the frozen camera, map, trajectory and score inputs fingerprinted in the manifest. The original baseline and fixed-cutoff comparison files were retained separately.

## Regenerate locally

From the repository root, the renderer reads cached images and the frozen `lab/ltc/results/ltc-robust-<case>-continuous-{trajectories,scores}.json` pairs, or the `ltc-landmark-primary-continuous` pair for water. The [fusion and scoring commands](../LTC-WATER-LANDMARK.md#复现) use `--primary-only --continuous-imu` on each case's frozen visual file (Plan A for water only). The renderer verifies the positions and navigation health and replays the selected fusion with SciPy to recover camera attitude. If the INS slice is missing, it fetches only the reference window and checks its hash. Regenerate any missing match evidence for the non-water cases first:

```powershell
python -m lab.ltc.ltc_match_evidence --cache <trailfix-ltc> --models <trailfix-ltc> --case forest02 suburb01 urban01 --threads 4
```

Then render the videos:

```powershell
python -m lab.ltc.ltc_demo_video --cache <trailfix-ltc> --out <new-demo-dir> --ffmpeg <ffmpeg-with-libx264>
```

Optional `--terrain forest suburb urban water` renders a subset. The output directory must not already contain the target MP4s or `ltc-vision-imu-replay.json`.

## Attribution and license

- Camera imagery, IMU and RTK/INS reference: **Leaving the City**, © 2026 Fraunhofer FKIE, [CC BY 4.0](https://ltc.cvg.cit.tum.de/LICENSE.txt). See M. Schleiss et al., *Leaving the City: A Large-Scale Aerial Dataset for Cross-Season Localization in Unstructured Environments*, [ECCV 2026](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/10923.pdf), pp. 96–113.
- Orthophoto: **NRW DOP10 2023**; surface model: **NRW bDOM50 2025**, © Geobasis NRW ([dl-de/zero-2.0](https://www.govdata.de/dl-de/zero-2.0)).
- The video edits are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Edits include segment selection, resizing, temporal holds, match and track overlays, and English captions. The underlying data retain their original licenses.
- Each video covers one short flight window. It does not establish terrain-wide accuracy, live guidance, or blind map search performance.
