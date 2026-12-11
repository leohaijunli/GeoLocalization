# Leaving the City · Vision + IMU replay

One English MP4 per terrain, plus the manifest that fingerprints every input and output:

- Forest — [`ltc-forest-vision-imu.en.mp4`](ltc-forest-vision-imu.en.mp4)
- Suburban — [`ltc-suburb-vision-imu.en.mp4`](ltc-suburb-vision-imu.en.mp4)
- Urban — [`ltc-urban-vision-imu.en.mp4`](ltc-urban-vision-imu.en.mp4)
- Water — [`ltc-water-vision-imu.en.mp4`](ltc-water-vision-imu.en.mp4)
- [Manifest and per-case statistics](ltc-vision-imu-replay.json)

Each 1920 × 1080 H.264 file is **372 frames at 24 fps (15.5 s)**. Every second of flight advances one keyframe; the final keyframe is held a little longer to read the totals. This is an **offline replay**, not live inference. Positions are the fused **vision + IMU** track of the **20-inlier** visual baseline. The publisher's RTK/INS track is used only for scoring and visualization after freezing; it never feeds the estimate.

## What the three panels show

| Panel | What it shows |
| --- | --- |
| **01 — Onboard image** | The real nadir keyframe (1600 × 1100 source). The cross marks the image centre. The match overlay shows **green ALIKED keypoints**, **blue LightGlue query pairs**, **gold PnP inliers and hull** for an accepted fix, and **red** inliers and hull for a rejected candidate. The lower-right **north-up inset** shows the estimated ground track in gold and the RTK track in dashed mint. Its gold arrow and the bearing below the image show the estimated motion between consecutive fused positions, not camera heading. No arrow is drawn across missing positions or when there is no displacement. |
| **02 — Map** | North-up NRW DOP10 orthophoto crop in metres. **Gold** is the fused vision + IMU track as it is emitted; **mint dashed** is the full RTK reference. The connector is the horizontal deviation at the current camera time. Grid and scale bar are in metres. |
| **03 — Deviation** | Per-second horizontal error against RTK, current deviation, running RMS, and the frozen segment totals. Empty slots are fixes with no accepted position. |

## Cases and frozen results

| Terrain | Case | Campaign | Sample group | Outputs | Median | RMSE | P95 | Max | ≤5 m | ≤10 m | ≤25 m |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | `forest02` | 2022-06-14 | summer follow-up | 14/14 | 6.91 m | 6.34 m | 8.72 m | 9.53 m | 6 | 14 | 14 |
| Suburban | `suburb01` | 2024-01-29 | initial control | 14/14 | 2.33 m | 2.79 m | 4.49 m | 4.77 m | 14 | 14 | 14 |
| Urban | `urban01` | 2024-01-29 | initial control | 14/14 | 2.09 m | 2.36 m | 3.71 m | 4.41 m | 14 | 14 | 14 |
| Water | `random-water01` | 2022-02-23 | random sample | 7/14 | 63.02 m | 80.15 m | 129.19 m | 136.60 m | 0 | 0 | 2 |

Threshold columns use **all 14 query frames as the denominator**, not only the accepted outputs. The random water segment emitted seven fused positions, none within 10 m and only two within 25 m. Its missed frames stay in the video. The summer forest segment is shown because it localizes end to end; the autumn segment (`forest03`) rejects every frame and is documented in [the forest report](../lab/LTC-FOREST-MORE.md). The initial `water01` control produced no positions at all.

The video statistics are re-derived from the frozen trajectory file and checked against the frozen score row by row before encoding. The manifest records the SHA-256 of the trajectory, score, match evidence, orthophoto, INS slice and encoded MP4 for each case.

## Regenerate locally

The renderer reads the frozen LTC artifacts, cached images and display-only match evidence. If the INS slice is missing, it fetches just the reference window and checks its hash against the frozen score. It does not change any estimate. Regenerate the evidence first if `lab/ltc-match-evidence-<case>.json` is missing:

```powershell
python -m lab.ltc_match_evidence --cache <trailfix-ltc> --models <trailfix-ltc> --case forest02 suburb01 urban01 random-water01 --threads 4
```

Then render the videos:

```powershell
python -m lab.ltc_demo_video --cache <trailfix-ltc> --out <new-demo-dir> --ffmpeg <ffmpeg-with-libx264>
```

Optional `--terrain forest suburb urban water` renders a subset. The output directory must not already contain the target MP4s or `ltc-vision-imu-replay.json`.

## Attribution and license

- Camera imagery, IMU and RTK/INS reference: **Leaving the City**, © 2026 Fraunhofer FKIE, [CC BY 4.0](https://ltc.cvg.cit.tum.de/LICENSE.txt). See M. Schleiss et al., *Leaving the City: A Large-Scale Aerial Dataset for Cross-Season Localization in Unstructured Environments*, [ECCV 2026](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/10923.pdf), pp. 96–113.
- Orthophoto: **NRW DOP10 2023**; surface model: **NRW bDOM50 2025**, © Geobasis NRW ([dl-de/zero-2.0](https://www.govdata.de/dl-de/zero-2.0)).
- The video edits are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Edits include segment selection, resizing, temporal holds, match and track overlays, and English captions. The underlying data retain their original licenses.
- Each video covers one short flight window. It does not establish terrain-wide accuracy, live guidance, or blind map search performance.
