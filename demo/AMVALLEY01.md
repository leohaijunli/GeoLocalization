# AMvalley01 · Real-flight visual localization replay

[Play or download the English three-view MP4](amvalley01-three-view.en.mp4) · [Encoding and link verification](amvalley01-three-view.en.json)

This is an offline research replay of an approximately **18 s / 70 m** real flight segment, not the original continuous camera recording. The camera panel shows all **37** published keyframes in the interval at nominal 2 Hz. The 1920 × 1080 H.264 export is **20 s at 24 fps**, including a 2 s hold on the final frame to read the results. All 480 encoded frames were checked for four visible links; the output frame rate is not a localization throughput measurement.

| Panel | What it shows |
| --- | --- |
| **01 — Onboard image** | AMvalley01, advancing on the recorded camera frames. The cross is the calibrated optical centre, **not** a surveyed ground nadir. When available, the arrow shows travel direction estimated from consecutive visual fixes, not aircraft heading. |
| **02 — Fixed reference** | AMvalley02 Anchor A, an RGB image from a separate run with time-paired LiDAR. Four displayed links are selected from geometric inliers at each 1 Hz fix. Optical flow with a round-trip check moves the links into the real intermediate keyframes for display only. The first intermediate image uses verified reverse display tracking from the next fix because forward tracking did not pass. No intermediate image produces a new position. |
| **03 — Map overlay** | North-up LiDAR returns coloured by reference RGB. At valid fixes, current camera RGB is sampled on the supported returns; no full orthophoto or filled-in surface is implied. Gold is the visual camera-centre history and mint is the RTK antenna reference. A numeric error appears only at a scored fix; the rolling RMS is over fixes already seen. |

The displayed reference is the first of two anchors selected once from coarse overlap, not the one chosen by its test error. SIFT + LightGlue, LiDAR-supported 3D points and PnP-RANSAC give **19/19** visual fixes for Anchor A. Its observed horizontal error against the published RTK antenna track is **0.74 m RMS**, **1.47 m P95**. Reference pose labels and **AMvalley02 RTK only** establish the horizontal `EPSG:32638` transform. AMvalley01 RTK helped select the test segment and rough reference area before matching; it does not provide fixes to the estimator or align the finished test trajectory. There is no antenna-to-camera offset correction or altitude score. This short known-area test does not demonstrate blind map search, live guidance, or the same accuracy with a separate public orthophoto and elevation model.

## Attribution and license

- Camera imagery, LiDAR, poses and RTK source: **UAVScenes** (Sijie Wang et al., ICCV 2025, [project and publication](https://github.com/sijieaaa/UAVScenes)), based on **MARS-LVIG** (Haotian Li et al., [HKU MaRS Lab dataset](https://mars.hku.hk/dataset.html)). Publisher data: [UAVScenes pinned archive revision](https://huggingface.co/datasets/sijieaaa/UAVScenes/tree/04a224fd14b0b8fdfd2633e68f20471b85c611a5).
- The **edited video** is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for academic/non-commercial use, per the dataset publishers. Changes include segment selection, resize, temporal holds, correspondences, point rendering, trajectory annotations and English captions. Preserve attribution and the license when sharing adaptations of the video. This notice does not apply the video license to unrelated files in this repository.
- Original JPEGs, LiDAR returns, RTK files, per-frame positions and scoring logs are not part of this repository.

## Re-render from a local experiment

The [renderer](../lab/amvalley_demo_video.py) consumes local capture and scoring artifacts, rather than downloading or embedding the dataset. Use the same verified matcher weights as [the Guide lab](../lab/README.md), [the pinned AMvalley camera–LiDAR calibration](https://github.com/sijieaaa/UAVScenes/blob/909250d14a4460b2a62ea25f08f12ce6367427ac/calibration_results.py), and the publisher's `interval5_CAM_LIDAR` archive. The AMvalley01 image window is `1658228329.464159934.jpg` through `1658228347.462889710.jpg` inclusive, with every other image scored. The displayed AMvalley02 anchor is `1658230590.003855536.jpg` and its paired LiDAR cloud.

- **`--samples`**: the local directory containing the archive's `interval5_CAM_LIDAR` directory. Keep all 37 JPEGs in that query window and the fixed reference JPEG in the original dataset layout.
- **`--capture`**: `visual-poses.json` and `demo-evidence.json`. Capture records the original PnP inlier pixel pairs, the anchor-camera-to-query pose at each accepted fix, the published camera calibration and the LiDAR surface in the anchor camera frame. The capture must fingerprint the original visual results.
- **`--scores`**: `horizontal-visual-poses.json`, `horizontal-score.json`, and `horizontal-score.csv` from the same frozen results. These record the AMvalley02-only transform, visual positions, and their comparison to AMvalley01 RTK without further alignment. The renderer verifies the hashes, frame IDs, timestamps and score before displaying them.

```powershell
python -m lab.amvalley_demo_video --samples <local-samples> --capture <local-capture> --scores <local-scores> --out <new-mp4> --ffmpeg <ffmpeg-with-libx264>
```
