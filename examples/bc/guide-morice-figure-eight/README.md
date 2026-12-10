# Morice River 八字航线 · Guide 全程回放

[30 秒连续 MP4](morice-figure-eight-30s.mp4) · [Blender 工程](morice-figure-eight.blend) · [全程视觉定位 CSV](visual-positions.csv) · [原始视觉观测 JSON](guide-observations.json)

> **历史对照。** 该片相机可独立转动。当前 Guide 默认使用[机身固定相机版](../GUIDE-RIGID.md)，本片及原观测保留用于复核。

这段旧片同样按 **0–29 s** 各独立解算一次视觉位置，两个交叉时刻为 **8 s** 和 **23 s**。录像为 **24 fps**，没有解算其余 690 帧的位置。

## 结果

| 录像 | 解码 | 有效视觉观测 | 对 Blender 参考的 3D RMS | 3D P95 |
|---|---|---:|---:|---:|
| 八字 | 30 秒、24 fps、720 帧，无空白帧 | 30/30 | 0.0419 m | 0.0675 m |
| [同一地形的直线对照](../guide-morice-continuous/README.md) | 30 秒、24 fps、720 帧，无空白帧 | 30/30 | 0.0390 m | 0.0609 m |

| 八字交叉时刻 | 源帧（从 0 起） | 视觉东 / 北 / 相对高（m） | 3D 误差 | 几何内点 |
|---|---:|---:|---:|---:|
| 8 s | 192 | −0.001 / +0.004 / 31.813 | 0.0136 m | 193/209 |
| 23 s | 552 | +0.015 / +0.004 / 31.811 | 0.0188 m | 190/213 |

[视频解码检查](video-check.json) · [Blender 参考位置](truth.json)。两次过点的 Blender 参考相机中心相同，偏航角相差 33.9°；两次独立解算的位置相差 0.0162 m。定位用官方 LightGlue-SIFT 和 OpenCV `solvePnPRansac`；只在解算结束后与 Blender 轨迹比对。**这是用同源纹理和已知标定的仿真，不是实飞精度。** 两段视频没有故意遮挡，不能用它们的成功率评估失配拒绝能力；也没有真实惯导融合结果。

## 地形与复现

Wedzin Kwa / Morice River 的 90 × 90 m 窗口。New Graph Environment and contributors，`stac-imagery-uav-bc`，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。正射图经裁剪；摄影测量 DTM 经裁剪、重采样和平移，局部起伏约 15.5 m。未核实绝对垂直基准，Z 不是海拔或离地高度。Blender 工程内嵌纹理。[来源与处理](terrain-source.json) · [DTM 窗口](dtm-window.tif)。

在 `trailfix-desktop` 使用 [已校验的实验依赖和权重缓存](../../../lab/README.md#复现)，可断网重跑视频解码检查和 Guide 匹配。`--out` 须指定新文件。

```powershell
$py = Join-Path $env:LOCALAPPDATA 'TrailFix\desktop-venv\Scripts\python.exe'
$lab = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-matcher-ab'
$fixture = 'examples/bc/guide-morice-figure-eight'
& $py -X utf8 -B -m lab.video_check $fixture
& $py -X utf8 -B -m lab.guide_replay replay $fixture --cache (Join-Path $lab 'upstreams') --out (Join-Path $lab 'morice-eight-guide-recheck.json')
```

重新渲染时，把本目录的 `fixture.json`、`terrain.json`、`ground.png`、`valid.png`、`terrain-source.json` 与 `dtm-window.tif` 复制到新目录，运行 `blender --background --factory-startup --python lab/guide_scene.py -- <新目录> --figure-eight`。不用改活动 Blender 工程或装 Add-on。
