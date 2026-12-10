# Morice River：连续三维地形仿真

[30 秒 H.264 MP4](morice-continuous-30s.mp4) · [可编辑 Blender 工程](morice-terrain.blend) · [0 / 15 / 29 秒画面对照](morice-timeline-preview.jpg) · [全程视觉定位 CSV](visual-positions.csv)

> **历史对照。** 该片中相机会相对航路改变朝向，并非固定在机身上的纯直飞。当前 Guide 默认使用[机身固定相机版](../GUIDE-RIGID.md)，本片及原观测保留用于复核。

- **连续镜头：** 896 × 672，24 fps。Blender 以连续相机运动逐帧渲染，不是把 1 Hz 的抽样帧拼成视频；实际解码 720 帧，30.0 秒，未检出空白帧。[校验结果](video-check.json)
- **真实地形来源，模拟相机：** 选取 Wedzin Kwa / Morice River 的 90 × 90 m 窗口。0.20 m/px 的真实正射图贴在由同批摄影测量 DTM 生成的网格上，网格相对起伏约 15.5 m。DTM 窗口以约 1 m 取样；原始垂直基准未确认，本例只验证相对地形。Blender 文件内嵌纹理，不依赖活动工程。[两项源数据、授权与处理记录](terrain-source.json) · [裁剪后的 DTM](dtm-window.tif)
- **版权与修改：** New Graph Environment and contributors，`stac-imagery-uav-bc`，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。影像和 DTM 已裁剪，DTM 做了重采样并平移到局部高程零点，视频相机路径由 Blender 生成。

## 用于 Guide 离线验证

按 **1 Hz** 从同一部 24 fps 成片中独立抽取 30 帧。[实验结果](guide-observations.json)记录了本场景收到的 30 个视觉观测及其对 Blender [独立相机真值](truth.json)的误差。由原版 LightGlue 和 OpenCV 解算，没有把真值传入匹配，没有惯导融合，也没有实时吞吐率测试。连续片没有故意遮挡帧，因此不用于证明拒绝逻辑。位置仅为仿真局部坐标，**同源纹理和几何下的误差不代表实飞精度，也不能与白皮书中真实飞行的惯导融合误差直接比较**。

在 `trailfix-desktop` 运行：

```powershell
$py = Join-Path $env:LOCALAPPDATA 'TrailFix\desktop-venv\Scripts\python.exe'
$stage = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-matcher-ab'
$fixture = 'examples/bc/guide-morice-continuous'
& $py -X utf8 -B -m lab.video_check $fixture
& $py -X utf8 -B -m lab.guide_replay replay $fixture --cache (Join-Path $stage 'upstreams') --out (Join-Path $stage 'morice-guide-recheck.json')
```

制作端使用隔离的 Blender 4.5.9 后台进程。可通过 `python -m lab.morice_terrain <新目录>` 准备数据，然后执行 `blender --background --factory-startup --python lab/guide_scene.py -- <新目录> --continuous` 重新生成；运行前确认目标目录中没有已有的成片和 Blender 文件。
