# Morice River · 机身固定相机回放

在 TrailFix 首页打开 **Guide 视觉导航**，即可在八字和直飞间切换。直飞也可用 `/guide?scene=linear` 直接打开。左侧录像的上方朝向机头，右侧地图以北为上；箭头表示 **Blender 参考机头航向**，黄色点是从 MP4 计算出的相机中心，不是 Blender 轨迹。

| 场景 | 录像与工程 | 新版逐秒定位 | 仿真 3D RMS / P95 |
|---|---|---|---|
| **直飞**：匀速、等局部高度，机头和镜头方向不变 | [30 秒 MP4](guide-morice-rigid-linear/morice-rigid-linear-30s.mp4) · [Blender](guide-morice-rigid-linear/morice-rigid-linear.blend) | **30/30** · [CSV](guide-morice-rigid-linear/visual-positions.csv) · [原始 JSON](guide-morice-rigid-linear/guide-observations.json) | 0.0422 / 0.0677 m |
| **八字**：机头随航线转，镜头相对机身不动 | [30 秒 MP4](guide-morice-rigid-figure-eight/morice-rigid-figure-eight-30s.mp4) · [Blender](guide-morice-rigid-figure-eight/morice-rigid-figure-eight.blend) | **30/30** · [CSV](guide-morice-rigid-figure-eight/visual-positions.csv) · [原始 JSON](guide-morice-rigid-figure-eight/guide-observations.json) | 0.0546 / 0.0920 m |

两段均逐帧渲染、解码检查 **720 帧、24 fps、无空白帧**。LightGlue-SIFT 和 OpenCV PnP 从各自的成片取 **0–29 s** 的每秒首帧重新解算，未使用旧观测或真值补点。页面校验源 MP4 的 SHA-256，录影和结果对不上就不加载。未对其他帧插值，也没有经惯导融合。

**左右匹配核对：** 播放时以同色线连接左侧画面与右侧底图上的对应点，每秒展示 8 对经 PnP 核验的内点。中间帧用 OpenCV 光流在解码画面中跟踪这些点，经过前后向一致性和组内运动检查；跟丢的点不会延用。直飞每帧 8 对，八字每帧 5–8 对。跟踪只用于显示，不把视觉定位从 1 Hz 提升至 24 Hz。点击时间轴的秒数可暂停看该秒的直接底图匹配。配对和跟踪数据均绑定源成片与观测。[直飞匹配点 JSON](guide-morice-rigid-linear/guide-match-pairs.json) · [八字匹配点 JSON](guide-morice-rigid-figure-eight/guide-match-pairs.json)

左侧白十字是这台固定下视相机画面的**无人机正下方**。青色箭头由相邻有效视觉位置的水平位移估算，结合观测到的画面转角投在录像上；不是 Blender 参考机头方向，缺有效证据时不画箭头。

**左侧历史轨迹：** 金线由已飞的 1 Hz 视觉点构成，按当前帧特征点与地形求出的显示姿态投到录像地面。未到的航段不显示，缺测处不连线；只保留投影落入画面的部分。它不提供新的定位点。直飞和八字可各用 `python -m lab.guide_history_overlay <案例目录> --out <新JSON>` 复算。

**第三路地图融合视频：** 将实际解码画面按通过几何核验的匹配点和 DTM 投到底图，保留北向、原视频时刻及金色视觉历史。这个叠加不使用 Blender 参考姿态，也不是惯导融合。H.264、896 × 960、30 秒、24 fps；直飞 **720/720** 帧配准，八字 **702/720**，其余 18 帧只有底图和已有轨迹。可下载 [直飞融合 MP4](guide-morice-rigid-linear/morice-rigid-linear-map-overlay-30s.mp4) 或 [八字融合 MP4](guide-morice-rigid-figure-eight/morice-rigid-figure-eight-map-overlay-30s.mp4)。源与验证记录：[直飞](guide-morice-rigid-linear/guide-map-overlay.json) · [八字](guide-morice-rigid-figure-eight/guide-map-overlay.json)。复算：`python -m lab.guide_map_overlay <案例目录> --out <新目录> --ffmpeg <含libx264的本机FFmpeg路径>`。

## 怎么确认摄像头没有独立转动

- **Blender 工程。** 相机是 `UAV airframe` 的子对象，无自己的动画或约束，固定朝下，图像顶部朝机头。两段的相机相对机身矩阵均逐帧验证。直飞全程横移 **40.8044 m**，镜头世界朝向不变；八字的参考机头在 **8 s、23 s** 两次过点时相差 **77.3°**。[直飞 720 帧刚性检查](guide-morice-rigid-linear/rig-check.json) · [八字 720 帧刚性检查](guide-morice-rigid-figure-eight/rig-check.json)
- **实际 MP4。** 另用 OpenCV SIFT 与 PnP 匹配解码后的六帧（含首尾），未读取 Blender 真值或 LightGlue 输出。直飞量得首尾横移 **40.860 m**，所测各帧的画面方向与首帧差不超过 **0.012°**；八字在两个交叉时刻测得画面朝向相差 **77.316°**。[直飞成片检查](guide-morice-rigid-linear/decoded-pose-check.json) · [八字成片检查](guide-morice-rigid-figure-eight/decoded-pose-check.json)

[旧直飞片](guide-morice-continuous/README.md)和[旧八字片](guide-morice-figure-eight/README.md)保留为历史对照。旧直飞片并非原地旋转；解码匹配证实它也横移约 40.8 m，但画面方向从首帧到末帧旋转约 129°，所以不适合做固定相机直飞对照。

## 数据与复现

正射图和摄影测量 DTM：Wedzin Kwa / Morice River，New Graph Environment and contributors，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用同一个 **90 × 90 m** 窗口。正射图裁剪，DTM 裁剪、重采样和平移到局部高程零点；绝对垂直基准未核实。Blender 工程内嵌纹理。[源数据与过程记录](guide-morice-rigid-linear/terrain-source.json)。**这不是实飞精度或无人机动力学验证。**

在项目根目录，复制任一新片目录的 `fixture.json`、`terrain.json`、`terrain-source.json`、`ground.png`、`valid.png`、`dtm-window.tif` 到空目录。用便携 Blender 4.5.9 后台执行 `blender --background --factory-startup --python lab/guide_scene.py -- <新目录> --rigid-linear`；八字用 `--rigid-figure-eight`。

用现有桌面 Python 运行 `python -m lab.video_check <目录>` 验证帧数，再用 `python -m lab.rigid_video_check <目录>` 从成片独立核对运动。复算定位用 `python -m lab.guide_replay replay <目录> --cache <upstreams> --out <新JSON路径>`；加 `--pairs-out <新配对JSON路径>` 可同时导出这次解算的显示点。对已打包的固定相机案例运行 `python -m lab.guide_match_flow <目录> --out <新路径>` 可复算光流。实验依赖和固定模型见 [Lab 复现](../../lab/README.md#复现)；普通回放不用安装 Blender、PyTorch 或模型。
