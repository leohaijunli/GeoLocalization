# TrailFix 山径定位 · v0.2

**离线桌面概念验证：用航拍影像与底图核对地标。** Sync Lite / Ace 用于核对徒步者的地面位置；Guide 是相机中心的三维视觉定位回放。程序不接入飞控，也不替代紧急求救。

## 直接试用（Windows）

1. 双击 [`Start-TrailFix.cmd`](Start-TrailFix.cmd)。也可手动打开启动窗口显示的 `http://127.0.0.1:8765/`。保持启动窗口开启，使用完可按 `Ctrl+C` 结束。
2. 点击 **载入离线示例**。左图是模拟航拍照片，右图是实际的 USDA NAIP 正射底图；高程来自 USGS 3DEP。查看两图中道路和地貌是否对应。
3. 点击 **选用演示标记**。勾选核对确认，点击 **计算地面坐标**。界面给出 WGS84 十进制度经纬度、高程/垂直基准，可复制或保存 JSON。示例不是求救坐标，且坐标不是自动发送的。

[照片模式截图](desktop-preview.png) · [Sync Lite 回放截图](sync-preview.png) · [左侧历史轨迹截图](guide-history-preview.png) · [第三路融合视频代表帧](examples/bc/guide-map-overlay-preview.jpg)

[British Columbia 实拍案例](examples/bc/README.md)：含 Quadra Island 40–55 m 航次的离线回放及匹配拒绝对照（正射拼接图，非单帧验证）。

[BC 下载包与开源 A/B 实验](lab/README.md)：含 Quadra 和 Morice River 的可下载 GeoTIFF、Blender 真值回放、XFeat 与 LightGlue 对照。正式桌面版的匹配器尚未替换。

[UAV‑VisLoc v3 实飞单帧定位](lab/UAV-VISLOC.md)：公开航拍图对卫星参考图的水平误差与漏配率；在已知航区离线评估，不使用惯导融合。

[Leaving the City 专区](lab/ltc/README.md) · [技术说明与外部对照](lab/ltc/TECHNICAL.md)：实飞回放代码、飞行高度与速度、地图、机载传感器和论文对比。

[Leaving the City 森林上空定位](lab/ltc/LTC-FOREST.md) · [郊区、市区与水域](lab/ltc/LTC-TERRAINS.md)：同一批视觉观测下比较纯视觉、视觉＋IMU 和匀速外推。

[LTC PnP 内点门槛对照](lab/ltc/LTC-PNP.md)：同一批航段上比较 20 和 10 个内点。

[LTC 视觉＋IMU 演示视频与评分](lab/ltc/demo/LTC-REPLAY.md)：森林、郊区、市区、水域均采用稳健融合，视觉更新中断时继续 IMU 推算并显示导航健康。机载画面直接显示轨迹和运动方向；仅水域启用方案 A 岸线筛选（首选候选）。

[LTC 水域岸线验证与稳健融合](lab/ltc/LTC-WATER-LANDMARK.md)：对比岸线方案、首选候选和只换融合器的结果；冻结基线不变。

[Morice River 固定相机八字与直飞](examples/bc/GUIDE-RIGID.md)：真实正射影像和 DTM、30 秒／24 fps MP4、Blender 工程和全程视觉定位数据。

[English three-view demo (MP4)](demo/straight-flight-three-view.en.mp4) · [Preview frame](demo/straight-flight-three-view.en-preview.jpg). A 30-second straight-flight replay with the onboard image, the north-up reference track, and the map-registered video shown together. English captions explain each view. The flight is simulated over real BC terrain.

[English demo with continuous landmark links (MP4)](demo/straight-flight-three-view-all-links.en.mp4). The same straight-flight replay, with four matching pairs linked in all 720 frames.

[AMvalley01 实拍三视角（英文 MP4）](demo/amvalley01-three-view.en.mp4) · [方法、限制与来源](demo/AMVALLEY01.md)。同步查看实拍画面、跨航次匹配连线，以及叠在 LiDAR 地图上的轨迹和对 RTK 的逐秒水平误差。已知区域的离线研究回放，不是实时推理或同源仿真；成片采用 CC BY-NC-SA 4.0。

[实拍验证准备与数据清单](lab/REAL-VALIDATION.md)：独立正射图、原始连续录像及不同航段的完整验收条件；AMvalley01 回放不替代这项验收。

本工作站已准备启动器所需的隔离 Python 环境。其他 Windows 电脑初次设置时，在本目录用 PowerShell 运行（推荐 64 位 Python 3.11/3.12）。首次安装依赖需要联网，之后不需要：

```powershell
$venv = Join-Path $env:LOCALAPPDATA 'TrailFix\desktop-venv'
py -3 -m venv $venv
& "$venv\Scripts\python.exe" -m pip install -r requirements.txt
& "$venv\Scripts\python.exe" -X utf8 -B run.py --browser
```

## Guide：显示整个飞行过程的视觉位置

1. 从首页点击 **打开 Guide 视觉导航**，或访问同一本机地址的 `/guide`。默认是 **八字航线**，也可切换到 **直飞**（`/guide?scene=linear`）。相机刚性固定在机身下方，直飞时机头和镜头方向不变；八字时镜头只随机身转。仅回放内置实验，不会在浏览器里重新运行匹配，也不需安装 Blender、Torch 或权重。
   - 右上角 **中文 / English** 切换 Guide 的标签、图例和状态消息，不重置播放位置或图层。默认中文，切换后在本机浏览器保存偏好；也可用 `?lang=en` 打开英文。
2. 播放连续 MP4，使用下方逐秒样本时间轴跳转。俯视图黄色是图像匹配实际算出的相机位置，浅绿虚线是独立的 Blender 参考，箭头是参考机头航向。录像以机头为上方、地图以北为上。**8 s、23 s** 是八字的两个交叉时刻；比较同一路过位置、不同朝向的两次解算。两条轨迹很接近时可单独切换图层。
   - 默认显示匹配点并自动连线。每秒展示 8 对来自底图匹配的内点；中间帧使用光流在同一录像中跟踪这些地标，只画还跟得住的点。光流仅用于显示、不新增定位结果。取消「连接对应点」可只保留编号；点击「核对当前采样帧」可暂停回看该秒的原始匹配。
   - 左侧白色十字标出**无人机正下方**。镜头固定下视，机体本身不在画面里。青色箭头用相邻视觉坐标的水平位移估计运动方向，然后换算到左侧画面方向；它和右侧 Blender 参考机头箭头不是同一个量。
   - 左侧金线是**历史轨迹**：用当前画面匹配姿态把已通过视觉定位的航段投影到地面，只画落在画面内的部分，不提前画后续航段。越过缺测不会补线，可关闭该图层。
   - 展开时间轴下「**第三路 · 地图融合视频**」，可同时观看原录像与北向朝上的地图叠加；第三路跟随原片播放和跳转，也可下载独立 MP4。青色边框是已配准的航拍画面，金线仍是 1 Hz 的视觉历史；配准不通过只显示底图。
3. 在「当前样本」查看局部东、北、相对高程、对参考的 3D 误差及匹配内点、像素重投影 RMS 和画面支撑率；在「全程视觉定位表」查看 **0–29 s** 的全部结果，也可导出 CSV。每个位置对应一张按 **1 Hz** 抽取的帧；在未接受样本处留空并断线，不复制前一位置或参考位置。Z 未换算成海拔或离地高度。
4. 两段样例均没有惯导。若有**外部已融合并对齐的**结果，可用「外部融合日志」中的空 JSON 模板，填入 `samples`，每行提供 `time_s`、`frame_index`、`camera_center_local_m: [E, N, Z]`。按视频秒数升序，时间和源帧号必须与时间轴一一对应；允许缺测，不能重复。`alignment` 中录像会话、文件指纹、时间零点和局部坐标基准必须与当前场景完全匹配。模板不含位置，只应用于确已对齐的日志；页面不处理原始 IMU，不验证日志真实性，导入在浏览器本页内完成。

两段新版成片均重新解算出 **30/30** 个视觉观测。直飞的 3D RMS 为 **0.0422 m**，八字为 **0.0546 m**。这是同源图像和几何下与 Blender 模拟相机中心的差值，不是实际无人机的定位精度。桌面已有的 Sync Lite / Ace 地面选点流程不受影响。

## Sync Lite：短录像抽样回放

1. 点击 **载入 BC 回放示例**，或在「导入自己的资料」选择 **MP4 + 正射 GeoTIFF**。建议先用常见 H.264 MP4，剪成 **≤30 秒、≤64 MiB** 的近垂直俯拍片段。当前不需要飞行日志；视频无音频输出，不做实时视频接入。
2. 点击时间轴，核对单个抽样帧及其底图轮廓。时间以片段起点为零，按解码器报告的帧率估算；最多取 12 帧，不代表验证了采样时刻之间的所有画面。
3. **相邻一致**的帧允许在绿色共同支撑区选点；**只有单帧**、没有匹配或无法解码的帧不会沿用前一个结果。切换帧会清除已选点和核对确认。复制及 JSON 导出会注明来源帧，仍要求选择真实可见的当前地面位置并人工复核。

内置回放是对 [Botanical Beach 2026 年真实正射影像裁图](examples/bc/README.md)移窗并加入无纹理片段后生成的，匹配用的是独立的 2025 年影像；**不是原始航拍录像**。8 秒示例里，9 个抽样帧有 5 个相互支持、3 个无匹配、1 个仅单帧匹配。此示例可以复现软件工作流程，不证明实际低空定位精度。需要实飞验证时，请用真实 BC MP4 和独立底图替换示例。

## 用自己的资料

- **照片：** JPG/PNG，≤20 MiB、短边 ≥200 px。第一版约束为日间、清晰、近垂直俯拍、平缓开阔地。可直接使用相机已有的照片导出能力；不要求 `.srt` 或遥测。EXIF 方向只用于正确显示，不读取 GPS 坐标用于定位。单照片模式仍可独立使用。
- **底图：** 8 位 RGB 或灰度正射 GeoTIFF，包含 CRS 和像素地理变换，≤48 MiB。建议把目标区域先裁到约 1–2 km、保留可辨认的地标；仅把普通卫星地图截图改成 `.tif` 不可用。匹配底图长边最多按 2500 px 处理，处理后像素间距超过 3 m 时拒绝导入。该阈值不是精度保证；可得到合规授权的亚米级正射影像更适合作首测。下载位置和数据授权要随地区确认，不能默认缓存商业地图服务。
- **高程：** 单波段、米单位的 GeoTIFF DEM，≤48 MiB；按数据文档填垂直基准。没有 DEM、选点未被覆盖或为 NoData 时，不给出高程。不会把 NAVD88、CGVD2013、EGM 等高程自动标成 WGS84 椭球高。高程是地表栅格值，不是无人机高度。
- **标位置：** 在绿色匹配支撑区内选择**拍到的本人脚下**，或**仍是本人当前位置的起飞标记**；在确认前检查两幅图上的固定地标。无人机在哪、镜头中心在哪、本人的地面坐标是三件事。本人在树下、照片里没有同位置的可辨标记，或者拍照后已经离开该点时，不应把其他可见地标当成自己的位置。

## 核心与验证

`trailfix/matching.py` 用多尺度 SIFT、描述子近邻比值及稳健单应性匹配照片和正射影像。匹配至少要有 20 个一致点，满足比例、分布和足迹约束；如果找到相近的不同解，拒绝选一个。`trailfix/workflow.py` 要求人工核对照片和底图，只允许从匹配支撑区内标点，不向外推。若 DEM 有足够覆盖，且足迹采样的 P95–P05 起伏大于 25 m，拒绝输出二维坐标；这是原型使用范围的筛选条件，不保证地形安全或误差上界。没有可靠 DEM 时，软件明确提示没有筛查起伏。

`trailfix/replay.py` 额外比对相邻、分别配准通过的抽样帧：在两帧支撑区内直接匹配地标，再用各自变换投到底图。至少 12 对且过半的候选地标需在底图上相差不超过 3 px，并有足够的共同支撑面积。冻结帧不能相互确认，也不会跨过无效样本补点。该检查减少孤立匹配，不能排除两帧对同一错误地貌的一致误判；宽图自动分块和三维斜拍定位仍未实现。

Sync Lite / Ace 通过底图仿射变换及 CRS 转换得到 WGS84，再按需要查询 DEM。界面中的像素残差只衡量匹配几何一致性，无法衡量底图本身的绝对误差，也不代表人点选得准。单帧图像 + 平面模型无法解决峡谷、斜视、强起伏、林冠遮挡和跨季节视角差异。Guide 仅回放内置仿真相机的局部位置；软件不提供实时飞行定位、返航路线或无底图全球定位。

```powershell
& "$env:LOCALAPPDATA\TrailFix\desktop-venv\Scripts\python.exe" -X utf8 -B -m unittest discover -s tests -v
```

自动测试覆盖 Guide 时间轴、固定相机直飞、拒绝旧视频配新报告、光流来源、CSV、缺测和录像跳转，以及 Sync Lite / Ace 的原有流程。Chromium 端到端测试核对左右连线端点、播放中跟踪、机身正下方与运动箭头，以及缺测时的清除。测试入口为 `tests/browser_smoke.mjs`；这些是桌面软件测试，不是野外精度验证。

随附数据与复现入口见 [`demo/SOURCES.md`](demo/SOURCES.md)，产品调研、实测方案和手机端路径见 [`PRODUCT.md`](PRODUCT.md)。HTTP 服务仅绑定本机回环地址，不上传输入或坐标。录像在本机临时解码，结束后删除暂存媒体；进程中仅保留最近两个照片候选及最近一段录像的可选点帧。复制或保存是手动操作，软件不联系救援队。

> **现场优先级：** 没有手机网络不等于没有卫星定位，先试手机定位和离线地图。软件不能让原厂不允许起飞的无人机起飞，也不能保证失去定位时的悬停或返航。遇到人身危险优先使用已可用的紧急联络手段；不要为运行原型而延误求救或冒险飞行。
