# TrailFix：BC 下载门槛与开源匹配器 A/B（2026-12-10）

**决策：暂不更换 TrailFix v0.2 的默认匹配器。** 两款开源候选均在「同一底图有两个一样的候选位置」的对照中误收了一个位置。LightGlue 是值得继续评估的候选，因为它找回了旧版拒绝的 Quadra 宽图；当前结果不够放行。实验在 `lab/` 完成，没有把模型依赖加入正式桌面版。

## BC 底图：实际下载、按本地文件复核

| 区域 | 可直接导入的 GeoTIFF | 资格与限制 |
|---|---|---|
| Quadra Island / Annex，2021-05-27 | [`ortho.tif`](../examples/bc/downloaded/quadra/ortho.tif) · [来源与校验清单](../examples/bc/downloaded/quadra/manifest.json) | Hakai CC BY 4.0；124 × 138 m、0.10 m/px、约 1.0 MB；选框内 **24.1%** 是有效影像，其余是缺口。 |
| Wedzin Kwa / Morice River，2026-09-23 | [`ortho.tif`](../examples/bc/downloaded/morice/ortho.tif) · [来源与校验清单](../examples/bc/downloaded/morice/manifest.json) | New Graph Environment 和其数据贡献者，STAC 发布项，CC BY 4.0；240 × 240 m、0.20 m/px、约 3.0 MB；这个小窗口 **100%** 有效。源 COG 约 1.35 GB，读取窗口而非整景。尚未用同地独立飞行照片检验匹配。 |

每包保留坐标系、范围、日期、授权、处理后分辨率、有效覆盖和 SHA-256；未包含 DEM。`check` 只打开本地文件，不请求数据源。覆盖率只属于所选窗口，不代表沿线或 BC 全省。`lab/bc_pack.py` 是三个已知地点的下载入口，不是省级任意路线下载器。正式发布的离线包必须对已有合规影像的路线标出可用覆盖，不拿 Google Maps 缓存或粗分辨率影像冒充可定位图层。

## 同一批输入上的 A/B

共有 18 个比较输入：两处 BC 相互独立采集的正射影像组成的 4 个输入（含同地不同裁窗，不等于 4 次独立航飞）、9 个可见地面的 Blender 抽样帧、5 个应拒绝的输入。反例包括同省错地点、外省错图、重复地貌、无纹理和 Blender 遮挡。所有方案使用同一套 OpenCV 几何放行阈值。BC 正射裁图自身的坐标只用于事后检查是否落在对应地点，不作为算法输入，也不是地面测量真值。

| 方法 | BC 图像正确候选 | 反例误收 | Blender 正确接受 20/30/45 m | 已支持仿真点 P95（仅用于数值回归） |
|---|---:|---:|---:|---:|
| 现有 v0.2 | 3/4 | 0/5 | 3/3 · 3/3 · 3/3 | 0.047 m（63 点） |
| **XFeat** 官方稀疏匹配 | 3/4 | **1/5** | 0/3 · 0/3 · 1/3 | 0.012 m（仅 7 点；另外 8 帧未定位） |
| **LightGlue + 官方 SIFT 提取器** | 4/4 | **1/5** | 2/3 · 3/3 · 3/3 | 0.054 m（53 点） |

**Quadra 宽图：** 96 × 72 m，LightGlue 给出 83 个几何一致点、16.76% 的有效支撑区。现有版和 XFeat 拒绝整张宽图。这个结果仍不能外推到整张图。**重复负例：** 把同一真实底图作为两个空间上分离的候选；两处都能解释输入，因此必须拒绝输出唯一位置。XFeat 和 LightGlue 的单次全图匹配各自偏向一处，现有匹配后检查没有识别第二处。下一步应分别配准重叠地图块、保留空间上不同的竞争候选，再扩充近似而不完全相同的重复地貌反例。不要放宽门槛去补命中率。

[完整机器可读结果](ab-bc-blender.json)。PyTorch 2.8.0+cpu、OpenCV 4.12；候选匹配器缓存已抽取的参考特征，故运行时间仅为本机实现的阶段测量，不当作算法速度排名。固定源码：[XFeat `e92685f`](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a)（示例原值 0.82 余弦阈值），[LightGlue `5a650c4`](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73)（`v0.1_arxiv` SIFT 权重，不使用 SuperPoint）。只包了一层本地载入和 I/O，未修改上游推理。首次联网准备时校验源码和权重，测试时禁止 Torch Hub 联网取权重。

### 扩大范围的受控对照

固定 9 个 Blender 输入帧与底图 0.10 m/px 像素间距，只改变可搜索底图的范围。覆盖率由仿真真值在事后投影采样计算，未提供给匹配器。

| 有效影像所在的底图裁框 | 帧内地面采样覆盖率（9 帧最小值） | v0.2 正确接受 | XFeat 正确接受 | LightGlue-SIFT 正确接受 |
|---|---:|---:|---:|---:|
| 70 × 70 m | 97.8% | 9/9 | 1/9 | 9/9 |
| 90 × 90 m | 100% | 9/9 | 1/9 | 9/9 |
| 116 × 102 m | 100% | 9/9 | 1/9 | 8/9 |

因此，这组 20/30 m XFeat 漏配并非由底图范围不够导致；加大到完全覆盖后仍全拒。原因尚需把影像与底图之间的成像比例差、特征分布等因素分别验证。另一方面，将重复地貌反例拆为**两个已知独立窗口**再分别匹配，三种方法都找到了两个相距 **119.2 m** 的候选，可以明确判为歧义。这个对照使用实验中已知的两处图块，并未完成自动搜索、对同一地点的重叠去重，或真实近似地貌验证。详情见 [area-check.json](area-check.json)。

## Blender 有真值回放

[合成短片](../examples/bc/blender-validation/camera-fixture.mp4) · [保留的坐标真值](../examples/bc/blender-validation/truth.json)。独立便携版 Blender 4.5.9 在后台渲染，不改变任何活动工程。用 2025 年 Botanical Beach 正射图（CC BY 4.0，[原始署名](../examples/bc/README.md#botanical-beach两次真实无人机测绘)）作为平面纹理，同一底图给匹配器。按 20/30/45 m 各生成 3 个不同位置、角度及亮度的抽样帧，最后一帧故意没有地面纹理。用解码后的 MP4 而非 PNG 完成对照；相机和控制点真值不进入匹配。

现有 Sync Lite 的端到端检查：明确支持 **9/10** 帧；最后一帧为 `no_match` 且无选点会话。在 9 个已支持帧各取一个已知地面点，经实际 API 校验和经纬度导出后的最大模拟差约 **0.08 m**。这些小误差来自平面、同源纹理和已知真值，**不是实飞精度**。没有真实 20–45 m BC 短录像与独立测量的地面控制点，不能给低空实地定位承诺。

Guide 的三维视觉实验另用 [Morice River 固定相机八字及直飞片](../examples/bc/GUIDE-RIGID.md)。每秒从 24 fps MP4 抽一帧用 LightGlue-SIFT 和 OpenCV PnP 解算；在 `/guide` 可查看全段实际观测、参考轨迹及 CSV。`lab.rigid_video_check` 从实际 MP4 另行检查画面朝向与平移，不使用 Blender 位置或 LightGlue 输出。此处仅为已知地图范围的同源仿真，未替换二维默认匹配器。

[实拍验证准备](REAL-VALIDATION.md)包含现有地图包预检、待收集材料、案例清单模板和独立评分流程。BC 案例仍缺可独立评分的参考轨迹和对应原片。

[UAV‑VisLoc v3 实飞定位](UAV-VISLOC.md)另测公开数据的 174 张实拍图：多尺度 SIFT 在两个航次的结果，以及航次 18 的 RaCo‑ALIKED + LightGlue 对照。在已知航区内搜索底图，冻结逐帧估计后再用发布方坐标评分。不做惯导融合，不改桌面匹配器，也不替代 BC 的独立实拍验收。

[Leaving the City 专区](ltc/README.md)集中存放代码、成果和[技术说明](ltc/TECHNICAL.md)。[森林上空定位](ltc/LTC-FOREST.md)对比纯视觉、匀速外推与加 IMU 的离线轨迹；[夏、秋两段独立林区续测](ltc/LTC-FOREST-MORE.md)沿用相同的模型和融合配置。

[Leaving the City 郊区、市区和水域](ltc/LTC-TERRAINS.md)把同一套方法用在低密度居民区、连续建成区和有可见岸线的河道。

[LTC 水域岸线与稳健融合](ltc/LTC-WATER-LANDMARK.md)在同一随机水域段比较岸线粗筛、稳健融合及两者组合；与冻结基线分开评分。

[LTC PnP 内点门槛对照](ltc/LTC-PNP.md)在相同航段上比较 20 与 10 个内点，区分新增定位和新增大误差。

[LTC 视觉＋IMU 演示视频与评分](ltc/demo/LTC-REPLAY.md)按森林、郊区、市区、水域各出一段 1920 × 1080 回放。四段使用稳健融合、连续 IMU 和导航健康指标；纯 IMU 推算用紫色虚线。森林、郊区、市区保留原视觉结果，仅水域采用方案 A 岸线筛选（首选候选）。

## 复现

在项目根目录使用已有 `desktop-venv`。本工作站已准备实验依赖；另一台电脑初次需要 CPU PyTorch 2.8.0（Windows 可先从官方 CPU 索引下载 wheel 再从 PyPI 装依赖）、Kornia 0.8.1、tqdm 4.67.1，以及[桌面依赖](../requirements.txt)。这些较重的依赖不是运行现有 TrailFix 的要求。

```powershell
$py = Join-Path $env:LOCALAPPDATA 'TrailFix\desktop-venv\Scripts\python.exe'
$lab = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-matcher-ab'
$models = Join-Path $lab 'upstreams'
# 出发前联网：需要新输出目录；site 可选 quadra、botanical 或 morice。
& $py -X utf8 -B -m lab.bc_pack download morice (Join-Path $lab 'new-morice-package')
& $py -X utf8 -B -m lab.upstreams $models
# 断网后也可以运行：
& $py -X utf8 -B -m lab.bc_pack check examples/bc/downloaded/morice
& $py -X utf8 -B -m lab.benchmark --cache $models --sim examples/bc/blender-validation --out (Join-Path $lab 'repeat-ab.json')
& $py -X utf8 -B -m lab.area_check --cache $models --sim examples/bc/blender-validation --out (Join-Path $lab 'repeat-area-check.json')
& $py -X utf8 -B -m lab.replay_check
```

要重新渲染，先用 `python -m lab.sim_assets prepare <新目录>` 准备纹理，再在独立 `blender --background --factory-startup --python lab/blender_scene.py -- <目录>` 运行，最后 `python -m lab.sim_assets encode <目录>` 生成 MP4。不需要安装或启动 Blender Add-on，不加载活动工程。
