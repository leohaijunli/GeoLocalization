# Leaving the City：飞行、设备、地图与算法说明

这里的实验是用真实飞行数据做**离线定位回放**。实际采集设备和数据集规模来自 [LTC 论文（ECCV 2026，§3–4）](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/10923.pdf)及[补充材料（附录 A–C）](https://media.springernature.com/original/springer-static/esm/chp%3A10.1007%2F978-3-032-37261-1_7/MediaObjects/700427_1_En_7_MOESM1_ESM.pdf)；表中飞行参数和定位误差只代表[本仓库的四段回放](demo/LTC-REPLAY.md)。RTK/INS 参考不进入本仓库的视觉匹配、融合或健康判断。

## 1. 飞行高度与速度

每段约 13 秒，表为同一批 **14 个约 1 Hz 相机时刻的中位数 [最小–最大]**，不是 15.5 秒成片的播放时钟，也不是整趟航次的包线。

| 回放航段 | INS 海拔（MSL，m） | 高于 DSM 表面（m） | 水平地速（m/s） | 地速中位（km/h） |
| --- | ---: | ---: | ---: | ---: |
| 森林 `forest02` | 1,230.3 [1,228.8–1,236.4] | 496.4 [490.9–547.5] | 40.92 [40.43–41.52] | 147.3 |
| 郊区 `suburb01` | 679.4 [679.0–679.9] | 323.0 [309.4–343.5] | 40.92 [40.83–41.32] | 147.3 |
| 市区 `urban01` | 623.2 [616.0–633.2] | 394.5 [372.1–411.5] | 40.84 [39.96–41.10] | 147.0 |
| 水域 `random-water01` | 464.2 [462.1–474.5] | 416.5 [414.5–426.9] | 41.45 [40.18–42.67] | 149.2 |

- **海拔（MSL）**用发布方 `ins.csv` 的 `altitude`；**水平地速**在相机时刻插值北向和东向速度再取模，不是空速或发动机巡航标称值。[SBG 日志定义](https://developer.sbg-systems.com/sbgECom/5.2/struct___sbg_e_com_log_ekf_nav.html)区分了 MSL、椭球高与 NED 速度。
- **相对地表高度**先用 `altitude + undulation` 恢复椭球高，再用 [BKG GCG2016](https://cdn.proj.org/de_bkg_README.txt) 转到 DHHN2016，在 INS 水平位置双线性取样 DSM 后相减。它是**高于 2025 年模型表面**的估计，树冠和屋顶计入表面；不是激光测距，也不是裸地 AGL。小数位用于复核，不代表测量精度。
- [逐帧高度、速度与源文件指纹](results/ltc-flight-overview.json)由 [`ltc_flight_overview.py`](ltc_flight_overview.py) 生成。下载 [PROJ 的 GCG2016 网格](https://cdn.proj.org/de_bkg_gcg2016.tif)，在仓库根目录运行；缓存需包含四案原 `map.json`、`dsm.tif` 和已核验的 `ins-slice.csv`：

  ```powershell
  python -m lab.ltc.ltc_flight_overview --cache <LTC缓存> --geoid-grid <de_bkg_gcg2016.tif> --out <新JSON路径>
  ```

## 2. 匹配地图来源与精度

| 数据层 | 本实验实际输入 | 发布方标称与限制 |
| --- | --- | --- |
| [Geobasis NRW DOP10 正射影像](https://www.bezreg-koeln.nrw.de/geobasis-nrw/produkte-und-dienste/luftbild-und-satellitenbildinformationen/aktuelle-luftbild-und-0) | [2023 年历史 JP2](https://www.opengeodata.nrw.de/produkte/geobasis/lusat/hist/hist_dop/hist_dop_jp2_f10/hist_dop_2023/epsg_25832/)。源 GSD **0.10 m/px**，裁切、面积平均并转灰度后为 **0.20 m/px**。森林底图拍于 **2023-05-31**，其余三段为 **2023-03-02**。 | 官方典型平面位置精度 **2–3 个源像素（约 ±0.2–0.3 m）**；未用独立控制点逐块验收本实验的裁区。 |
| [Geobasis NRW bDOM50 表面模型](https://www.bezreg-koeln.nrw.de/geobasis-nrw/produkte-und-dienste/hoehenmodelle/digitale-oberflaechenmodelle/bildbasiertes) | [标记为 2025 年的摄影测量点云](https://www.opengeodata.nrw.de/produkte/geobasis/hm/bdom50_las/bdom50_las/)，在 **0.50 m** 网格内取平均，无数据不填补。水平 ETRS89/UTM 32N（EPSG:25832），高程 DHHN2016（EPSG:7837）。 | 官方标称平面和高程均 **±0.5 m**；含植被和建筑，不是 DTM，也不是机载 LiDAR。水面、树冠和跨年地物变化会影响匹配与高程。 |

**分辨率、地图绝对误差、端到端定位误差是三件事。** 四段定位对 RTK/INS 的水平 RMSE 分别为森林 **5.82 m**、郊区 **2.91 m**、市区 **2.28 m**、水域 **18.86 m**（[逐帧评分](demo/LTC-REPLAY.md#cases-and-frozen-results)）。这些误差还受相机姿态和标定、地物重复、跨季节变化及惯性外推影响，不能由地图 GSD 推出。建图见 [`ltc_forest_map.py`](ltc_forest_map.py)，固定瓦片和日期见 [`ltc_forest_cases.py`](ltc_forest_cases.py)。

## 3. IMU 与摄像头性能

| 部件 | LTC 发布方实装／采集设置 | 本实验的用法 |
| --- | --- | --- |
| 相机与镜头 | **Teledyne FLIR Blackfly S BFS-U3-17S7M**，Sony **IMX425** CMOS 单色全局快门，**1600×1100、50 Hz** 硬件触发。Schneider-Kreuznach **Xenon-Opal 2.8/12-0905，12 mm**。该相机[厂家规格](https://softwareservices.flir.com/BFS-U3-17S7/latest/Model/spec.html)最高 **196 fps**，不是数据采集帧率。 | 50 Hz 原片每 50 帧抽一张用于定位。四段发布标定的焦距约 `fx=1320.0–1320.6 px`、`fy=1319.1–1319.4 px`，使用逐航次内参与畸变。 |
| IMU / INS | **SBG Systems Ellipse2-D（4A3-B1-B1VB）**，三轴加速度和三轴角速度 **200 Hz**；双天线 RTK-GNSS 原始更新 **5 Hz**，机载 EKF 融合参考输出 **200 Hz**。 | 算法读取原始六轴 IMU 和相机–机身外参；`ins.csv` 是独立于算法输入的**评分参考**。四段 `imu_noise.json` 的加计噪声密度约 **6.44×10⁻⁴ m/s²/√Hz**，陀螺约 **8.34×10⁻⁵ rad/s/√Hz**；发布方用 24 小时静止记录做 Allan 方差估算。这不是漂移保证。 |
| 同步和辅助设备 | GNSS 共时钟；Arduino Nano 33 IoT 每四个 INS 脉冲触发一次相机和气压计。论文报告 **99% 以上图像达到亚毫秒同步**。载荷另有 Bosch BMP390、磁力计及 Teltonika RUT955 蜂窝链路。 | 当前定位不融合气压、磁力计或 RTK 数据。健康指标里的水平模型不确定度不能当作实测定位误差。 |

发布方用 Kalibr 做内外参初标，再按航次细化；见补充材料 **A.2–A.3** 及[发布的标定和数据结构](https://github.com/hlzmnhnry/pygeon/blob/main/data/README.md)。论文表 3 的 VGT–INS 相机位姿差中位约 **1.6–2.3 m（3D）**，并不意味着所有机载参考、高程或本项目定位都有厘米级精度。

## 4. 数据集采集平台

LTC 使用**人工驾驶的 Vervoost FV-3F “Dolphin” 超轻型固定翼研究飞机**，不是多旋翼无人机。发布方给出翼展 **9.36 m**、爬升率 **5.5 m/s**、最高巡航速度约 **260 km/h**；这些是平台规格，不是上表的实测速度。相机与 INS 安装在机翼下的减振载荷上，双 GNSS 天线装在右翼，Intel NUC 9 Pro 与 ROS 负责采集。

[数据集发布页](https://hlzmnhnry.github.io/publications/ltc)记录了德国西部 **6 个航次**（2022-02 至 2024-01）、约 **1,379 km**、**165 万**帧，覆盖冬、夏、秋；两条重复航线约 **125 km** 和 **335 km**。论文 §3.1 报告巡航通常 **300–500 m AGL**，个别段到约 **800 m**，不能直接外推到低空小型无人机。

## 5. 算法流程、来源与代码

**数据与标定 → 固定地图窗口匹配 → DSM 抬升与 PnP 验证 → 视觉/IMU 稳健融合 → 冻结后 RTK 评分 → 回放。**

| 环节 | 实现和算法来源 | 代码 |
| --- | --- | --- |
| 输入准备 | 按冻结航段取原始图像及因果 IMU 切片，验证来源、时间与指纹。地类标签用于选段而非在线定位。 | [`ltc_forest_inputs.py`](ltc_forest_inputs.py)、[`ltc_scene_selection.py`](ltc_scene_selection.py)、[`ltc_forest_map.py`](ltc_forest_map.py) |
| 图像匹配 | 本地已知搜索区，550 m 窗口、最大 275 m 步长，尝试四个正交旋转。采用 [RaCo](https://arxiv.org/abs/2602.15755) 关键点、[ALIKED](https://doi.org/10.1109/TIM.2023.3271000) 描述子和 [LightGlue](https://github.com/cvg/LightGlue) 匹配；用 Kornia 的 [RaCo‑ALIKED](https://huggingface.co/kornia/raco-aliked) 与 [LightGlue](https://huggingface.co/kornia/lightglue) 固定 ONNX 权重，模型哈希在代码中。 | [`ltc_forest_vision.py`](ltc_forest_vision.py) 的 `Matcher`、`reference_grid`、`visual_row` |
| 几何与水域验真 | 正射匹配点加 DSM 高度成为 3D 点，使用 [OpenCV AP3P/RANSAC 和 LM 精修](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)。20 个内点与 30% 内点率、覆盖与重投影门槛过滤不良候选。水域另用本项目方案 A 的水陆／岸线代理验证首选候选，**不自动识别地形，也没有显式桥梁或道路匹配**。 | [`ltc_forest_vision.py`](ltc_forest_vision.py) 的 `solve_pose`、[`ltc_landmark_vision.py`](ltc_landmark_vision.py)；[方案 A](LTC-WATER-LANDMARK.md) |
| 稳健融合与失配回退 | 本项目的松耦合 15 维误差状态滤波，区别于直接追踪原始像素的紧耦合 VIO。IMU 因果积分；视觉弱观测放大协方差，使用 [Huber 稳健权重](https://doi.org/10.1214/aoms/1177703732)和短窗速度重拟合。初始化且 IMU 数据有效时，视觉失效后继续输出，超过 **5.01 s** 只标「不可靠」不截断。误差状态方法可参见 [Solà](https://arxiv.org/abs/1711.02508)；实现并非移植该论文代码。 | [`ltc_forest_fusion.py`](ltc_forest_fusion.py) 的 `Filter`；[`ltc_fusion_robust.py`](ltc_fusion_robust.py) 的 `replay`、`navigation_health` |
| 事后评分和可视化 | 冻结轨迹，再使用发布方 INS/RTK，在同一时刻计算水平误差；视频紫色表示纯 IMU，不把模型不确定度显示成 RTK 实测误差。 | [`ltc_forest_score.py`](ltc_forest_score.py)、[`ltc_landmark_vision.py`](ltc_landmark_vision.py) 的 `score`、[`ltc_match_evidence.py`](ltc_match_evidence.py)、[`ltc_demo_video.py`](ltc_demo_video.py) |

## 6. 其他研究结果与可比性

**截至 2026-12-11，未核实到可独立量化对比的第三方 LTC 结果。** 按完整标题、LTC 与作者名检索，并核对论文 DOI 的 [OpenAlex](https://openalex.org/W7212258450) 和 [Semantic Scholar 引用索引](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1007/978-3-032-37261-1_7/citations?fields=title,year,authors,url)。这不是证明没有后续论文。下列是**LTC 作者对其他学者算法的公开基准测试**，不是第三方在本项目四段上的复测；不混入 VPAIR 或 UAVScenes 的数字。

**原论文表 6：**约 **3.3 万**张查询、六个航次；用相机地面足迹裁取参考正射图。`R5/5` 是同时满足 **三维平移 ≤5 m、旋转 ≤5°** 的召回率（%）；类别为主导地类，不区分本项目的“市区”和“郊区”。

| 原作者测试的匹配器 | 人工地表 | 农业区 | 森林／半自然 | 水域 | 总体 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT + LightGlue | 45.0 | 5.3 | 16.7 | 0.0 | 19.2 |
| SuperPoint + LightGlue | 52.5 | 7.5 | 22.7 | 3.3 | 24.3 |
| LoFTR | 32.2 | 9.3 | 18.7 | 10.0 | 18.8 |
| SE2-LoFTR | 66.1 | 9.4 | 33.3 | 20.0 | 34.4 |

### 本项目视觉前端按 5 m / 5° 重算

取已经冻结的 **RaCo‑ALIKED + LightGlue + DSM/PnP** 相机位姿，**不使用 IMU 融合结果**。参照发布方 [pygeon](https://github.com/hlzmnhnry/pygeon/blob/main/pygeon/datasets/vgl_iterator.py) 的约定，从最近时刻的 INS 位姿加相机外参得到参考相机；高度统一到 DHHN2016，旋转误差取相对旋转的角度。没有视觉解的帧也计入分母。采用发布方加载器原始 MSL 高度的敏感性检查不改变以下命中数。

| 航段 | 本项目有视觉解 | 本项目 `R5/5` | SE2-LoFTR 原论文对应地类（不同样本） |
| --- | ---: | ---: | ---: |
| 森林 `forest02` | 12/14 | **5/14（35.7%）** | 33.3%（森林／半自然） |
| 郊区 `suburb01` | 14/14 | **10/14（71.4%）** | 66.1%（人工地表） |
| 市区 `urban01` | 14/14 | **10/14（71.4%）** | 66.1%（人工地表） |
| 水域 `random-water01`，未启用岸线 | 3/14 | **0/14（0%）** | 20.0%（水域） |
| 同一水域，加入方案 A、仅首选候选 | 12/14 | **2/14（14.3%）** | 20.0%（水域） |

方向上，两边都显示人工地表更容易、自然地类更困难。本项目的 **52 个视觉解中有 51 个满足 5°**，多数未达标来自平移误差或无视觉解。水域方案 A 把视觉输出从 3 帧增到 12 帧，但只有 2 帧同时达标。这里的 **56 帧、四段固定区域**与原论文约 3.3 万帧、已知相机足迹裁图的协议不同；没有在这 56 帧上运行 SE2-LoFTR，因此不能判定谁更准，也不能用融合的 `14/14` 输出替代视觉召回。

[逐帧误差、命中与引用指纹](results/ltc-visual-recall.json) · [评估代码](ltc_visual_recall.py)。用§1 的同一缓存与网格，运行 `python -m lab.ltc.ltc_visual_recall --cache <LTC缓存> --geoid-grid <de_bkg_gcg2016.tif> --out <新JSON路径>`，无需重跑匹配。

### 其他指标

- **不同任务的对照。** 原论文表 7 的 **AnyLoc** 是图像检索，以 **25 m 内**为正例，总体 `Recall@1 = 19.2%`、`Recall@20 = 64.9%`，不是位姿精度。表 4 的 **VINS-Mono、ORB-SLAM、DROID-SLAM** 是长程 VO/VIO 实验；相机 **25 Hz**、VIO 的 IMU **200 Hz**，先做 SE(3)/Sim(3) 对齐，部分方法空中初始化使用真值。作者报告 VINS 的一秒平移 RPE 在几乎所有航次中位数低于 **1.5 m**，不能拿它与本项目未对齐的地图定位 RMSE 直接相比。
- 要判断是否值得换匹配器，先固定这 56 帧、底图窗口、DSM、PnP 门槛和评分参考，**只换 RaCo‑ALIKED + LightGlue／SE2-LoFTR**，比较视觉召回、误收和同一批硬件上的耗时；把岸线验真和 IMU 融合留作独立消融。
