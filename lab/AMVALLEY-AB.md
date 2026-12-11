# AMvalley01 无 LiDAR 对照：数据准备

本页记录数据预检，不是「仅图像」与「图像＋IMU」的精度报告。现有 [AMvalley 回放](../demo/AMVALLEY01.md)用了参考侧 LiDAR，其误差不能作为本对照结果。

## 原始数据

- 从 [MARS-LVIG 更新后的发布目录](https://drive.google.com/drive/folders/1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas)获取 [AMvalley01.bag](https://drive.google.com/file/d/1NTecR3tb2-NYZDPH_p94bFy3lYmsQ53b/view)。包索引包含 12,011 张相机图、480,421 条机身 IMU 和 6,005 条 RTK 位置消息。
- [`amvalley_ros1.py`](amvalley_ros1.py)只解码原始 JPEG 和 `/dji_osdk_ros/imu` 的角速度、加速度。不导出 IMU 消息内的飞控融合姿态，不把 LiDAR 内置 IMU 当作机身 IMU，也不提取 RTK 或无人机 GPS。2 秒试取已核实 20 张原始图和 801 条机身 IMU 消息；两者均有 ROS 消息头时间，但这不等同于验证了曝光与 IMU 的精确同步。
- [UAVScenes 固定发布版本](https://huggingface.co/datasets/sijieaaa/UAVScenes/tree/04a224fd14b0b8fdfd2633e68f20471b85c611a5)中的 `interval5_CAM_LIDAR/interval5_AMvalley01/rtk_positions_raw.csv` 是可封存的评分输入，含时间和 UTM `Easting/Northing`。它没有逐点 RTK 解状态；如需筛选固定解，应在评分阶段另读原包的 `/dji_osdk_ros/rtk_info_position`，不要假定所有样本都是固定解。

```powershell
python -m pip install rosbags==0.11.0
python -m lab.amvalley_ros1 AMvalley01 --window 72 74 --out <新输出目录>
```

`--window` 使用距原包起始的秒数，`--bag` 可指定本地原包。缺省只取相应字节范围，不下载整包；同一块中可能携带其他话题的字节，但不会把它们解码或交给定位器。更长的取样曾触发 Google Drive 下载配额，尚未提取出完整的直飞和转弯窗口。

## 参考图与航区

公开 [AMvalley 航线 KML](https://drive.google.com/file/d/1o1A0Z6SoE42k053DsVX-X63TmhTrkCik/view) 的包围框中心是 `39.94584, 44.89597`，可在 [Google Maps 卫星图](https://www.google.com/maps/@?api=1&map_action=map&center=39.94584%2C44.89597&zoom=17&basemap=satellite) 浏览。此视图的影像署名包含 Airbus 和 Maxar，但没有核实具体影像的拍摄日期或原生分辨率。Google Maps 只作人工查看；[Map Tiles API 政策](https://developers.google.com/maps/documentation/tile/policies)不允许将瓦片用于图像分析或离线用途，目前没有拿到授权的影像文件用于此项对照。

已经核实同一地区的 [2022-07-20 Sentinel‑2 L2A 真彩影像](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_38TMK_20220720_0_L2A)。原生 10 米像元、`EPSG:32638`；按 KML 航点加 250 米边距裁出 132 × 95 像素，裁区内影像均有效。影像覆盖和像元尺寸不等于定位精度，这份图只够做区域级预检，不作为亚米级对照的底图。现有跨航次参考 JPEG 本身也不是正射图。原始资料用途与许可见 [发布页](https://mars.hku.hk/dataset.html)；卫星影像署名为 *Contains modified Copernicus Sentinel data 2022*。

**公开高分辨率正射图尚未核实。** 按航区和边距查询 OpenAerialMap 目录未返回影像；亚美尼亚国家地理门户的公开正射入口标注为 Yerevan，未核实这片山谷的离线下载与授权；查到覆盖该区的 CNES SPOT‑5 档案条目为未做几何校正的 `L1A`，不是可直接使用的正射产品。另检查了 [MARS-LVIG 的 AMvalley 重建包](https://drive.google.com/file/d/1I7rMJf2ueODKIIOwmmPbD0lISEu8Vdnp/view)的成员清单，无 `.tif`/`.tiff` 正射图；发布的 AMvalley02 航拍 JPEG 仍可作为自行重建的输入。

**匹配预检结果：0/20。** 用上面的 2 秒原包片段对原生裁图逐帧试跑。桌面导入先因裁图短边不到 200 像素而拒绝；实验中直接调用现有 `trailfix.matching.match_frame`，不改匹配阈值，20 张也全部返回 `no_match`。把查询帧缩到 16–64 像素宽单独检查尺度后，SIFT 比值筛选仍找不到对应点。这只是现有匹配器在单个短片段上的预检，不是对其他算法或转弯段的结论。没有可用于初始化的全局视觉位置，因此没有运行融合或给出 RTK 误差。Google 卫星图未参加匹配测试，不能作实测对照。

**纯 RGB 正对照：3/3。** 同一原包片段取首、中、末三帧（相机时标 `1658228308.061280452`、`1658228309.060860020`、`1658228309.960097450`），用同一个匹配器对 AMvalley02 的 Anchor A 原始 JPEG 做二维配准，分别得到 842、811、832 个单应性内点。这里只确认视觉对应关系，不使用点云、IMU 或 RTK，不输出全局位置，也不代表 Google 卫星影像能达到同样结果。

**跨航次稀疏检索：18/18 有几何一致候选。** 从 AMvalley01 的 2,260 张公开关键帧中每隔 140 张抽取一张并补入末帧；AMvalley02 的 1,266 张关键帧每隔 22 张抽取一张并补入末帧，作为 59 张参考图。用 [`amvalley_rgb_check.py`](amvalley_rgb_check.py) 逐张检索，最佳候选有 136–787 个内点；只读取 JPEG，不按行程时间、IMU 或 RTK 指定参考帧。这不是逐帧覆盖率、位置解算或精度结果。

**AMvalley01 照片也可以用于建图**，如果目标是回顾这一次飞行的相对轨迹。若要用同一航次检验地图定位，先按不相邻的时间段划出建图与测试图像，建图时完全留出待测帧；这仍是同航次对照，不是 AMvalley01 全程的独立验证。用 AMvalley02 建参考地图，可以让 AMvalley01 的全部待测照片保持独立。纯照片重建所得的相对坐标需要独立地面控制点等来源才能转换为全球坐标。

## OpenStreetMap 道路和河流

以公开航线 KML 加边距确定的 [OSM 裁区](https://api.openstreetmap.org/api/0.6/map?bbox=44.88820,39.94159,44.90367,39.95016) 返回 9 条道路或小径 `way`、1 条 Vedi 河 `way`，按共用节点计算有 4 个三岔或以上的节点落在裁区内。`way` 是数据对象，不一定是一条完整的道路。地图数据来自 [OpenStreetMap contributors，ODbL](https://www.openstreetmap.org/copyright)，不使用 Google 瓦片或截图。

**该区 OSM 绝对平面精度未知。** 要测底图本身，需用独立测量的路口、桥位或可明确对应的河道断面，逐点、逐类报告水平偏差。匹配后曲线到 OSM 的拟合残差只代表形状一致性，不能当作绝对坐标误差；无人机 RTK 轨迹也不是这些地物的测量真值。

**三帧形状预检：道路＋河流有 2/3 帧通过单候选区检查，另 1 帧有歧义。** 对相同 2 秒片段的首、中、末帧，只在图像中手绘可辨认的道路和河道中心线，然后在 KML 确定的整个裁区搜索平面平移、旋转和尺度。不使用 RTK 指定位置，不人工配对图像和地图点。仅河流的 3 帧均有歧义，仅道路也是 2 帧通过、1 帧有歧义，尚未观察到两类合用提高通过率。合用时各类曲线的最佳拟合 RMS 为 2.1–3.1 米；未通过的一帧有一个约 288 米外的近似候选。三个画面几乎同一视角，结果不是全程覆盖、自动地物提取或无人机位置精度，也没有运行 IMU 融合或 RTK 评分。

使用 [手绘线条](amvalley-osm-traces.json)及 [离线检查脚本](amvalley_osm_check.py)复现（实验额外依赖 SciPy）。本次 OSM 快照取自 2026-12-11，SHA-256 `5e44bcbdf87ea5cca9b4a9e59953f36ebf029e4d31912e8d648376acda5ce887`；实时下载内容可能变化。

```powershell
python -m lab.amvalley_osm_check --osm <裁区.osm> --annotations lab/amvalley-osm-traces.json --camera <原包片段相机目录> --out <新结果.json>
```

## 正式对照的放行条件

1. 固定来自独立航次或独立数据源的同一套参考图和三维地标，不用测试航次 AMvalley01 的图像建图；不使用 LiDAR、RTK 或已用 RTK 初始化的成品位姿来给参照赋坐标。用独立地面控制点或可核验的地理参考取得尺度和坐标，记录来源、覆盖、精度和许可。
2. 按计划航点和非 RTK 信息确认直飞、转弯窗口，核对机身 IMU 到相机标定与时间差。两组用相同原始帧、参考、匹配配置和采样时刻；分别标记视觉观测、惯性续航与无有效位置，不能把惯性外推数当作新的视觉匹配。
3. 冻结估计轨迹后才打开 AMvalley01 RTK 做同一时刻的水平评分，不做事后平移、尺度修正或补帧。在每类航段分别报告匹配掉点数、输出掉点数、最长中断、共同有效帧水平 RMS/P95、各自覆盖率，以及仅惯性续航时的误差。评分要注明 RTK 天线与相机中心的偏移是否校正。
