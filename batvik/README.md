# RC8 在 Båtvik 上的跨季节评估

专用代码集中在此目录。数据位于项目根目录的 `runs/batvik`，由 `dataset.py` 读取。`rc8.py` 提供单帧和闭环入口。`trailfix/datasets/batvik.py` 保留旧接口导入，便于复用已冻结的 RC6 模块。

## 尺度消融

从项目根目录执行 `python -m batvik.scale`，再执行 `python -m batvik.report`。实验使用 `early_visual.json` 的原始窗口和帧号，固定 20 个内点门槛、原始模型、图像分辨率和 37.5% 平移比例。各档最大步长为边长的一半，实际位置均匀分布到两端。四档预测分别保存，报告只在四档齐全后写入 `runs/batvik/scale_v1/scores.json`。已有结果会校验输入后复用。

坐标自检命令为 `python -m batvik.coordinates`。该脚本在参考位置附近生成理想投影，核查坐标变换与求解器内部一致性，不参与预测。它不能证明真实内参、云台安装和地图配准正确。

## 与原论文的差异

参考 Thomas 等人的 [SOS-Match 原文](https://arxiv.org/pdf/2401.04791)，第 III 节和第 IV 节。论文以 SAM 生成区域，跨帧跟踪区域质心，利用多视图几何建立地标。不同航次的地标集合按 50 个对象分窗，步长 10 个对象，通过尺寸与成对距离筛选，并用 CLIPPER 做几何一致性关联。最后估计地图间相对刚体变换。论文实验在建图时使用了飞控 EKF 参考位姿，并根据地面覆盖重叠评估跨航次对应。其 F1 不能换算为本实验的水平定位误差。

建议把后续试验分开报告。

1. 在固定正射图上，用独立于测试真值的视觉惯性相对位姿跟踪多帧稳定区域。将质心之间的相对距离用于筛选候选瓦片，保留 RC8 原有 PnP 验证，统计无解率和误定位率。
2. 获取第二个季节的航段后复现跨航次关联，独立报告精确率、召回率与 F1。若通过飞控参考位姿建图，应显式标成有参考位姿的实验，不与无 GPS 冷启动合并。

入口为 `batvik.rc8`。使用冻结 RC8 Fast 配置、CPU 单线程、零服务延迟，按相机实际时间戳回放。预测不读 AHRS3。早春数据已存入本地 runs/batvik/Early Spring，未包含在版本库中。

## 真实数据预检

在项目根目录运行 `.venv/Scripts/python.exe -m batvik.rc8 inspect "runs/batvik/Early Spring"`。此步骤不需要地图、标定或 AHRS3，按相机时间表解码所有登记图像。下载来源为 [MIT SOS-Match](https://acl.mit.edu/SOS-Match/)。引用数据请按作者要求注明来源。

早春记录中相邻主机时间重复 74087 次。存在 bgcTimestamp [s] 时，按 16 位毫秒计时器展开设备时间，再以整段主机时间做一次离线仿射拟合。没有插值、复制或删除 IMU 样本。10 毫秒间隔按设备时钟检查，滤波使用对齐后的时间。时间偏移参数加在拟合后，仍需实测相机同步。整段拟合使用未来时钟记录，不属于实时同步结果。无设备时钟时要求主机时间严格递增。

已下载 K4224H 正射图（2024，JPEG2000）及 2 米 GeoTIFF，均为 EPSG:3067，边界为 350000 6660000 356000 6666000。数据来源为 National Land Survey of Finland，Orthophoto 与 Elevation model 2 m，交付日期 2026-12-27（芬兰订单日期），[CC BY 4.0](https://www.maanmittauslaitos.fi/en/opendata-licence-cc40)。测试中将正射图裁切并转为灰度。

## 独立视觉冷启动

早春测试按公开地名 Båtvik 选定 1650 米见方窗口。抽取 1040、2080、3120 三帧。每帧独立执行 RC8 视觉搜索，无位姿先验，无 IMU 融合，AHRS3 仅用于事后评分。相机位置与飞控参考位置之间的杆臂未补偿。此结果只验证跨数据集视觉匹配能力，不能代表闭环导航精度。复现时选择未使用过的输出文件名。

```powershell
$py = ".venv/Scripts/python.exe"
$flight = "runs/batvik/Early Spring"
$models = "$HOME/AppData/Local/Temp/opencode/trailfix-ltc"
& $py -m batvik.rc8 visual $flight --ortho runs/batvik/maps/K4224H.jp2 --dem runs/batvik/maps/K4224H.tif --bounds 352325 6663750 353975 6665400 --models $models --start 1040 --stride 1040 --limit 3 --out runs/batvik/early_visual.json
& $py -m batvik.rc8 score $flight --predictions runs/batvik/early_visual.json
```

## 输入

按 [MIT 官方读取器](https://github.com/mit-acl/Batvik-seasonal-dataset-loader) 的目录保留每个季节。需要 `camera/image_timestamps.csv` 和对应图像、`gimbal/realtime_data_custom.csv`，评分时才需 `mavlink/AHRS3.csv`。正射影像和 DEM 另行准备，均采用 EPSG:3067。使用北向上、方形像素的 RGB 正射图和米制 DEM。窗口按西南东北四个边界值指定，对齐像素且两边均至少 550 米。过小的窗口会限制平移。

只适用于 IMU 与相机刚性连接的记录。滤波器状态跟踪云台 IMU 中心。核实角速度与加速度轴向、比力符号、同步和相机标定后再运行。沿用现有 Båtvik 960×540 相机模型，同宽高比图像缩放，其他比例拒绝。若传感器装在机身或云台基座，需要时变外参，此入口不适用。

标定文件为 JSON。以下 null 必须替换为实测参数。T_ic 为 4×4 齐次矩阵，将相机光学坐标变换到云台 IMU 坐标，平移单位米。时间偏移加到 IMU 时间，单位微秒。噪声使用 SI 单位，角度使用弧度。

```json
{
  "frame": "gimbal_imu",
  "T_ic": null,
  "imu_to_camera_us": null,
  "noise": {
    "accelerometer_noise_density": null,
    "gyroscope_noise_density": null,
    "accelerometer_random_walk": null,
    "gyroscope_random_walk": null
  }
}
```

## PowerShell 操作

在项目根目录设置航段目录 $flight、正射图 $ortho、地形图 $dem、标定文件 $cal 和四个窗口坐标变量。以下示例只取前 32 帧检查连通性。正式测试去掉 --limit，并为每个航段使用不同输出文件。

```powershell
$py = ".venv/Scripts/python.exe"
$models = "$HOME/AppData/Local/Temp/opencode/trailfix-ltc"
$common = @($flight, "--ortho", $ortho, "--dem", $dem, "--bounds", $west, $south, $east, $north, "--limit", 32)
& $py -m batvik.rc8 check @common
& $py -m batvik.rc8 check @common --calibration $cal
& $py -m batvik.rc8 run @common --calibration $cal --models $models --out runs/batvik/pred.json
& $py -m batvik.rc8 score $flight --predictions runs/batvik/pred.json --out runs/batvik/score.json
```

首次检查无需标定，只报告时间覆盖、最大 IMU 间隔和图像尺寸。带标定检查会验证选段 IMU 覆盖和 RC8 的 10 ms 间隔上限。超限时不插值伪造高频 IMU。图像和 AHRS3 的时间须同源，评分不外推。

## 评估协议

在查看参考轨迹前统一预定地图范围、地图版本和抽样规则，六季独立冷启动，不按 AHRS3 裁图或挑选成功片段。记录每季全帧可用率、10 米以内占全部查询的比例、有效输出 RMSE、P95、最大偏差和匹配对数。无输出帧不能从成功率分母中删除。AHRS3 是非 RTK 参考，误差可能含时间抖动、天线与云台杆臂、DEM 与地表差异。不要与 LTC 绝对精度直接合并。
