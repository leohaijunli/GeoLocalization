# GeoFusion RC6 数据集解耦设计

目标是在 LTC 上冻结算法，在 Båtvik 上验证迁移能力。保留 experiments.geofusion 和 configs/geofusion.json 原样作为 RC5 回归基线。RC6 首个入口为 experiments.rc6，复用现有地图分块、特征网络、候选筛选和 PnP。单帧结果不得标成完整融合导航。

## 数据流和接口

1. trailfix/datasets 提供统一航段对象。LTC 从已有缓存加载，Båtvik 直接读取官方分号 CSV 与图像文件。图像时间统一为整数微秒，帧号只在单次飞行内有效。灰度图和标定分辨率必须一致。
2. 地图按数据集声明 CRS，LTC 为 EPSG:25832，Båtvik 为 EPSG:3067。分别读取正射和高程栅格的仿射变换，允许不同分辨率。Båtvik 使用预先指定的地图窗口，严禁逐帧用 GPS 裁图。DEM 与 DSM 分开标记，DEM 不含树冠高度。
3. 相机到机体旋转 R_bc 按曝光时间查询。LTC 使用固定外参。Båtvik 按 MIT 读取代码的编码器方向和相机轴变换计算，偏航取负，跨 ±180° 先解缠再插值。不能由参考导航姿态倒推外参。
4. 单帧定位器只接收图像、相机标定、参考地图及冻结配置。先保存预测，再由独立评分入口读取参考位置。Båtvik 参考来自 AHRS3，非 RTK，未校正天线与相机杆臂时只报告水平位置差，不能认作严格三维相机召回或机体导航精度。
5. 完整融合后续接口必须区分惯性参考刚体。MIT 读取器的 gyro 和 acc 位于 gimbal/realtime_data_custom.csv。只有核实轴向、时间延迟、杆臂及噪声后才能接入现有滤波器。若采用云台 IMU，需标定相机相对该 IMU 的外参，不能再叠加云台相对机体的旋转。若获得机体 IMU，历史帧到当前帧须分别取各自的 R_bc，延时更新用曝光时外参。当前不启用 Båtvik 融合。

## 验证约束

按航次和月份单列。固定权重、搜索策略、内点门限及地理范围，记录地图和配置指纹。真实数据测试前检查图像时间抖动、姿态轴向、无效高程、地图覆盖及 GPS 偏差。不得使用 Båtvik 结果反调参数再报告零样本性能。

数据来源见 [资源表](../research/datasets.md) 和 [MIT 数据格式与标定](https://github.com/mit-acl/Batvik-seasonal-dataset-loader)。下载脚本仅获取资源，飞行数据需要先解压。

## 运行与复核

在仓库根目录的 Python 环境执行。以下 PowerShell 示例中，`$flight` 指解压后含 camera、gimbal、mavlink 的单次飞行目录，`$maps` 指地图目录，`$models` 指已有 RC5 模型目录。提前将 `$west, $south, $east, $north` 设为固定窗口的四个整数米坐标。窗口须对齐像素、覆盖至少一个模型地图块并位于两张地图内。首次运行建议只取一帧。

```powershell
python -m experiments.rc6 ltc "$HOME/AppData/Local/Temp/opencode/trailfix-ltc/forest02"
$inputs = @('batvik', $flight, '--ortho', "$maps/K4224H.jp2", '--dem', "$maps/K4224H.tif", '--bounds', $west, $south, $east, $north)
python -m experiments.rc6 @inputs
python -m experiments.rc6 @inputs --models $models --device cuda --limit 1 --out batvik_trial.json
python -m experiments.rc6 batvik $flight --score batvik_trial.json
python -m unittest discover -s tests -p test_rc6.py
```

不指定模型时仅检查数据，不执行神经网络。使用 `--start`、`--stride`、`--limit` 选择帧序号，步长以帧计。评分要求原始时间清单哈希一致，参考范围外拒绝外推。RMSE、P95 仅统计有解帧，within10_all 的分母为全部查询。合成测试使用空纹理图测试无解路径，不代表实飞精度。
