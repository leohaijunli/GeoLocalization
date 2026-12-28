# RC7 相邻帧定位实验

开发基线仍为 [RC6 闭环导航](RC6_navigation_baseline.md)。RC7 v1 仅用于离线对照。岸线搜索和岸线修正始终关闭。低纹理连通区域占比是水面占比的估计值，其他低纹理场景也可能误触发。

| 组别 | 触发条件 | 更新方式 |
|---|---|---|
| A | 估计水面占比大于 60% | 双帧共享平移修正 |
| B | 无单一位姿，或内点少于 50，或内点凸包覆盖率低于 25% | 双帧共享平移修正 |
| C | 同时满足 A、B | 双帧共享平移修正 |
| D | 同时满足 A、B | 两个时刻按时间顺序更新 15 维误差状态，帧间传播 IMU 与协方差，按可观测性筛选更新方向 |

## 配对和回退

使用上一张与当前一张查询图，每张独立匹配地图，时间间隔不超过 1.1 秒。两帧保持各自的相机投影。启动期和已有窗口更新受保护。对地图匹配按 5 m 网格去重，优先保留当前帧的观测，每帧至少保留 4 个不同地图单元。新增单元表示额外地图支撑，不能保证这些匹配都是正确内点。

从前一帧视觉更新前保存的快照计算替代解。A–C 固定预测的相对运动，估计共同平移。D 使用现有 MapWindow 的前向消元，按 IMU 样本传播状态及噪声，保留白化后奇异值大于 1 的方向。D 没有独立的非线性预积分因子图，不能单独归因于预积分。验证包括两帧重投影残差改善、状态修正幅度和相对当前预测的 5 m 水平跳变限制。通过后仅提交一次窗口更新，清除配对缓存。失败沿用 RC6 单帧路径。所有在线判断均不读取真值。

## 复现

在项目根目录的 PowerShell 中运行。第一条重放 RC6 并验证每帧误差。第二条按水域、森林、郊区分别执行四组。可以追加 `--case water_long_31s --mode D` 单独运行。每个场景会独立输出，完成的同配置同代码结果可复用。

```powershell
$cache = "$HOME/AppData/Local/Temp/opencode/trailfix-ltc"
.venv/Scripts/python.exe -u -m experiments.rc7_cache $cache
.venv/Scripts/python.exe -u -m experiments.rc7 $cache
.venv/Scripts/python.exe -m experiments.check_rc6 --candidate runs/real/rc7_v1/D
```

结果在 `runs/real/rc7_v1/<组别>/<场景>.json`，逐帧记录位于 `jobs[].visual.pair_audit`。以 `reason=applied` 统计实际采用次数。汇总表为 `scores.csv`。复用特征及匹配缓存，时间指标不代表实时性能。对照以相同 96 帧的融合水平误差为准，水域 RMSE 必须严格下降，三个场景均须保留全部输出且最大水平偏差不得上升。

## 三帧对照与底图实验

D3 在 D 的基础上使用过去两帧和当前帧，间隔各不超过 1.1 s。每个地图单元只保留最新一次匹配。成功后清空历史，不使用未来帧。三帧结果保存在 `runs/real/rc7_v1/D3`。

底图实验单独从 RC6 开始，每个查询帧只增补一个参考视图。按描述子互为最近邻和单应几何支持对首次搜索计划内的候选排序，取第一名对应的瓦片和旋转。保持原瓦片集合、相机标定、DSM、时间戳、视觉模型与融合参数。额外视图通过同一套地理变换、单瓦片 PnP 和跨瓦片匹配点合并流程。后续搜索范围可能因各自的滤波状态不同而变化。

| 模式 | 裁切中心 | 边长 | 输入 |
|---|---|---:|---:|
| RC6 | 原网格 | 550 m | 640 px |
| shift | 沿两轴分别朝地图内部平移 688 个底图像素 | 550 m | 640 px |
| zoom | 原瓦片中心 | 412.4 m | 640 px |

当前底图像素间距为 0.2 m，平移距离为每轴 137.6 m。位于地图边缘时限制裁切范围，避免越界。新增视图数据记录在 `jobs[].visual.extra_view`，裁切框为左上角列、行及边长，单位为底图像素。评估目录为 `runs/real/rc7_tiles/<模式>`。运行命令如下，默认场景为水域，已存在的输出不会覆盖。

```powershell
.venv/Scripts/python.exe -u -m experiments.rc7_triplet $cache --length 3
.venv/Scripts/python.exe -u -m experiments.rc7_tiles $cache shift
.venv/Scripts/python.exe -u -m experiments.rc7_tiles $cache zoom
.venv/Scripts/python.exe -u -m experiments.rc7_tiles $cache shift --case forest_long_31s
.venv/Scripts/python.exe -u -m experiments.rc7_tiles $cache shift --case suburb_long_31s
.venv/Scripts/python.exe -m experiments.check_rc6 --candidate runs/real/rc7_tiles/shift
```

## 平移方案与 RC6 实测对照

以下为相同三个 31 秒片段、每段 32 帧的融合水平误差，单位为米。三段全部输出，平移方案通过 RC6 的最大偏差与水域 RMSE 检查。郊区 RMSE 有所上升。

| 场景 | RC6 RMSE | 平移 RMSE | RC6 最大偏差 | 平移最大偏差 |
|---|---:|---:|---:|---:|
| 水域 | 6.60 | 4.34 | 12.37 | 7.49 |
| 森林 | 5.45 | 5.23 | 13.83 | 13.39 |
| 郊区 | 2.64 | 2.87 | 6.14 | 6.14 |
| 全部 96 帧 | 5.17 | 4.26 | 13.83 | 13.39 |

朝内平移依据参考瓦片中心和整幅正射影像中心的相对位置确定，与飞行方向无关。瓦片在左半部则向右，在右半部则向左。在上半部则向下，在下半部则向上。恰好居中时当前实现选左或上。水域片段向东北 14 帧、东南 13 帧、西北 5 帧。新旧瓦片重叠约 56.2%。只有一个平移比例经过实测，方向频次不能用于推断哪一方向最优。

水域的同中心缩小方案 RMSE 为 6.97 m，最大偏差 13.37 m，未通过检查。平移方案中，仍有 4 帧的原始单一视觉位姿误差超过 25 m 且该帧更新状态为 accepted。不能把融合误差改善解释为已消除原始视觉异常。下一步应在独立水域片段上做单轴、斜向和不同幅度的对照，并验证按低纹理占比触发是否能保留郊区表现。
