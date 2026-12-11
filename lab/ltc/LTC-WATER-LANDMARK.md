# LTC 随机水域段：岸线验证与稳健融合

这是 `random-water01`（`2022-02-23-11-45-35`，`75100–75750`）的独立离线实验。沿用[随机地形抽样](LTC-TERRAINS.md)种子 `20261211` 选中的航段、固定底图区和全部 14 张 1 Hz 查询。冻结的 20 内点基线、[10 内点对照](LTC-PNP.md)与桌面匹配器均不改。[水域演示视频](demo/ltc-water-vision-imu.en.mp4)采用方案 A＋稳健融合（首选候选），并显示连续 IMU 与导航健康。RTK/INS 只用于事后评分，不参与窗口选择、位姿关联或健康状态。本航段不是独立盲测，也不是其他河段的精度保证。

## 方案 A：水体与岸线给已有候选验真

1. **不扩搜索、不降低内点数。** 仍用 RaCo‑ALIKED + LightGlue、20 个固定窗口 × 4 个角度和相同 DSM/PnP。保留至少 20 内点、30% 内点率、8 px RANSAC 重投影距离、4 px 中位重投影误差及姿态、高度和搜索框约束。方案 A 允许原基线因凸包面积、3×3 网格覆盖或主点不在凸包内而拒绝的候选，继续接受岸线检查。
2. **从灰度图提取水体代理。** 正射图 2 倍降采样到 0.40 m/px；查询用原分辨率。将 9×9 窗口内灰度标准差低于 6 的区域视为疑似水体，保留地图中至少 200 px、查询中至少 2,000 px 的八连通区域。岸线取水体掩码与相邻非水体的边界；这不是人工标注的真实岸线，平滑陆面、阴影和水面纹理都会造成误判。
3. **验证但不优化位姿。** 将每隔 12 px 的查询格点和最多 4,000 个岸线像素以候选姿态回投 DSM；两组各须至少 80% 有有效地图支撑。水陆一致率须至少 80%，到最近地图岸线的距离中位数须不超过 15 m；IoU 仅记录。优先选择也通过原覆盖约束的候选，再考虑 `landmark_recovery`。按一致率、岸线距离、PnP 质量等规则排序，不移动 PnP 解。逐帧 JSON 保留候选和各类拒绝计数。

这是**水体/岸线粗筛**，没有显式匹配桥梁、道路中心线、建筑轮廓或 OSM 矢量对象，也没有用沿河方向硬约束轨迹。相似对岸或平行河段可能得到同样高的掩码一致率；线约束主要限制横向，沿河方向仍需有辨识度的桥梁、道路交叉口等独立地标来验证。A 的结果不能当作这些地标已经验证有效，更不能当作 15 m 定位上限。

## 稳健融合

- **弱观测增大协方差。** 随内点低于 40、凸包覆盖低于 40% 或中位重投影高于 4 px，按有上限的倍数放大观测协方差；用 Huber 权重给高新息降权（6 维 NIS 的起点约 22.46），极端值仍拒绝（NIS > 10,000）。这不是有统计覆盖保证的置信区间。
- **速度不只靠两帧位置差。** 两次定位之间用因果 IMU 预积分估计位移和速度变化；4 s 窗内积累 3 或 4 次已接受定位后，对水平速度做 Huber 稳健拟合。失去视觉更新后仍只允许最多 5.01 s 惯性外推。
- **最多三个候选轨迹。** 只让通过门槛的视觉候选参与，按后续观测的稳健新息及不确定性排序；更新后按 15 m 水平距离去重，保留分值较高的分支。它可以减少过早锁定单个位姿的风险，不能消除多个候选共享的偏置。

### 只换融合器：四段冻结视觉输入

表中为自然漏配回放。命中数一律以 14 帧为分母；RMSE 和最大误差仅在有位置输出的帧上计算。这些是四段演示所用航段，不是地类总体统计。

| 航段 | 输出 基线 → 稳健 | ≤5／10／25 m 命中数 基线 → 稳健 | RMSE（m）基线 → 稳健 | 最大误差（m）基线 → 稳健 |
| --- | ---: | ---: | ---: | ---: |
| [`forest02`](results/ltc-robust-forest02-scores.json) | 14 → 14 | 6／14／14 → 5／14／14 | 6.34 → 5.82 | 9.53 → 7.99 |
| [`suburb01`](results/ltc-robust-suburb01-scores.json) | 14 → 14 | 14／14／14 → 14／14／14 | 2.79 → 2.91 | 4.77 → 4.76 |
| [`urban01`](results/ltc-robust-urban01-scores.json) | 14 → 14 | 14／14／14 → 14／14／14 | 2.36 → 2.28 | 4.41 → 4.45 |
| [`random-water01`](results/ltc-robust-random-water01-scores.json) | 7 → 8 | 0／0／2 → 3／5／8 | 80.15 → 10.91 | 136.60 → 18.25 |

水域在两方法共有位置的 7 帧上，RMSE 从 **80.15 m 降为 11.58 m**。`75200` 的视觉更新经自适应协方差后 NIS 为 53.26，以 0.65 的 Huber 权重接受；随后用已获得的三次定位重拟合速度。`75400` 的惯性外推误差从 136.60 m 降为 0.18 m，`75450` 多输出一帧（3.70 m），`75500` 起仍有 6 帧无位置。接近零的单次外推误差不能说明原始视觉偏置消失；头两帧仍差约 17–18 m。这组输入每帧至多一个已通过门槛的视觉解，改善不归功于多假设分支。

### 加上岸线：输出更完整，近距离精度没有同步提升

| `random-water01` 方法 | 输出 | ≤5／10／25 m 命中数（共 14 帧） | 水平 RMSE（m） | 最大误差（m） |
| --- | ---: | ---: | ---: | ---: |
| 冻结纯视觉 | 3/14 | 0／0／3 | 17.37 | 18.25 |
| 方案 A 纯视觉 | 12/14 | 2／2／10 | 23.48 | 62.27 |
| 冻结视觉＋IMU | 7/14 | 0／0／2 | 80.15 | 136.60 |
| 冻结视觉＋稳健 IMU 融合 | 8/14 | 3／5／8 | 10.91 | 18.25 |
| 方案 A＋稳健融合（仅首选候选） | 14/14 | 1／4／11 | 18.86 | 33.95 |
| 方案 A＋稳健融合（多假设） | 14/14 | 2／3／11 | 22.10 | 42.09 |

- **视觉恢复 9 帧，但不等于恢复 9 帧准确定位。** 原来有解的前三帧位置未变，约 17 m 的初始误差仍在。9 帧新增视觉解中 7 帧在 25 m 内；`75550` 的岸线距离中位数只有 **3.28 m**，实际水平误差却为 **62.27 m**。`75500`、`75650` 仍未匹配：通过内点数与内点率检查的候选均未通过 4 px 中位重投影检查，未进入岸线验收。这两帧在组合轨迹中仅由 IMU 补出。
- **相比只换稳健融合，组合方案用精度换覆盖。** 与冻结融合相比，组合方案在共同输出的 7 帧上将 RMSE 从 80.15 m 降到 17.65 m；与只换稳健融合相比，在共同输出的 8 帧上却从 10.91 m 升到 16.54 m。组合方案在 `75550` 将 62.27 m 的视觉误差压到 35.32 m，但到下一次无视觉更新的 `75650` 增至 42.09 m。
- **多假设在本段未优于只用首选。** 在线最多保留过 3 个分支，但与只输入每帧首选位姿的消融相比，RMSE 从 18.86 m 升到 22.10 m。首选消融只从 `replay` 输入行移除 `candidates`，不变更 `camera_pose`、IMU 或门槛。先保留岸线作粗筛，不把它或多假设当作消除偏置的依据；是否能用桥梁、道路交叉口约束沿河位置，还需另立对照。

[方案 A 候选和拒绝计数](results/ltc-landmark-random-water01-visual.json) · [组合轨迹](results/ltc-landmark-random-water01-trajectories.json) · [逐帧评分](results/ltc-landmark-random-water01-scores.json) · [仅首选轨迹](results/ltc-landmark-primary-only-ablation-trajectories.json) · [仅首选评分](results/ltc-landmark-primary-only-ablation-scores.json)

## 连续 IMU 与导航健康

初始化后，只要 IMU 数据有效，视觉无解或视觉更新被融合器拒绝时继续按加速度与角速度推算，并输出位置。**健康状态不截断轨迹。** 有视觉更新时标记「视觉辅助」；纯 IMU 时标记「降级」，距上次接受的视觉更新超过 **5.01 s** 时标记「不可靠」，仍保留推算结果。未初始化且没有视觉解时不输出坐标；IMU 时间或数据校验失败则拒绝运行，不补造数据。历史对照仍使用原来的 5.01 s 截断。

逐帧健康记录含视觉更新年龄和滤波器的水平模型不确定度 `sqrt(P_EE + P_NN)`。它不读 RTK，不是实际误差，也不是经过覆盖率验证的置信区间；「视觉辅助」也不等于验证真实位置。视频中纯 IMU 用紫色虚线标记，实测偏差放在右栏另算。

此片的 14 个位置与仅首选消融一致：12 帧有视觉解，`75500` 和 `75650` 纯 IMU，距上次更新均约 1 s；对应水平偏差是 **9.17 m** 和 **33.43 m**。全段 RMSE **18.86 m**。[含健康状态的冻结轨迹](results/ltc-landmark-primary-continuous-trajectories.json) · [评分](results/ltc-landmark-primary-continuous-scores.json)。

## 复现

先按[地形报告](LTC-TERRAINS.md#复现)准备 `random-water01` 的图像、底图、标定和 IMU，使用冻结实验的 ONNX 模型。评分需要缓存的 `ins-slice.csv`，其换行规范化后的 SHA-256 必须与冻结评分记录一致；[视频复现入口](demo/LTC-REPLAY.md#regenerate-locally)也会缓存同一份切片。`--threads 4`、`OPENBLAS_NUM_THREADS=1`；低内存机器请串行运行 ONNX。下面命令输出到新目录，估计不读取 `ins-slice.csv`。

```powershell
$cache = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-ltc'
$data = Join-Path $cache 'random-water01'
$out = Join-Path $cache 'landmark-repeat'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
$env:OPENBLAS_NUM_THREADS = '1'
$base = 'lab/ltc/results/ltc-terrain-random-water01-visual.json'
$ref = (Get-Content 'lab/ltc/results/ltc-terrain-random-water01-scores.json' -Raw | ConvertFrom-Json).reference.normalized_slice_sha256
$visual = Join-Path $out 'ltc-landmark-random-water01-visual.json'
python -X utf8 -B -m lab.ltc.ltc_landmark_vision --data $data --models $cache --visual $base --out $visual --threads 4
if ($LASTEXITCODE -ne 0) { throw 'Landmark estimation failed.' }
$track = Join-Path $out 'ltc-landmark-random-water01-trajectories.json'
$score = Join-Path $out 'ltc-landmark-random-water01-scores.json'
$vhash = (Get-FileHash -Algorithm SHA256 $visual).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.ltc.ltc_fusion_robust --data $data --visual $visual --expected-sha256 $vhash --out $track
if ($LASTEXITCODE -ne 0) { throw 'Robust fusion failed.' }
$thash = (Get-FileHash -Algorithm SHA256 $track).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.ltc.ltc_landmark_vision --visual $visual --trajectories $track --expected-sha256 $thash `
    --reference-cache (Join-Path $data 'ins-slice.csv') --reference-sha256 $ref --out $score
```

稳健融合单独对照：跳过方案 A 的视觉命令，把 `$visual` 改成 `$base`，轨迹和评分文件改用 `ltc-robust-random-water01-*` 新路径，其余不变。

复现视频所用分支时，在融合命令增加 `--primary-only --continuous-imu`，再用相同的只读参考切片评分。水域用方案 A 的 `$visual`；森林、郊区和市区改用各自的冻结 20 内点视觉文件，不开启岸线筛选。用新的轨迹与评分路径；[演示与评分总表](demo/LTC-REPLAY.md)不替换以上历史对照。

数据来源：[Leaving the City（© 2026 Fraunhofer FKIE，CC BY 4.0）](https://ltc.cvg.cit.tum.de/LICENSE.txt)；DOP10 与 bDOM50 © Geobasis NRW（[dl-de/zero-2.0](https://www.govdata.de/dl-de/zero-2.0)）。实验只提交估计、候选诊断和评分，不提交原始传感器日志或底图。
