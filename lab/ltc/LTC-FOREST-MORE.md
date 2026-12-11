# Leaving the City：另外两个森林航段

续测 [LTC 森林定位首测](LTC-FOREST.md)。冻结原有模型、匹配门槛和融合参数；只换实飞航段与对应的离线底图。比较三组：单帧地图视觉定位、同一批视觉解的匀速外推、同一批视觉解加 IMU。新航段不重叠，不以匹配结果或参考位置误差筛选。

## 实测结果

**两个新森林航段的差异很大：夏段加 IMU 后 14/14 个采样都在 10 m 内，秋段 0/14，因没有视觉初始解而完全无法开始融合。** 两段的森林标签都为 100%，不能单凭这个占比判断能否定位。

| 航段 | 参考路径长度 | 纯视觉：输出／≤10 m | 匀速外推：输出／≤10 m | 视觉＋IMU：输出／≤10 m |
|---|---:|---:|---:|---:|
| 01（首测） | 467 m | 4/14 · 3/14 | 9/14 · 3/14 | 9/14 · 3/14 |
| 02（夏季） | 531 m | 12/14 · 11/14 | 14/14 · 12/14 | 14/14 · 14/14 |
| 03（秋季） | 496 m | 0/14 · 0/14 | 0/14 · 0/14 | 0/14 · 0/14 |
| 三段合计 | — | 16/42 · 14/42 | 23/42 · 15/42 | 23/42 · 17/42 |

- 夏段两次短缺测都是匹配歧义，IMU 补上了两个采样。在这两个时刻，匀速与 IMU 的水平 RMSE 分别为 **13.12 m、8.93 m**；在共同有视觉解的 12 个时刻，纯视觉和融合的 RMSE 为 **6.54 m、5.80 m**。再用同一航段重放，人为拿掉 `t≈6–9 s` 的四个有效视觉更新：只比较这四个时刻，匀速和 IMU 的 RMSE 分别为 **9.04 m、15.02 m**。短缺测有改善，不等于更长的缺测也有改善。
- 秋段 14 次搜索全未通过，最好的候选也只有 **9 个 PnP 内点**，不到 20 个的验收门槛。IMU 没有绝对位置初值；没有用参考轨迹替代，也不存在可报告的输出点误差。

[汇总与共同采样误差](results/ltc-forest-followup-summary.json) · [夏段逐帧评分](results/ltc-forest-forest02-scores.json) · [秋段逐帧评分](results/ltc-forest-forest03-scores.json) · [输入指纹](results/ltc-forest-followup-inputs.json)。三个地区、成像条件和底图日期都不同，不能把差异仅归因于季节。20 内点基线与 10 内点试跑的比较另见[门槛对照](LTC-PNP.md)。

## 选段

| 航段 | LTC 航次 | 发布图像编号 | 时长／查询频率 | 森林覆盖下限 | 固定搜索范围 |
|---|---|---|---|---:|---|
| 01（首测） | `2022-02-23-11-45-35` | `109500–110150` | 约 13 s／1 Hz | 95.09% | 800 × 1100 m |
| 02（夏季） | `2022-06-14-10-16-48` | `341800–342450` | 约 13 s／1 Hz | 100% | 1300 × 1400 m |
| 03（秋季） | `2022-10-19-14-14-59` | `410700–411350` | 约 13 s／1 Hz | 100% | 1100 × 1100 m |

森林覆盖指发布方投影到画面上的 CORINE 阔叶林、针叶林和混交林（`311/312/313`），每段检查全部 651 个原始相机时刻；这里不把草地、灌木计为森林。两段均要求至少 95% 森林、连续 50 Hz 图像时间戳，并且发布方视场外包框和至少约 70 m 的边距都落入可下载的 NRW 正射图与表面模型范围。优先保持 13 秒并选择较小的搜索范围，再按图像编号排序，选择不同季节和地区。三个搜索区中心相隔约 45–112 km，不是同一处森林的季节性复飞。两段的固定框均在读取测试影像匹配结果前选定。`ins.csv` 只用于冻结后的评分；选区用的发布视场范围不逐帧传给匹配器。

每段 14 张实拍图以完全相同的模型与验收阈值处理。参考图为 Geobasis NRW DOP10（夏段底图拍于 `2023-05-31`，秋段底图拍于 `2023-04-30`），转成 0.20 m/px 灰度正射图；树冠高程来自 2025 年摄影测量 bDOM50（0.50 m/px），不输入机载 LiDAR。因航段视场大小不同，搜索框大小不同；窗口边长 550 m、最大步长 275 m、图像缩放、四个旋转及 PnP 门槛不变。夏段有 2,605 条、秋段有 2,606 条 IMU 记录，均每 5 ms 一条，并为首末查询保留包围样本。只用三轴加速度和角速度做前向推算，未初始化不凭空外推，距最近接受视觉解约 5 秒就停止惯性输出；不使用日志里的已有融合姿态。

## 复现入口

先安装 [首测报告](LTC-FOREST.md#复现入口) 中的实验依赖并下载同一套 ONNX 模型。以下以夏季为例；秋季使用 `forest03` 与 `2022-10-19-14-14-59`。相机和 IMU 按需取字节范围，不下载完整相机归档；地图源文件和 ONNX 模型核对固定 SHA‑256。用新输出路径重跑，脚本不会覆盖既有结果。

```powershell
$cache = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-ltc'
$case = 'forest02'
$metadata = Join-Path $cache '2022-06-14-10-16-48'
$data = Join-Path $cache "${case}-repeat"
$vis = Join-Path $cache "${case}-repeat-visual.json"
$track = Join-Path $cache "${case}-repeat-trajectories.json"
$score = Join-Path $cache "${case}-repeat-scores.json"
python -X utf8 -B -m lab.ltc.ltc_forest_inputs --case $case --cache $metadata --out $data --fetch-metadata
if ($LASTEXITCODE -ne 0) { throw 'Camera/IMU staging failed.' }
python -X utf8 -B -m lab.ltc.ltc_forest_map --case $case --cache $cache --out $data --fetch-tiles
if ($LASTEXITCODE -ne 0) { throw 'Map staging failed.' }
python -X utf8 -B -m lab.ltc.ltc_forest_vision --data $data --models $cache --out $vis --threads 4
if ($LASTEXITCODE -ne 0) { throw 'Visual estimation failed.' }
$vhash = (Get-FileHash -Algorithm SHA256 $vis).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.ltc.ltc_forest_fusion --data $data --visual $vis --expected-sha256 $vhash --out $track
if ($LASTEXITCODE -ne 0) { throw 'Fusion failed.' }
$thash = (Get-FileHash -Algorithm SHA256 $track).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.ltc.ltc_forest_score --visual $vis --trajectories $track --expected-sha256 $thash --out $score
```

汇总入口 `python -X utf8 -B -m lab.ltc.ltc_forest_summary --out <新汇总文件>` 默认读取 `lab/ltc/results/` 中已完成的自然漏配评分，并检查每段评分关联的视觉与轨迹指纹。跨段合并误差逐样本计算，不把三段轨迹连起来。

来源：LTC / © 2026 Fraunhofer FKIE，[CC BY 4.0](https://ltc.cvg.cit.tum.de/LICENSE.txt)；CORINE 地类源 © GeoBasis-DE / BKG (2025)，[dl-de/by‑2.0](https://www.govdata.de/dl-de/by-2-0)；州测绘正射图和表面模型 © Geobasis NRW，[dl-de/zero‑2.0](https://www.govdata.de/dl-de/zero-2-0)。原始影像和地图仅保存在本地缓存。
