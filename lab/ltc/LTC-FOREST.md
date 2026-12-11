# Leaving the City：森林上空定位对照

这是一个已知小航区的离线试验。问题是：**森林上空的图像匹配能否给出可靠的绝对位置？掉点后，加入 IMU 是否比只按视觉速度外推更准？** 不测试林下飞行、实时性能或全球盲搜，不接入桌面匹配器。

## 实测结果

**IMU 把输出从 4/14 增加到 9/14，但没有恢复可靠的连续轨迹。** 这段实飞约 13 秒，发布参考的水平路径约 467 米。三种方法在 **10 米以内均只命中 3/14**；匹配未通过的时刻也计入分母。

| 方法 | 有位置输出 | ≤5 m | ≤10 m | ≤25 m | 输出点水平 RMSE |
|---|---:|---:|---:|---:|---:|
| 纯视觉匹配 | 4/14 | 1/14 | 3/14 | 4/14 | 10.32 m |
| 视觉＋匀速外推，不读 IMU | 9/14 | 1/14 | 3/14 | 5/14 | 32.76 m |
| 视觉＋IMU | 9/14 | 2/14 | 3/14 | 5/14 | 30.43 m |

上表 RMSE 仅统计各自有输出的时刻，不能用不同覆盖范围直接判断融合是否降低误差。在共同有地图视觉解的 4 个时刻，RMSE 为 **10.32 m → 10.22 m**。在同样 5 个仅推算的时刻，IMU 相比匀速外推把 RMSE 从 **42.97 m 降到 39.79 m**，但融合位置的水平误差仍从失去视觉约 1 秒时的 **15.15 m** 增长到约 5 秒时的 **58.28 m**。

纯视觉在 `t≈1, 2, 3, 12 s` 通过验收（10 帧无匹配，未检出歧义），最长无新视觉解间隔约 **9 秒**。融合在 `t≈4–8 s` 仅用惯性向前推算；超过时限后在 `t≈9–11 s` 停止输出。`t≈12 s` 的单个视觉解可输出位置，但还不足以重新初始化速度，因此 `t≈13 s` 仍没有位置。原定人工遮挡的 `t≈6–9 s` 已全部是自然漏配，没有额外拿掉任何有效更新；不将这次重放当作独立的人工掉点评估。

这只是**一段高森林覆盖的超轻型飞机航段**，不代表其他季节、林型或低空无人机。视觉位姿、初始速度、IMU 积分及不同年份的树冠表面均可能影响误差；这次对照没有分离每项的贡献，也没有验证完整的视觉惯性里程计。

[两个不重叠的夏／秋季森林航段续测](LTC-FOREST-MORE.md)沿用同一模型、门槛和融合设置。

## 实飞片段与底图

- [Leaving the City（LTC）](https://ltc.cvg.cit.tum.de/) 航次 `2022-02-23-11-45-35`，帧 `109500–110150`，间隔约 13 秒。按发布者的 CORINE 地类标注，651 个原始相机时刻上，森林覆盖率均至少 **95.09%**。只计阔叶林、针叶林、混交林（`311/312/313`），不把草地或灌木纳入森林。该比例是发布方投影的地类面积，不是针对树冠的逐像素人工复核。
- 从该区间按 **1 Hz** 取 14 张原始 `1600×1100` 灰度 PNG。取同一时钟下的 2,606 条陀螺仪、加速度计记录（200 Hz，首末帧之外另有少量包围样本），不使用 IMU 文件内的融合姿态或 INS/GNSS 位置。相机内参和相机到机身的外参采用该航次的发布值。
- 用发布方影像覆盖范围确定**全片共用**的 `800×1100 m` 搜索框，坐标系为 **ETRS89 / UTM 32N（EPSG:25832）**；匹配时不传入逐帧位置、视场、航向或地类标签。两组使用相同的固定搜索框。
- **正射图：** [Geobasis NRW](https://www.opengeodata.nrw.de/produkte/geobasis/lusat/hist/hist_dop/hist_dop_jp2_f10/hist_dop_2023/epsg_25832/) 2023‑03‑02 的 DOP10，原始 RGBI JP2 内含地理配准。使用可见光三波段，重采样到 **0.20 m/px** 后转灰度，拼接裁区。
- **高程：** NRW [摄影测量 bDOM50](https://www.opengeodata.nrw.de/produkte/geobasis/hm/bdom50_las/bdom50_las/)（标称 2025 年），栅格间距 **0.50 m**，本裁区覆盖 100%，**包含树冠，不是裸地 DTM**。没有使用机载 LiDAR。正射图与表面模型并非同年，树冠高度和纹理变化可能影响几何解。不评估垂直误差。

航拍数据及标定：© 2026 Fraunhofer FKIE，[CC BY 4.0](https://ltc.cvg.cit.tum.de/LICENSE.txt)，参考 [LTC 论文](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/10923.pdf)。地类源：© GeoBasis-DE / BKG (2025)，[dl-de/by‑2.0](https://www.govdata.de/dl-de/by-2-0)，LTC 已投影到画面坐标。正射图和表面模型：© Geobasis NRW，[dl-de/zero‑2.0](https://www.govdata.de/dl-de/zero-2-0)。原始影像、传感器日志和底图留在本地缓存，不随项目分发。

[输入与底图清单](results/ltc-forest-inputs.json) · [冻结的视觉观测](results/ltc-forest-visual.json) · [冻结的逐秒轨迹](results/ltc-forest-trajectories.json) · [逐秒评分与汇总](results/ltc-forest-scores.json)。

## 试验协议

1. **只用图像求视觉位置。** RaCo‑ALIKED + LightGlue 逐帧搜索固定图框中的所有重叠窗口，尝试 4 个直角旋转。把通过匹配的参考像素转为地图坐标，用 bDOM 给它们赋高程，再用 PnP‑RANSAC 解相机中心与姿态。不把画面中心的地面投影当作相机位置。几何检查包括至少 20 个内点、至少 30% 内点率、至少 10% 画面覆盖，拒绝不能区分的解。所有输入和视觉结果带 SHA‑256 指纹。
2. **在相同的视觉结果上作对照。** A 组输出有视觉解的时刻；B 组用陀螺仪和加速度计向前推算，用同一批视觉解校正。用两个过去或当前的视觉解初始化速度；只有一个视觉解时可输出该点，但不在缺测时推进。离最近接受视觉解超过约 5 秒则停止；这是试验设定，不是精度或安全保证。同时计算不读 IMU 的**视觉匀速外推**，避免把“能补出坐标”误当作 IMU 优于简单外推。
3. **区分自然漏配与人工断档。** 对照在原始匹配结果上跑一次，并另外遮掉 `t≈6–9 s` 的视觉更新再跑一次；遮挡前后配置相同，不用后续视觉点平滑回填。人工断档不算算法自然漏配。统计没有初始定位、无匹配、歧义和仅惯性推算各自的情况。
4. **先冻结，再评分。** 只有视觉文件和融合文件校验通过后，评分程序才读取发布者的 `ins.csv` 片段。将发布经纬度转为同一 UTM 坐标系，按时间内插到查询时刻，再计算水平距离。不做偏移修正。INS 参考和 IMU 来自同一传感器套件，评分不是独立测量系统的精度认证。阈值命中率分母保留全部 14 个时刻；只在共同有输出的时刻比较两种方法的误差，并单列仅惯性推算的误差。

## 复现入口

数据准备、视觉、融合和评分是四个独立入口。以下在项目根目录运行；原始图像只用 HTTP 字节范围读取选中的 ZIP 成员（不下载完整约 11 GB 的归档），原始 IMU/INS 也只取片段。估计命令不需要联网，在线评分仅在校验冻结文件后发生。

```powershell
# 使用已有项目的 Python 环境；以下是额外的实验依赖。
python -m pip install requests==2.32.5 scipy==1.16.3 onnxruntime==1.23.2 laspy==2.6.1 lazrs==0.7.0
$cache = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-ltc'
$data = Join-Path $cache 'forest-repeat'
python -X utf8 -B -m lab.ltc.ltc_forest_inputs --cache $cache --out $data --fetch-metadata
if ($LASTEXITCODE -ne 0) { throw 'Camera/IMU staging failed.' }
python -X utf8 -B -m lab.ltc.ltc_forest_map --cache $cache --out $data --fetch-tiles
if ($LASTEXITCODE -ne 0) { throw 'Map staging failed.' }
$models = @{
    'raco_aliked_extractor_k512.onnx' = 'https://huggingface.co/kornia/raco-aliked/resolve/8f251612206a539335b62671c970bd80911495e3/'
    'lightglue_matcher_k512.onnx' = 'https://huggingface.co/kornia/lightglue/resolve/68c04837a6fe52a082beb1fecded7438a99c8496/'
}
foreach ($name in $models.Keys) {
    $model = Join-Path $cache $name
    if (-not (Test-Path $model)) {
        curl.exe --fail --location --output "${model}.partial" ($models[$name] + $name)
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $name" }
        Move-Item -LiteralPath "${model}.partial" -Destination $model
    }
}
$visual = Join-Path $cache 'repeat-forest-visual.json'
python -X utf8 -B -m lab.ltc.ltc_forest_vision --data $data --models $cache --out $visual --threads 4
if ($LASTEXITCODE -ne 0) { throw 'Visual estimation failed.' }
$vhash = (Get-FileHash -Algorithm SHA256 $visual).Hash.ToLowerInvariant()
$track = Join-Path $cache 'repeat-forest-trajectories.json'
python -X utf8 -B -m lab.ltc.ltc_forest_fusion --data $data --visual $visual --expected-sha256 $vhash --out $track
if ($LASTEXITCODE -ne 0) { throw 'Fusion failed.' }
$thash = (Get-FileHash -Algorithm SHA256 $track).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.ltc.ltc_forest_score --visual $visual --trajectories $track --expected-sha256 $thash --out (Join-Path $cache 'repeat-forest-scores.json')
```

缓存已存在时不会重新下载。地图源数据与模型有固定 SHA‑256；本地影像成员通过 ZIP CRC 校验，参与本次估计的输入各自另存 SHA‑256。输出不会覆盖已有文件。用 `python -X utf8 -B -m unittest discover -s tests -p test_ltc_forest.py` 可运行本实验的合成几何、惯性传播与评分锁定测试。
