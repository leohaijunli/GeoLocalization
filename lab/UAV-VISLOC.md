# UAV‑VisLoc v3：实飞单帧视觉定位

用 UAV‑VisLoc **真实航次 10 和 18 的全部 174 帧**做离线测试。每帧独立地搜索其航次的整套发布底图，只有地标支撑充分且未检出相近竞争解时才输出经纬度。这里验证的是**已知区域内，航拍图与地理配准底图匹配得到的二维位置**；不接入桌面匹配流程，不做全球检索、时序补点或传感器融合。

**结果：SIFT 基线输出 0/174；航次 18 的 RaCo‑ALIKED + LightGlue 复测输出 23/30（76.7%），有输出的帧中位水平误差为 4.28 m，P95 为 6.24 m。计入未定位帧后，5 m 内是 15/30（50.0%）。**

## 实测：多尺度 SIFT 基线

**SIFT 的 174 帧全部未匹配。** 评分时核对，174 个发布方参考坐标都在拼接底图的地理边界内。这只验证了参考坐标的落点，不能证明每帧的视场都被完整覆盖。没有通过验收的坐标，故中位水平误差、RMSE 和 P95 均**不可计算**，不能记成 0 米。这个结果只针对上述两条航次和所测配置。

| 航次 | 输出坐标 | 无匹配 | 歧义／中心不受支撑 | ≤5／10／25／50 m（全部帧） | 中位数／RMSE／P95 |
|---|---:|---:|---:|---:|---|
| 10 | 0/144 | 144 | 0／0 | 均 0/144 | 不适用 |
| 18 | 0/30 | 30 | 0／0 | 均 0/30 | 不适用 |
| **合计** | **0/174** | **174** | **0／0** | **均 0/174** | **不适用** |

[冻结的逐帧估计](uav-visloc-v3-estimates.json) · [逐帧评分与汇总](uav-visloc-v3-scores.json)。估计文件 SHA‑256：`1803033b91ebdcdf5a7ef7a342bf89b5633bf3a2d64106e8d9c5790de44447c9`。

排查对照：从每张拼接底图各取一块 `235×235` 裁片（左上像素：10 为 `3070,2065`；18 为 `1070,65`），以双三次插值放大 4 倍并编码 JPEG，再用同一套全区 SIFT 搜索。两块都找回，分别有 119 和 245 个内点，裁片中心偏差小于 0.3 个底图像素。这只说明解码、拼接、搜索和像素投影在同源对照上正常。按序号均匀抽查两航次各 5 张实拍图，最佳几何解至多只有 5 个内点；航次 18 同样 5 张改用 `400×405` 窄窗口搜索，最多 6 个内点。均不足以通过 20 内点门槛，没有为增加命中而降低验收阈值。

航次 18 的发布底图名义像元约为东西 `0.23 m`、南北 `0.34 m`。用 `400×405` 窄窗口把 FLANN 换成精确暴力近邻，仍是 `0/5`，最多 6 个内点；按名义长宽比把地图纵向插值到 604 像素、用窄窗口复查同样 5 张，开关局部对比度增强也均为 `0/5`。这些是抽样排查，不替代全量基线。

## RaCo‑ALIKED + LightGlue：航次 18 对照

| 输出坐标 | 无匹配 | 中心不受支撑 | 歧义 | 中位数 | RMSE | P95 | 最大误差 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 23/30（76.7%） | 6 | 1 | 0 | 4.28 m | 4.54 m | 6.24 m | 7.60 m |

| 水平误差阈值 | 命中（全部 30 帧为分母） |
|---|---:|
| ≤5 m | 15/30（50.0%） |
| ≤10 m | 23/30（76.7%） |
| ≤25 m | 23/30（76.7%） |
| ≤50 m | 23/30（76.7%） |

23 个输出都在 10 m 以内，另外 7 帧没有位置。输出相对发布方参考的北向误差中位数为 `−4.18 m`（偏南），东向为 `−0.14 m`；未扣除此偏差，不能仅凭本航次判定成因。**4.28 m 是有输出帧的中位误差，不是稳定的 5 m 定位能力。** 在新航次独立复测前，不据此更换桌面匹配器。

[冻结的 LightGlue 逐帧估计](uav-visloc-v3-lightglue-estimates.json) · [LightGlue 逐帧评分](uav-visloc-v3-lightglue-scores.json)。估计文件 SHA‑256：`3013865f0206dcd0e295e2a569a4ab09cf5806584b947993fc869ef38c843d3a`。

这是基线失败后做的探索性复测。先在航次 18 上按序号均匀抽取 5 帧看几何匹配，然后固定配置再覆盖该航次全部 30 帧；抽样帧也计入，**并非独立保留集**。选择配置时只看图像匹配的几何验收，不看该配置与发布方参考坐标的偏差；复测估计另外冻结。该模型未运行航次 10，所以这组结果不外推到航次 10。

参考图使用原拼图灰度转三通道，沿全幅 `3375×405 px` 的长边穷举 `448×405 px` 重叠窗口（最大步长 320 px，末端对齐，共 11 个窗口）。底图长边缩至 320 px，航拍图缩至 `192×192 px`，都在右侧／底部补零到 `320×320 px`。采用 [LightGlue‑ONNX v3.0](https://github.com/fabio-sim/LightGlue-ONNX/releases/tag/v3.0) 的 RaCo‑ALIKED + LightGlue K=512 导出，排除补零区和底图无覆盖区的匹配，恢复到原始像素后沿用相同的几何验收、竞争解与中心支撑检查。作为对照，SIFT 用同样的 11 个窗口边界重跑航次 18，仍是 **0/30**；仅换分窗没有改善 SIFT。另试的 EfficientLoFTR ONNX 导出在本机遇到推理崩溃，未完成评分，不计为算法漏配。

## 输入与定位流程

- 数据：Xu 等，[UAV‑VisLoc v3](https://doi.org/10.5281/zenodo.24442075)，Zenodo 标注 CC BY 4.0。仅使用发布方提供的飞行 ZIP 和研究用参考裁片；不访问 Google Maps，也不假定这些文件等同于早期样例的原始 GeoTIFF。不在项目内分发影像。
- `10.zip` 含 144 张查询图和 540 张 `470×470` 裁片，拼后为 `6580×4935` 像素（约 1.50×1.47 km）。`18.zip` 含 30 张查询图和 48 张 `270×270` 裁片，拼后为 `3375×405` 像素（约 0.77×0.14 km）。两套参考裁片后缀为 JPG，实际编码是 TIFF。按文件名中行列偏移拼接，检查重叠像素一致，保留无覆盖掩码；不补齐发布数据之外的底图。
- 以包内 `XX-satellite-tile-coordinates.csv` 的裁片中心求经纬度变换，核对每个中心，不使用发布脚本里的示例范围（尤其不适用于 v3 的航次 18）。地图仿射采用像元边界约定；将 OpenCV 像素坐标 `u,v` 换成 `u+0.5,v+0.5` 后再算经纬度。
- 查询图是发布的 `1414×1414` 方形 JPEG，未再裁切或按元数据旋转。发布方提供中心裁切和按角度旋转的脚本，但未能核实这些发布帧是否已按航向预旋转；因此不能把本结果当作未经预处理的原始相机图验证。解码时不使用 EXIF 方向；匹配时不读取位置、高度、角度或 `gt.json`。
- 全区域按最长 `1600 px` 的窗口、最大步长 `1000 px` 搜索；边缘对齐，航次 10/18 分别搜索 30/3 个窗口。实验版以七个查询图尺度 `1.00/0.66/0.42/0.28/0.19/0.13/0.09` 提取 SIFT，用 FLANN 近邻及 0.77 比值筛选，再用现有 `trailfix/matching.py` 的 MAGSAC 单应性检查（至少 20 内点、内点比例 ≥30%、查询图内点凸包面积 ≥10%、中位残差 ≤2.5 地图像素，并检查投影足迹）。同一地点在重叠窗口出现不算不同解；空间上不同而内点数达到最佳解 72% 的竞争解判歧义。输出位置是图像几何中心的地面投影，中心必须在内点凸包和底图有效区内。这不是桌面默认搜索器的端到端成绩。

## 评分口径

两种方法的估计命令都只解码 ZIP 中允许的影像和**底图**坐标成员；分别保留数据包、匹配代码和估计文件的 SHA‑256。各自的评分命令验证已冻结文件和 ZIP 指纹，才读取 `XX-UAV-coordinates.csv` 的 `filename,lat,lon`，按文件名一一对应。将发布经纬度按 WGS84 处理，用 `pyproj.Geod.inv` 计算椭球面上的水平距离；没有独立复核底图的绝对地理基准。没有根据参考坐标选择瓦片、调阈值、拟合偏移或删掉误差大的匹配。

中位数、RMSE 和 P95 只在输出坐标的帧上算，大偏差也计入；**误差 ≤5／10／25／50 米的比例以全部查询帧为分母**，拒绝和漏配不算命中。`unsupported_center` 指有几何匹配但图像中心缺乏支撑，不输出坐标。另统计发布方坐标是否落在拼图边界内，仅用于诊断，不筛选帧。发布方坐标用于基准评分，并非本试验独立测量的 RTK 位置；图像中心的地面投影也不等于三维相机中心。成像姿态、地形和底图地理配准都可能影响差值，不能由此判定单独哪一项有偏差。两条航次的相邻帧也不是独立飞行样本。

## 复现

在项目根目录执行；使用安装了[项目依赖](../requirements.txt)的 Python 3.11 或更新版本。实测环境为 Windows、Python 3.13.5、OpenCV 4.12.0、NumPy 2.2.6、pyproj 3.7.1。原始 ZIP 保存在项目之外。下载一次后可断网运行：

```powershell
$root = Join-Path $env:LOCALAPPDATA 'Temp\opencode\trailfix-uav-visloc-v3'
New-Item -ItemType Directory -Force $root | Out-Null
# 仅在没有相同版本 ZIP 时下载。脚本会核对大小和 SHA-256。
foreach ($flight in '10','18') {
    $file = Join-Path $root "${flight}.zip"
    if (-not (Test-Path $file)) {
        curl.exe --fail --location --output "${file}.download" "https://zenodo.org/records/24442075/files/${flight}.zip?download=1"
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $file" }
        Move-Item -LiteralPath "${file}.download" -Destination $file
    }
}
$est = Join-Path $root 'repeat-estimates.json'
$score = Join-Path $root 'repeat-scores.json'
python -X utf8 -B -m lab.uav_visloc_check --data $root --out $est --workers 6
if ($LASTEXITCODE -ne 0) { throw 'Estimation failed.' }
$frozen = (Get-FileHash -Algorithm SHA256 $est).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.uav_visloc_score --data $root --estimates $est --expected-sha256 $frozen --out $score
```

两个命令均不覆盖已有输出。若只需重新评分，直接用对应的冻结估计文件和上面记录的 SHA‑256，无需重跑匹配；两组评分均已复跑，生成的 JSON 与保留结果逐字节一致。参考资料：[发布方 README 与预处理脚本](https://zenodo.org/records/24442075#files)。

航次 18 的 LightGlue 复测（另装可选依赖，不改变桌面依赖）：

```powershell
python -m pip install onnxruntime==1.23.2
$modelName = 'raco_aliked_lightglue_pipeline_k512.onnx'
$model = Join-Path $root $modelName
if (-not (Test-Path $model)) {
    curl.exe --fail --location --output "${model}.download" "https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v3.0/$modelName"
    if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
    Move-Item -LiteralPath "${model}.download" -Destination $model
}
$est = Join-Path $root 'repeat-lightglue-estimates.json'
$score = Join-Path $root 'repeat-lightglue-scores.json'
python -X utf8 -B -m lab.uav_visloc_lightglue estimate --data $root --model $model --workers 2 --out $est
if ($LASTEXITCODE -ne 0) { throw 'Estimation failed.' }
$frozen = (Get-FileHash -Algorithm SHA256 $est).Hash.ToLowerInvariant()
python -X utf8 -B -m lab.uav_visloc_lightglue score --data $root --estimates $est --expected-sha256 $frozen --out $score
```

`python -X utf8 -B -m unittest discover -s tests -v` 可检查原有桌面流程，以及此实验的底图拼接、半像素坐标约定、重复图案拒绝、冻结文件校验和全帧评分分母。
