# 数据集与获取说明

|资源|用途|下载参数与边界|
|---|---|---|
|[LTC](https://cvgvm24.cit.tum.de/)|首篇主实验，人工地表、森林、水域及同区域重访|ltc 读取现有 inputs.json，只下载对应相机分卷。标定、IMU、INS、地图和 DSM 沿用项目缓存。|
|[Batvik Seasonal Dataset](https://acl.mit.edu/SOS-Match/)|第二篇候选，芬兰海岸重复航线|[batvik 数据](https://www.dropbox.com/scl/fo/he8rq4ucgywmoha2y95zp/h?dl=0&rlkey=cwt7q9whl4koelo4raiaptlfg)与 [batvik-loader 读取代码](https://github.com/mit-acl/Batvik-seasonal-dataset-loader)分开下载。先核查时间同步、真值、相机外参、IMU及地图可用性，再决定是否做完整融合。|
|[GCG2016](https://cdn.proj.org/de_bkg_gcg2016.tif)|德国 LTC 三维位置评价|geoid 校验项目固定 SHA-256。仅用于高程基准转换。|

每次实验记录区域、子区域、采集年月、地图年月与哈希、帧号、数据版本及授权条件。跨季节单列同一地理范围、固定参考地图的不同月份，不把不同森林拼成季节对照。
## Båtvik 资源下载清单

[MIT SOS-Match 项目页](https://acl.mit.edu/SOS-Match/) · [论文](https://arxiv.org/abs/2401.04791) · [读取代码说明](https://github.com/mit-acl/Batvik-seasonal-dataset-loader)

| 资源 | 文件直链 | 目录标注大小 | 脚本参数 |
|---|---|---:|---|
| 芬兰海岸同航线六次实飞记录 | [batvik.zip](https://www.dropbox.com/scl/fo/he8rq4ucgywmoha2y95zp/h?dl=1&rlkey=cwt7q9whl4koelo4raiaptlfg) | 待确认 | `batvik` |
| MIT 数据读取与绘图代码 | [batvik-loader.zip](https://codeload.github.com/mit-acl/Batvik-seasonal-dataset-loader/zip/refs/heads/main) | 待确认 | `batvik-loader` |
| 2 m 地面高程模型 | [K4224H.tif](https://www.nic.funet.fi/index/geodata/mml/dem2m/2008_latest/K4/K42/K4224H.tif) | 约 17 MB | `batvik-dem` |
| 彩色正射影像（2024 年目录） | [K4224H.jp2](https://www.nic.funet.fi/pub/sci/geo/geodata/mml/orto/normal_color_3067/mara_v_25000_50/2024/K42/02m/1/K4224H.jp2) | 约 96 MB | `batvik-ortho` |

2026-12-26 核查记录：已确认发布入口及地图目录条目。本机 DNS 解析失败，四项资源均未完成下载和本地完整性校验。表中 ZIP 文件名为脚本保存名。

在仓库根目录运行 [download.py](download.py)。将示例目录替换为实际数据盘路径，省略 `--fetch` 可预览链接。

```powershell
python research/download.py batvik batvik-loader batvik-dem batvik-ortho --dest D:/GeoData --fetch
```

## Båtvik 接入 RC5 的核查清单

MIT 仓库 README 确认同一路线有 6 次不同季节实飞，包含相机影像、地理参考位姿、原始 IMU、下视激光测距和气压计数据。GitHub 提供解析与绘图脚本，实飞记录由 Dropbox 分发。

1. 按官方标定将高分辨率影像缩放至 960×540，逐航次检查时间戳抖动和图像与 IMU 的同步。
2. 核对云台相对机体的时变姿态和外参。参考位置来自非 RTK GPS，参考姿态来自飞控 EKF 和云台编码器。避免将参考位姿同时用于算法输入与独立评分。
3. K4224H 图幅可从芬兰 FUNET 目录获取 [2 m DEM](https://www.nic.funet.fi/index/geodata/mml/dem2m/2008_latest/K4/K42/K4224H.tif) 和 [2024 年目录下的彩色正射影像](https://www.nic.funet.fi/pub/sci/geo/geodata/mml/orto/normal_color_3067/mara_v_25000_50/2024/K42/02m/1/K4224H.jp2)。脚本使用 rasterio 检查 EPSG:3067、波段与抽样像素。实测前确认航迹覆盖和垂直基准。地面 DEM 不含树冠和建筑高度，不能直接充当 LTC 的 DSM。
4. 按航次报告误差、召回率与失锁情况，单独说明参考精度限制，不与 LTC 的米级结果直接排名。

