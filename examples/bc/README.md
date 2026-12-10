# TrailFix · British Columbia 实拍素材

**Quadra Island** 用公开记录为 40–55 m 的航次做回放；**Botanical Beach** 展示另一组跨航次影像配准；**Joffre Lakes** 是可用于开场的单张真机照片。三处影像不能混用。

Guide 的 [Morice River 固定相机八字与直飞回放](GUIDE-RIGID.md)使用真实 BC 地形与**模拟相机**，另附全程视觉定位记录，不是实拍航次。

## Quadra Island：40–55 m 航次回放

[双图演示](quadra-match.png) · [2017 输入 JPEG](quadra-query-2017.jpg) · [2021 离线底图 GeoTIFF](quadra-reference-2021.tif)

[扩大范围和重叠分块测试](AREA-SWEEP.md)：整张宽图被拒，9 个子块中找到 4 个局部候选。

- **待匹配：** 2017-08-21，Annex Seastar Site，航次 `U0276`。[Hakai 数据目录](https://doi.org/10.21966/ebd6-yd93)记录为 DJI Phantom 3 Pro，任务高度 **40–55 m**；这是航次资料，不是每个单帧的实测离地高度。[Pix4D 报告](https://drive.google.com/file/d/1ZR04WBSBUVc3gIFUKY51BIGnZVgZizoq/view)记录平均 GSD 2.3 cm、847 张照片其中 846 张成功标定。输入来自[2017 公开正射影像条目 7](https://geospatial.hakai.org/ags/rest/services/RPAS/RPAS_Mosaic_RI_2017/ImageServer/7)，不是这 847 张中的某一张。它裁取约 **70 × 53 m** 的地面范围，并导出成无地理标签的普通 JPEG。
- **独立底图：** 2021-05-27，同岸线的另一次航次 `U0844`。见 [Hakai 航次目录](https://services1.arcgis.com/TLdVcW1aE8FOKj1g/arcgis/rest/services/NEWUAVSERVICE/FeatureServer/0/549?f=pjson)和[2021 公开影像条目 39](https://geospatial.hakai.org/ags/rest/services/RPAS/RPAS_Mosaic_RI_2021/ImageServer/39)。2021 年图在这次离线回放里充当预存参考，不代表在 2017 年已经可取得。
- **结果：** 30 个几何一致点；对齐残差 **0.70 px RMS**；有效匹配点包围的面积占输入图 **10.9%**。这仅是局部配准候选，不能外推到其余区域。桌面导入接口返回同一结果，不自动生成坐标。未使用 DEM，没有独立实测地面点真值。
- **拒绝对照：** 同一输入对 2025-04-29 同岸线底图 `U1335`，三个图像尺度通过描述子初筛并去重后分别只有 9、14、3 对，低于进入几何拟合所需的 20 对；所以不输出位置。2024-06-21 和 2021-09-16 的对照也未被接受。科罗拉多错区域底图同样拒绝。没有修改匹配门槛。

两份 Quadra 导出的区域都是 EPSG:3153 `(1055712,566859,1055836,566997)`，1240 × 1380 像素（0.10 m/px）；2017 图裁窗为 `(列 130, 行 245, 宽 700, 高 530)`。算法没有使用 2017 源影像的地理变换；它只在配准后用于比对是否落到同一块岩滩，而非提供独立测量真值。数据署名：Hakai Institute / Hakai Geospatial，见上述 Quadra 数据集及 William McInnes、Keith Holmes、Hakai Geospatial 的 [Rocky Intertidal RPAS Mapping Project](https://doi.org/10.21966/mc7v-dx06)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。这里对公开原件做了裁剪、RGB 导出、有效区掩膜和匹配标注。

**低空单帧仍待验证。** 用这套数据可以展示来自 40–55 m 航次的影像局部匹配，不能证明徒步者一张未正射的 40–55 m 照片也能定位。原始单帧未找到直链；如需补严，可用 [Hakai 数据申请入口](https://hecate.hakai.org/auth/access-request.php?ref=https://doi.org/10.21966/ebd6-yd93)索取 `U0276` 的原图和飞行日志。亦可在获准场地另拍真实单帧，按实际离地高度分档验证，并把照片 GPS 和地面真值留在匹配输入之外。

## Joffre Lakes：单张真机俯拍

[`joffre-lakes-drone.jpg`](joffre-lakes-drone.jpg) 是 Chris Montgomery 的 **Rocky lake shore**，摄于 2016 年 9 月。画面包括绿松石色湖水、岩石岸线及树林，适合作为“徒步者无人机看到什么”的开场素材。Wikimedia Commons 的文件元数据记录了 `DJI FC300S`；随附的是[作者发布页](https://unsplash.com/photos/l4ut3OqP-UM)的同尺寸发行版本（3542 × 2655），不是相机原始文件，不添加图形或模拟标记。[来源及 CC0 记录](https://commons.wikimedia.org/wiki/File:Rocky_lake_shore_(Unsplash).jpg)。Commons 页面日期为 9 月 30 日，存档 EXIF 拍摄日期为 9 月 10 日；本例只标到月份。

目前没有为这张照片取得并验证同地的独立高分辨率正射底图，**不要把它当成已定位案例**。摄影位置标签不是画面中某个地面点的真值。

## Botanical Beach：两次真实无人机测绘

地点是温哥华岛 Port Renfrew 附近的 Botanical Beach（[Juan de Fuca Provincial Park](https://bcparks.ca/juan-de-fuca-park/)）。影像来源：William McInnes、Keith Holmes、Hakai Geospatial（Hakai Institute），[Rocky Intertidal RPAS Mapping Project](https://doi.org/10.21966/mc7v-dx06)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

| 角色 | 测绘日期 | 数据源 |
|---|---|---|
| 离线正射底图 | 2025-06-25 | [2025 ImageServer](https://geospatial.hakai.org/ags/rest/services/RPAS/Rocky_Intertidal_orthos_2025/ImageServer)，`VanIsle_Botanical_mos_U1364`，OBJECTID `2224` |
| 待匹配影像 | 2026-08-12 | [2026 ImageServer](https://geospatial.hakai.org/ags/rest/services/RPAS/Rocky_Intertidal_orthos_2026/ImageServer)，`Botanical_20260812_georef_mos_U1547`，OBJECTID `2666` |

2026 年输入图是从其独立航次的**实拍正射拼接图裁下并导出为普通 JPEG**。它不是 2025 年底图的合成变换，也不是无人机相机的一张原始照片。公开影像条目及 Hakai 的航次索引均未给出这两个航次的离地高度；导出像素间距也不能用来反推高度。这个例子用于检查跨航次影像的地标匹配；它并不验证机载单帧定位精度，也不是实际救援记录。

| 文件 | 导入方式 |
|---|---|
| [`botanical-query-2026.jpg`](botanical-query-2026.jpg) | 航拍照片输入；GSD 0.10 m 的正射裁图，740 × 640 px，不含 GPS/地理标签。 |
| [`botanical-reference-2025.tif`](botanical-reference-2025.tif) | 正射底图输入；1160 × 1020 px、EPSG:3153、0.10 m 导出像素间距，保留底图坐标与有效覆盖掩膜。 |

在 TrailFix 选择「导入自己的资料」→「匹配到离线底图」，可查看地标叠加。不标记为真人、不填写求救确认。当前匹配为 **387 个一致点**，对齐残差 **0.59 像素 RMS**；把底图换成科罗拉多旧示例时拒绝匹配。这些是本例的图像配准结果，不是绝对定位精度。底图导出区域为 `(1114774,391192,1114890,391294)`；2026 航次从同一导出范围内裁取 `(列 200, 行 155, 宽 740, 高 640)` 的窗口；匹配只传入 JPEG 像素和已知区域的底图，不传入 2026 年源影像坐标变换。

## 离线复现

双击 TrailFix 启动器，手动导入各案例对应的 JPEG 和 GeoTIFF，不选 DEM。也可以在 `trailfix-desktop` 中运行：

```powershell
$python = Join-Path $env:LOCALAPPDATA 'TrailFix\desktop-venv\Scripts\python.exe'
& $python -X utf8 -B examples/bc/verify.py quadra
& $python -X utf8 -B examples/bc/verify.py botanical
```

[Botanical Beach 双图演示](botanical-match.png) · [桌面原型说明](../../README.md)
