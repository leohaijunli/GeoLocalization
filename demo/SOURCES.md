# 随附离线示例：美国科罗拉多州 Boulder Valley Ranch 一带

这不是一次真实的无人机实飞或救援。底图和高程是真实、公开的美国政府地理数据；`frame.jpg` 是从**同一张底图**裁剪、加轻度透视/颜色变化后合成的照片，橙点是模拟的可见地面标记，并不是有人在该位置求救。`scenario.json` 中的基准位置来自合成变换和 GeoTIFF 地理变换，不是独立测量。

| 文件 | 来源 / 处理 |
|---|---|
| `ortho.tif` | USDA FSA National Agriculture Imagery Program (NAIP)，由 [USGS The National Map](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer) 提供；保留 RGB 三波段并重压缩。美国政府影像；请保留署名。输出栅格间距 0.8 m，不代表原始数据精度。 |
| `dem.tif` | U.S. Geological Survey, [3DEP Elevation Service](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer)；美国政府公开数据。导出至 5 m 栅格；当地高程单位米，垂直基准 NAVD88（[USGS 说明](https://www.usgs.gov/faqs/what-projection-horizontal-datum-vertical-datum-and-resolution-a-usgs-digital-elevation-model)）。 |

两份资料获取于 2026-12-10。使用服务端导出的 EPSG:32613 地理坐标；范围为 `478617,4435612,479977,4436652`（西、南、东、北）。未核验底图每个像元的原始采集日期，获取日期不是影像拍摄日期。

- [原始底图导出，1700 × 1300](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage?bbox=478617%2C4435612%2C479977%2C4436652&bboxSR=32613&imageSR=32613&format=tiff&f=image&adjustAspectRatio=false&size=1700%2C1300)
- [原始 DEM 导出，272 × 208](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?bbox=478617%2C4435612%2C479977%2C4436652&bboxSR=32613&imageSR=32613&format=tiff&f=image&adjustAspectRatio=false&size=272%2C208&pixelType=F32&interpolation=RSP_BilinearInterpolation)

应用读取已随附的本地文件，不会访问上述服务。若要重建，单独下载两个原始 GeoTIFF，再运行 `python prepare_demo.py <ortho.tif> <dem.tif> --output <空目录>`。在线服务会更新底图，重新下载结果未必与随附版本逐像元相同。

## Sync Lite 回放示例（Botanical Beach，BC）

- `sync-simulated-playback.mp4` 是确定性生成的 8 秒 **模拟素材**。用 `examples/bc/botanical-query-2026.jpg` 做缓慢移窗，并插入故意空白段；最后留下一个没有相邻支持的清晰抽样帧。
- 参考是另一次采集的 `examples/bc/botanical-reference-2025.tif`，不是生成视频的源图。两份真实正射影像来自 William McInnes、Keith Holmes、Hakai Geospatial（Hakai Institute），[Rocky Intertidal RPAS Mapping Project](https://doi.org/10.21966/mc7v-dx06)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，见 [BC 资料来源与处理方法](../examples/bc/README.md)。视频的裁切、移窗和空白为后期生成，不代表真实相机运动。
- 从项目目录运行 `python prepare_sync_demo.py <一个不存在的.mp4路径>` 可复现内容；OpenCV 编码器版本差异可能改变文件字节。没有随附真实 BC 飞行录像；请勿把这段素材引用为实飞证据或求救位置。

## English three-view demonstration

- [`straight-flight-three-view.en.mp4`](straight-flight-three-view.en.mp4) shows the Morice River straight-flight simulation in three synchronized panels: onboard camera, north-up basemap and visual track, and the map-registered video. It has English on-screen captions and no audio. It is 1920 × 1080, H.264, 24 fps, 720 frames, and 30 seconds long.
- The video uses the bundled straight-flight clip, its 1 Hz visual observations and tracked landmark pairs, the original basemap, and the verified north-up overlay. See [scene sources and attribution](../examples/bc/GUIDE-RIGID.md) and [the verification manifest](straight-flight-three-view.en.json). New Graph Environment and contributors supplied the orthophoto and terrain under CC BY 4.0. No outside real-flight footage is included.
- From the repository root, regenerate with `python -m lab.guide_demo_video --out <new-mp4-path> --ffmpeg <local-FFmpeg-with-libx264>`. The output manifest records source video fingerprints and the caption intervals.
- [`straight-flight-three-view-all-links.en.mp4`](straight-flight-three-view-all-links.en.mp4) keeps four colored correspondence lines visible throughout the same 30-second replay. It reuses the existing 1 Hz map matches and intervening tracked landmarks; it does not change the localization results. Add `--continuous-links` when regenerating this cut. The [all-frames manifest](straight-flight-three-view-all-links.en.json) records verification of the links in all 720 encoded frames.

## AMvalley01 real-flight research replay

- [`amvalley01-three-view.en.mp4`](amvalley01-three-view.en.mp4) is a separate real-flight cut using UAVScenes' AMvalley01 and AMvalley02 keyframes from HKU's MARS-LVIG. See [attribution, license, and replay protocol](AMVALLEY01.md) and the [video verification manifest](amvalley01-three-view.en.json). Only the edited, attributed replay is bundled; the source dataset and tracking and scoring logs are not redistributed.

## Leaving the City (LTC)

The four LTC replay videos, attribution, and scoring links are in the [LTC experiment folder](../lab/ltc/README.md).
