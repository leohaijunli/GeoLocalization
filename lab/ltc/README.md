# Leaving the City（LTC）实飞回放

这里集中存放本项目基于 [Leaving the City](https://ltc.cvg.cit.tum.de/) 的离线研究代码、冻结结果和成片。四段视频回放的是真实飞行采集数据，不是飞行器运动仿真，也不接入飞控。

| 位置 | 内容 |
| --- | --- |
| [技术说明](TECHNICAL.md) | 飞行高度与速度、地图来源和精度、相机与 IMU、采集平台、算法及代码入口、公开研究对照 |
| [实验模块](./) | `ltc_*.py`：数据准备、地图匹配、视觉／IMU 融合、评分与回放渲染 |
| [`results/`](results/) | 冻结的输入指纹、匹配证据、轨迹、评分与飞行参数表 |
| [`demo/`](demo/LTC-REPLAY.md) | 森林、郊区、市区、水域四段 MP4，以及与结果配对的 SHA-256 清单 |

历史对照：[森林首测](LTC-FOREST.md) · [森林续测](LTC-FOREST-MORE.md) · [地形对照](LTC-TERRAINS.md) · [PnP 内点门槛](LTC-PNP.md) · [岸线与稳健融合](LTC-WATER-LANDMARK.md)。

从仓库根目录用 `python -m lab.ltc.<模块名>` 运行。程序默认从 `lab/ltc/results/` 读取已冻结结果；原始 LTC、地图、模型及 INS 切片仍由用户保存在 `--cache` 指定的本地目录，不随仓库分发。实验依赖与下载步骤见[森林首测复现](LTC-FOREST.md#复现入口)；通用文件指纹、匹配常量和项目测试仍复用仓库中的共享代码。
