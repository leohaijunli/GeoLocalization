# GeoFusion v1.0

[RC9-E4 实验记录、数据下载与复现指南](docs/RC9_E4_zh.md) · [LTC 逐帧结果](records/rc9e/) · [测试入口](Test_RC9.cmd)

下一阶段闭环导航开发候选基线为 [RC8](docs/RC8_navigation_baseline.md)（RC7.3-Fast，标记 `baseline-rc8-candidate`）。[RC6 无岸线版本](docs/RC6_navigation_baseline.md) 保留为历史对照。

航空视觉惯性地理定位研究。新版结果由统一入口从原始航段生成。旧稿数值尚未通过新版复测。

| 目录 | 内容 |
|---|---|
| trailfix/core | PnP、地图缓存、ESKF、延迟更新及多假设模块 |
| lab/ltc | LTC 数据准备、图像匹配及评分工具 |
| experiments | 单遍闭环回放和汇总 |
| configs | 冻结参数、消融开关和已参与开发的航段 |
| tests | 合成数据与回归测试 |
| paper_draft | 中英文论文工作稿，当前表格属于旧实验 |
| archive/legacy_baseline | 旧脚本、原稿快照、旧版核心代码压缩包及说明 |
| archive/patches、archive/drafts | 历史补丁及根目录旧稿 |
| runs | 本机生成的结果，按新目录隔离各次实验 |

GeoFusion 1.1 候选版通过 `--variant shore` 启用选择性岸线更新，对照组使用 `--variant auto`。默认 full 保持原协议。

[GPU 复测与实验协议](docs/GPU_REPLAY.md)

快速检查

```powershell
python -m unittest discover -s tests -p "test_geofusion*.py"
python -m experiments.geofusion --help
```

旧版核心代码取自 Git f2951f0。旧脚本依赖当时的根目录结构，复现历史结果应在单独工作副本中恢复相应版本。
