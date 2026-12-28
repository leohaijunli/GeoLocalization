# RC6 闭环导航开发基线

RC6 沿用 RC5 subspace 的闭环算法，关闭全局岸线搜索（route）及局部岸线修正（shoreline）。单帧评测仍使用 experiments.rc6。闭环入口直接读取 [固定配置和逐帧误差](../configs/rc6_navigation.json)，不随 RC5 参数编辑改变。

基准来自 runs/real/ablation_rc5_v1/no_shore 的三份原始输出。原记录保留 RC5 版本标记，配置仅更新版本和变体名称。每段 32 帧，CPU 单线程，模拟延迟 0 秒。frames 每行依次为帧号、微秒时间戳和融合水平误差（米）。

| LTC 片段 | RMSE（米） | 最大水平偏差（米） |
|---|---:|---:|
| water_long_31s | 6.599195 | 12.365212 |
| forest_long_31s | 5.451608 | 13.826900 |
| suburb_long_31s | 2.636470 | 6.137494 |

## 下一阶段验收

在相同数据、参考轨迹、模型、执行提供程序、帧序列和延迟下，保留 96 帧有效输出。水域 RMSE 必须严格下降，每段最大水平偏差均不得增加。比较使用逐帧未舍入值。森林和郊区 RMSE 同时报告，供复核。通过检查后仍需在独立水域片段验证泛化能力。

## 运行与复核

从项目根目录执行。第一条核验本机原始消融文件。第二条重跑 RC6，输出到 runs/real/full_validation/rc6_no_shore，已有文件不会覆盖。第三条评估独立候选目录，每个场景使用同名 JSON。原样重跑的基线不会满足严格改善条件。

```powershell
.venv/Scripts/python.exe -m experiments.check_rc6 --verify-source
.venv/Scripts/python.exe -m experiments.rc6_navigation "$HOME/AppData/Local/Temp/opencode/trailfix-ltc"
.venv/Scripts/python.exe -m experiments.check_rc6 --candidate runs/real/full_validation/candidate
```
