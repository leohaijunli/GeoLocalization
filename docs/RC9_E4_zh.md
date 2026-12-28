# RC9-E4 启动姿态约束实验与复现指南

本轮只使用 LTC。目标是检查启动期姿态约束能否同时降低水域和森林的三维误差。E4-B 在两段航迹上均优于 E3-B，但森林峰值仍高于早期 E2。现有证据不足以把它定为跨季节通用方案。

## 1　复核与重跑

在仓库根目录打开 Windows PowerShell。仅核对归档需要 Python 标准库，运行 `python -m experiments.verify_rc9_records` 即可。程序校验 [SHA-256 清单](../records/rc9e/sha256.json)，核对三种方法的帧号和时间戳，从 ENU 误差重新计算 30 Hz 三维 RMSE、峰值、P95、10 m 达标帧数，并核对匹配缓存缺失数。

完整测试及 CPU 重跑使用 Python 3.13。已有虚拟环境可跳过创建步骤。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/common.txt onnxruntime==1.23.2
.\Test_RC9.cmd
.\Download_RC9_E4.cmd --case both
.\.venv\Scripts\python.exe -m experiments.rc9_reproduce check --case both
.\Run_RC9_E4_Live.cmd --case water --variant E4-B
.\Run_RC9_E4_Live.cmd --case both --variant all
```

最后两行任选其一。单段可选 water 或 forest，算法可选 E3-B、E4-A、E4-B。测试脚本先校验记录，再运行 test_rc9*.py。缺少本地数据、历史缓存或 E1 指定 DLL 时，部分测试会跳过。仅验证已有数据可将 check 改成 check-data，跳过模型检查。

下载入口见 [rc9_reproduce.py](../experiments/rc9_reproduce.py) 和 [ltc_long_download.py](../experiments/ltc_long_download.py)。从 [LTC 航次](https://ltc.cvg.cit.tum.de/2022-02-23-11-45-35/) 获取标定、时间戳、IMU、INS 和相机帧。按范围读取远程 ZIP，另取 NRW 正射图和表面高程、[高程转换格网](https://cdn.proj.org/de_bkg_gcg2016.tif) 以及 RaCo-ALIKED 和 LightGlue 的 ONNX 权重。模型地址和校验值见 [matcher.py](../trailfix/core/matcher.py)。下载中断后重跑相同命令，已校验的文件会复用。水域只取 31 秒所需范围。

原始数据和模型保存在 LTC_Long，格网在 runs/rc8_3d。新运行结果写入 runs/rc9_live/航段/算法，重复运行前请备份该目录。历史 Run_RC9_E4.cmd 依赖冻结文件和已有匹配缓存。Live 入口允许重新计算缺失匹配，结果可能变化。请保留新 protocol.json 并分开报告。

## 2　输入和控制变量

| 航段 | 50 Hz 原始帧编号（含两端） | 原图 | 30 Hz 评估帧 | 1 Hz 地图时刻 | 参考航程 |
|---|---|---:|---:|---:|---:|
| 冬季森林 65 s | 109200–112450 | 3251 | 1951 | 66 | 2323.60 m |
| 冬季水域 31 s | 75100–76650 | 1551 | 931 | 32 | 1289.75 m |

同一航次、同一特征模型和几何验证配置。由 50 Hz 实拍图按时间选取约 30 Hz 图像，光流维护像素与地图点的对应，逐帧尝试 PnP。200 Hz IMU 用于递推。姿态仅用初始 INS 四元数，后续 INS 用于评分。用起飞前 120 s 估计陀螺零偏，三轴约为 −0.00703250、−0.00508202、0.00388553 rad/s。航程按参考轨迹累计，不能外推为持续无 GNSS 极限。

- E2 为历史 Madgwick 参照，冻结参数见 [rc9e1.json](../configs/rc9e1.json)。
- [E3-B](../experiments/rc9e3.py) 使用单一 ESKF，作为本轮基线。
- [E4-A](../experiments/rc9e4.py) 从初始姿态传播，在前 5 s 给 PnP 加固定姿态先验。横滚、俯仰、航向标准差分别为 0.1°、0.1°、1°。
- E4-B 使用相同初始标准差，残余陀螺零偏标准差取 0.08°/s。按 IMU 噪声传播协方差，姿态标准差除以 cos(πt/20)，t 以秒计。到 10 s 撤销先验。先验和后端使用同一 IMU，未显式补偿相关性。

## 3　结果与定位诊断

主表使用 30 Hz 导航输出。每帧误差为东、北、天三个位置误差的欧氏范数，RMSE 为误差平方均值的平方根，峰值取全段最大值。水平 CEP 仅使用东、北分量。单位均为米。

| 算法 | 森林 RMSE | 森林峰值 | 水域 RMSE | 水域峰值 |
|---|---:|---:|---:|---:|
| E2 历史参照 | 2.98 | 6.53 | 8.05 | 13.68 |
| E3-B | 4.03 | 13.31 | 4.28 | 9.04 |
| E4-A | 4.18 | 14.22 | 4.15 | 8.88 |
| E4-B | 3.68 | 11.82 | 3.83 | 6.73 |

E4-B 的 10 m 达标数为森林 1922/1951，水域 931/931。按 200 Hz 递推时刻另算，森林 RMSE 与峰值为 3.685 和 11.948 m，水域约为 3.837 和 6.783 m。比较时需保持采样网格一致。地图关键帧相机误差与融合后的机体误差也应分开。

森林前 5 s 的 RMSE 从 E3-B 的 6.27 降到 2.58 m，5–10 s 从 8.44 降到 8.00 m，10 s 以后从 3.02 变为 3.09 m。主要收益集中在启动期。约 6 s 的地图关键帧相机误差为 11.81 m，更新后机体误差从 4.09 升到 8.75 m，6.96 s 达到 11.82 m。下一步应检查该次观测的接受条件。

森林 E3-B、E4-A、E4-B 分别缺失 8、44、19 次缓存匹配，水域均为零。缺失次数按匹配请求统计。仅比较 62 个缓存完整的共同地图时刻，森林 E3-B 与 E4-B 的 RMSE 分别为 3.60、3.29 m。重复使用同一航次和缓存差异限制了归因。森林 E4-B 的有效 PnP 更新约 14.4 Hz，离线吞吐约 8.21 帧/s。30 Hz 评估频率和 200 Hz 递推频率均不能代表实机吞吐。

## 4　原始记录索引

| 航段 | 三轴、分位数、达标率、可用率与延迟 | 启动分段 | 逐帧对比 |
|---|---|---|---|
| 森林 | [指标](../records/rc9e/forest_winter_65s/e4_metrics.csv) | [分段](../records/rc9e/forest_winter_65s/e4_segments.csv) | [逐帧](../records/rc9e/forest_winter_65s/e4_frames.csv) |
| 水域 | [指标](../records/rc9e/water_long_31s/e4_metrics.csv) | [分段](../records/rc9e/water_long_31s/e4_segments.csv) | [逐帧](../records/rc9e/water_long_31s/e4_frames.csv) |

另见 [森林启动检查](../records/rc9e/forest_winter_65s/e4_startup_check.csv) 和 [Madgwick 对照](../records/rc9e/madgwick_navigation.csv)。每个算法子目录保留轨迹、姿态审计和分项结果。归档不含航拍原图、地图栅格、模型或本机编译的 DLL。
