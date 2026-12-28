# RC9-A　LTC 原始帧跟踪试验

## 水域快速运行

在项目根目录双击 `Download_RC9_LTC_50Hz.cmd`。脚本以前台方式从 LTC 官方 ZIP 分段读取实拍 PNG，验证通过后按 10 Hz 回放。网络中断时可以再次运行。已有水域 32 个原始关键帧继续使用 RC8 数据目录，新增帧位于 `runs/rc9a/frames/2022-02-23-11-45-35/`。水域帧号 75100 至 76650，含首尾。共 1551 帧，从中每 5 帧取 1 帧得到 311 帧，310 个间隔。

源文件见 [LTC 原始影像目录](https://ltc.cvg.cit.tum.de/2022-02-23-11-45-35/images/)，水域使用编号 00003。需支持 HTTP 206 字节范围请求。脚本也可以读取 Downloads 中同名完整 ZIP。用中央目录的成员大小检查空间，只写入缺失的 PNG。CRC 与已知关键帧核对后逐个检查下载成员，保存新增帧 SHA-256。禁止插帧和合成图像。

## 复现

使用项目虚拟环境，在项目根目录运行。第一步仅在尚未提取对应点或需要重新核对时执行。

```powershell
.\.venv\Scripts\python.exe -m experiments.rc9_capture --case water_long_31s
.\.venv\Scripts\python.exe -m experiments.rc9a --fetch --case water_long_31s --hz 50
.\.venv\Scripts\python.exe -m experiments.rc9a --case water_long_31s --hz 10
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_rc9_ltc.py
```

同一批图片可选 1、5、10、25、50 Hz。使用 camera.csv 真实时间戳。每秒只在 RC8 已接受且记录有相机位姿时重建对应点。多假设时用视觉主候选作几何筛选，可能与融合器选中的候选不同。保留前后向一致的 LK 轨迹，在原 DSM 上按严格 PnP 门槛求解。跟踪失败后等待下个关键帧，每秒重置，下一关键帧的跟踪预测在读入其地图解前完成。

输出文件位于 `runs/rc9a/`。分母包括无锚点和失败时刻。三维误差只统计有解的相机位置。tracking_ms 仅覆盖光流与几何求解调用，包含直接跳过的时刻。此阶段为独立视觉诊断，未将重复地图约束送回 ESKF，不代表融合导航精度或端到端处理速度。RC8 保留原始算法和评价标准。
