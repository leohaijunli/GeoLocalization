# GeoFusion 1.1-rc2 水域定位验证

运行时显式选择 `--variant shore_route`。保留 `shore` 为 rc1 对照，默认 `full` 不变。跨版本复现时请保留配置文件副本，原冻结协议的配置摘要与新增变体后的文件不同。

## 决策过程

逐帧使用旧版 0.35 低纹理比例阈值，要求当前图像有连通水陆区域且地图有可用边界。满足条件时全局搜索旋转和地图窗口，在候选截断前复用 Stage 13 的岸线几何与掩膜验证。通过后按单次标量质量观测进入惯性融合。全局岸线搜索不由前帧先验裁剪。未通过时回退到 rc1，保留前帧先验、自适应搜索和信息矩阵。该路径可能重复推理，实时性能待验证。

## 对外位置精度

在 random-water01 的 14 帧真实影像上重新执行 CPU 匹配、IMU 传播与融合，回放固定延迟为 0。INS 只用于事后评分。12 帧采用岸线解，75500 和 75650 回退。14 帧全部输出。

| 方法 | RMSE (m) | P95 (m) | 最大误差 (m) | 10 m 内 |
|---|---:|---:|---:|---:|
| Stage 13 历史记录 | 13.53 | 20.15 | 23.60 | 5/14 |
| rc1 | 19.38 | 27.82 | 30.38 | 2/14 |
| rc2 | 11.82 | 18.20 | 18.29 | 7/14 |

仅重排 rc1 已截断的候选，固定观测回放得到 20.44 m，故未启用该实验策略。rc2 在第 3 至 5 秒误差仍高于 rc1，其中第 4 秒由 4.39 m 增至 13.62 m。该航迹参与版本选择，需在独立水域上复核。

其余 9 条航迹 116 帧逐帧检查均未达到分支门限，沿用 rc1 的历史输出。以此估算 5 条 13 秒航迹合并 RMSE 为 6.74 m，有效输出 69/70，10 m 内 60/70。城市、郊区及夏季森林的原有问题仍在。11 秒组单独统计，避免与 13 秒组重复计数。

## GPU 复核

在项目根目录使用已安装 CUDA 版依赖的 Python，替换本机路径。输出目录应为新目录。

~~~powershell
$cache = "D:\LTC\cache"
$models = "D:\LTC\models"
$py = ".\.venv-gpu\Scripts\python.exe"
& $py -m experiments.geofusion --models $models --device cuda --check
& $py -m experiments.geofusion --device cuda --models $models --cache $cache --assets lab/ltc/stage11_assets --case random-water01 --case forest-repeat --case forest02 --case urban01 --case suburb01 --variant shore --variant shore_route --delay 0 --out runs/gpu_rc2
& $py -m experiments.summary runs/gpu_rc2
~~~

实测在线延迟时去掉 --delay 0，另用新目录。--resume-landmarks 只适用于未冻结且固定延迟的回放，仅复用与状态无关的全局岸线观测，仍需从头传播 IMU。复用过的航段不统计运行速度。
