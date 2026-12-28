# GeoFusion 1.1-rc5 受限方向的多帧地图修正

选择 --variant subspace。对照组为 rc4 的 memory 与 rc5 的 window。旧版入口保留。

## 方法

仅在绝对地图定位无解、没有其他候选且 ESKF 先验有效时收集稀疏匹配。使用原来的 4 秒初始化窗口作为最长记忆时间，按查询像素及地图位置去重，并在先验投影附近筛选。常规定位成功、历史过期或其他更新冲突时废弃旧证据。

窗口达到至少两帧、当前帧至少两个支持点、合计至少八个不同的 5 米地图网格后，从最早的状态快照重放 IMU 与像素观测。通过 ESKF 顺序更新将过去的线性化约束压缩入后验均值及协方差。每批匹配只消费一次。这里使用一阶线性化，未实现迭代式全状态因子图平滑。

window 要求四格覆盖及 10% 凸包面积。subspace 在覆盖不足时对白化观测雅可比进行奇异值分解，仅在奇异值大于 1 的方向使用观测信息。保留残差、深度和状态增量检查。局部修正不刷新上一次完整定位的时间。投影残差在同一批点上验证，不能替代独立验证。

## 夏季开发航段结果

CPU 复用原图网络匹配点，重新求解闭环定位。固定零延迟，INS 事后评分，单位为米。

| 航段和策略 | 有效输出 | 10 米内 | RMSE | P95 | 最大误差 |
|---|---:|---:|---:|---:|---:|
| 森林 memory | 9/12 | 0/12 | 12.29 | 14.47 | 15.13 |
| 森林 window | 9/12 | 0/12 | 12.29 | 14.47 | 15.13 |
| 森林 subspace | 9/12 | 6/12 | 9.78 | 12.35 | 12.76 |
| 郊区三种策略 | 12/12 | 5/12 | 11.77 | 17.58 | 19.30 |

森林在第 3 秒初始化。第 4 秒和第 5 秒分别提供 10 个与 2 个筛选后的点，第 5 秒完成一次局部更新。后续没有新的校正，第 11 秒误差回升到 11.74 米。郊区没有触发新分支。两段都参与了开发，尚未验证跨航迹泛化与 GPU 实时性能。按全部查询帧计算达标率，按有效输出计算误差。

## 复测

~~~powershell
$py = ".\.venv-gpu\Scripts\python.exe"
$cache = "D:\LTC\cache"
$models = "D:\LTC\models"
& $py -m experiments.geofusion --device cuda --models $models --check
& $py -m experiments.geofusion --device cuda --models $models --cache $cache --assets "$cache/long_assets" --case forest_summer_11s --case suburb_summer_11s --variant memory --variant window --variant subspace --delay 0 --out runs/gpu_rc5
& $py -m experiments.summary runs/gpu_rc5
~~~

实际时延实验去掉 --delay 0 并指定新目录。正式评价还应独立复跑冬季森林、城市、岸线及更长航段。
