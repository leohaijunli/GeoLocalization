# GeoFusion 1.1-rc3 单块解保护

通过 --variant anchor 启用。rc2 仍为 shore_route。保留前帧先验和 rc2 的岸线分支。配置摘要发生变化，正式评估应重新冻结协议。

## 选择规则

常规视觉定位中，先按原规则评估候选。如果存在严格通过几何验证的单地图块解，且最佳单块解达到已有的 60 内点门限，检查单块候选与所有候选各自是否存在歧义。任一集合存在歧义则继续原有多候选处理。否则，只有当最佳合并解的中位重投影误差更低且凸包覆盖率不下降时，才继续原有多候选融合。其余情况仅提交最佳单块解。该规则没有新增数值门限。两种解的误差来自各自的内点集合，不能视作独立验证。

## 13 秒开发航段消融

每种策略重新求解 PnP 并运行因果先验和 ESKF。复用同一批 CPU 网络匹配结果，实际检索的地图窗口随先验变化。误差单位为米。

|策略|城市 RMSE|郊区 RMSE|
|---|---:|---:|
|rc2|3.009|4.172|
|仅最佳可靠单块|1.999|2.918|
|多个严格单块|2.979|4.449|
|rc3 重投影与覆盖率保护|2.077|2.668|

城市和郊区实际调用的匹配对数从 316 和 336 降到 176 和 136。缓存回放耗时不能用于估算在线速度。夏季森林 forest02 的 RMSE 从 3.904 升至 3.926，最大误差从 12.56 降至 6.69。秋季郊区 RMSE 从 2.864 升至 3.078，冬季郊区从 3.647 降至 2.861。

13 秒组汇总 RMSE 为 6.52，10 米内 61/70。11 秒组为 7.44，10 米内 38/60。无输出计入达标率分母，RMSE 仅使用有效输出。两个组部分影像重复，分别统计。三段复用网络匹配并重新求解，两段完整重跑，五段沿用 rc2。详见 runs/real/rc3_comparison.csv 的 source 列。夏季森林 11 秒航段仍无输出。本批样本用于策略选择，不宜作为独立泛化证据。

## GPU 复测

在项目根目录配置好 GPU 环境并使用新输出目录。离线精度测试使用下列命令。在线时延测试另开输出目录并去掉 --delay 0。

~~~powershell
$py = ".\.venv-gpu\Scripts\python.exe"
$cache = "D:\LTC\cache"
$models = "D:\LTC\models"
& $py -m experiments.geofusion --device cuda --models $models --check
$common = @("--device","cuda","--models",$models,"--cache",$cache,"--variant","shore_route","--variant","anchor","--delay","0","--out","runs/gpu_rc3")
& $py -m experiments.geofusion @common --assets lab/ltc/stage11_assets --case urban01 --case suburb01 --case forest02 --case forest-repeat --case random-water01
& $py -m experiments.geofusion @common --assets "$cache/long_assets" --limit 12 --case forest_long_31s --case forest_summer_11s --case suburb_long_31s --case suburb_summer_11s --case suburb_winter_11s
& $py -m experiments.summary runs/gpu_rc3
~~~
