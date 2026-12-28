# GeoFusion GPU 复测与实验协议

以下命令在项目根目录使用 PowerShell 执行。目录以本机数据位置为准。主链路使用 ONNX Runtime，旧版 PyTorch 对照实验需要单独的依赖环境。

## RC8 前台运行

项目根目录的 `Setup_RC8_GPU.cmd` 创建独立环境并用两个模型做一次自检。首次安装需要访问 Python 包源。脚本在 Windows 检测到 NVIDIA 驱动的 nvcuda.dll 时默认选 CUDA，否则选 DirectML。需要指定设备时，在同一个 PowerShell 窗口用 `$env:RC8_DEVICE="dml"` 或 `$env:RC8_DEVICE="cuda"` 后再启动。DirectML 使用 `.venv-dml`，CUDA 使用 `.venv-gpu`。两个环境均与原有的 CPU 环境隔离。

| 入口 | 操作 |
|---|---|
| `Setup_RC8_GPU.cmd` | 安装依赖，核对模型哈希，在运行记录中检查两个模型是否均有 GPU 计算节点 |
| `Run_RC8_GPU.cmd` | 默认运行冬季水域 31 秒，共 32 帧 |
| `Run_RC8_GPU.cmd --check` | 只做模型预热与设备检查，不读航段 |
| `Run_RC8_LTC_65s_GPU.cmd` | 运行冬季森林 65 秒，需先用 `Download_RC8_LTC_65s.cmd` 准备好 66 帧和参考轨迹 |

迁移到另一台电脑时，将两个 ONNX 模型、航段子目录和 `long_assets` 放在同一个缓存根目录中。默认位置为 `%USERPROFILE%\AppData\Local\Temp\opencode\trailfix-ltc`。可用 `$env:LTC_CACHE="D:\LTC\cache"` 指定回放缓存。原有 65 秒下载器使用本机默认目录。下列示例在 GPU 环境已安装后执行。

```powershell
.\Run_RC8_GPU.cmd --case water_long_31s --limit 2
.\Run_RC8_GPU.cmd --case water_long_31s --case forest_long_31s --case suburb_long_31s
.\Run_RC8_GPU.cmd --case forest_long_31s --case forest_summer_11s --limit 12
.\Run_RC8_GPU.cmd --case suburb_long_31s --case suburb_winter_11s --case suburb_summer_11s --limit 12
.\Run_RC8_GPU.cmd --case water_long_31s --measured
.\.venv\Scripts\python.exe -m experiments.rc8_gpu --check-data --case forest_winter_65s
```

每次运行使用独立的 `runs/rc8_gpu` 子目录。特征提取与 LightGlue 匹配使用选定的执行后端。自检解析两次特征提取及一次匹配的性能记录，任一模型没有 GPU 计算节点就停止。部分算子、几何验证和惯性融合仍可由 CPU 执行。程序不读取以往的特征或匹配对缓存，单次运行内仍复用瓦片和帧内匹配。运行后核对冻结配置，保留逐帧误差、更新状态和耗时。

默认按论文口径用零服务延迟评分。`--measured` 使用实测视觉处理时间模拟串行队列。输出中的 `execution.p95_visual_s` 统计每帧视觉处理耗时，不含预热与初始地图构建，无法单独证明机载实时性。硬件和运行库变化可能引起数值差异，需将 GPU 结果与原始 CPU 结果分开报告。

输出字段 `execution.nav_equiv_hz` 与 `execution.absolute_equiv_hz` 对应指南中的导航等效输出率与绝对校正率。`execution.wall_outputs_per_s` 用有效位置数除以该段实际执行秒数，包含地图准备、定位、融合及评分，不含环境启动、模型预热、自检及最终写文件。`execution.visual_queries_per_s` 仅统计视觉任务耗时。

运行库说明见 [DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) 和 [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)。以下章节保留通用 GeoFusion 复测流程，RC8 的分级检索使用上面的专用脚本。

## 通用 GeoFusion 环境及冒烟检查

在已准备 NVIDIA 驱动及匹配的 CUDA、cuDNN 运行库的机器上使用独立 Python 环境。不要在同一环境安装 CPU 和 GPU 版 ONNX Runtime。

```powershell
python -m venv .venv-gpu
$py = ".\.venv-gpu\Scripts\python.exe"
& $py -m pip install -r requirements-gpu.txt
& $py -m experiments.geofusion --device cuda --models D:\LTC\models --check
```

模型目录需要 raco_aliked_extractor_k512.onnx 和 lightglue_matcher_k512.onnx。检查会验证模型哈希、两个会话的首选执行提供程序并执行一次合成图推理。CUDA 不可用时会报错。部分算子仍可能由 CPU 执行。此步骤没有测量完整航段吞吐率。

## 输入和回放

cache 下每个航段独立目录，包含 inputs.json、map.json、camera.json、extrinsics.json、imu.csv、imu_noise.json、ortho.tif、dsm.tif 和各帧 PNG。assets 下放置 ins-slice-航段名.csv。参考 INS 只在导航输出冻结后读取。

```powershell
$base = @("--device","cuda","--models","D:\LTC\models","--cache","D:\LTC\cache","--assets","D:\LTC\assets")
& $py -m experiments.geofusion @base --case water_long_31s --delay 0 --out runs/smoke
& $py -m experiments.geofusion @base --split configs/development.json --delay 0 --variant baseline --variant full --variant no_merge --variant always_merge --variant inlier_only --variant no_horizontal --variant no_chi2 --variant scalar --variant fast --out runs/ablation
& $py -m experiments.geofusion @base --split configs/development.json --delay 0 --dsm 0 --dsm 0.5 --dsm 1 --dsm 1.5 --dsm 2 --dsm 3 --dsm 5 --out runs/dsm
& $py -m experiments.summary runs/ablation
```

baseline 使用同一闭环下的严格验收、单瓦片和标量融合。full 加入水平可观性、条件联合、创新门控和信息融合。fast 额外启用提前退出和全局剪枝。所有条件都重新运行视觉搜索。每个输出目录只使用一次，避免混用不同实验。

## 航段清单与划分

[官方目录](https://ltc.cvg.cit.tum.de/)共 6 航次。configs/ltc 下的 campaigns.csv 汇总元数据直链，image_archives.csv 记录 180 个压缩包及目录近似大小，known_clips.csv 为项目中 12 个有帧号的历史片段。LTC © Fraunhofer FKIE，CC BY 4.0。土地覆盖源数据与署名见官网。以下筛选只下载相机、覆盖率和图像地理边界三个表，不下载影像或 INS。

```powershell
& $py -m experiments.ltc_inventory --fetch --cache D:\LTC\metadata --campaign 2022-02-23-15-53-20 --out runs/candidates.csv
```

去掉 --campaign 可扫描全部航次。默认每个窗口 60 秒，按平均地形覆盖率初筛，排除与已知 12 个片段地图相交的窗口。候选需要再核对其余开发区、影像分包、地图可用性及实际轨迹。候选清单不能直接替代准备好的航段目录。

按 configs/development.json 的格式将已准备的独立片段名分别保存为 configs/calibration.json 和 configs/test.json。历史开发片段已覆盖 5 个日期，因此正式空间留出使用 --spatial，保留共享日期披露。省略该选项则禁止跨集合复用飞行日期。两种模式均禁止跨集合地图交叠和相同影像哈希。空间分组不保证相邻区域完全独立。

```powershell
& $py -m experiments.protocol freeze --cache D:\LTC\cache --splits configs --spatial --out protocol.json
& $py -m experiments.geofusion @base --plan protocol.json --partition calibration --delay 0 --out runs/cal
$testArgs = @("--plan","protocol.json","--partition","test","--calibration","runs/cal/full/dsm-1.5")
& $py -m experiments.geofusion @base @testArgs --variant full --variant inlier_only --out runs/measured
& $py -m experiments.summary runs/measured
& $py -m experiments.protocol compare --plan protocol.json --left runs/measured/full/dsm-1.5 --right runs/measured/inlier_only/dsm-1.5 --out runs/paired.json
foreach ($seconds in 0,0.2,0.5,1,2,5) {
    & $py -m experiments.geofusion @base @testArgs --delay $seconds --variant full --variant inlier_only --out "runs/fixed-$seconds"
}
```

配对结果为左减右的 10 m 成功率差（百分点），按区域组等权并做 5000 次配对重采样。summary.csv 中 high_weak_pairs、gained10、lost10、new_fa25 是同一旋转批次内的决策计数，不等于帧数。H2 的交互对照使用 --variant no_horizontal_no_chi2。H3 校准前对照省略 --calibration，使用新输出目录。

校准目录应只包含同一配置的校准航段。对每帧唯一无歧义原始视觉解的水平残差计算平方马氏距离，先帧内取单解，再按航段等权估计尺度平方为平均距离除以 2。该标量用于六维信息更新，六维一致性尚待验证。水平恢复上限 50 m、跳过合并上限 10 m 和卡方门限 9.21034 是待验证初值。门控使用近似相机位置协方差，忽略杆臂协方差和相关误差。

单工作线程 FIFO 仿真在采集时冻结预测先验。--delay 指每帧服务时间，排队另计。省略时使用实际读图、哈希和视觉匹配耗时，不含模型加载、建图及滤波耗时。当前为 IMU 与绝对视觉融合，保留同帧多候选更新，未启用独立 MH 分支与 DSM-VO。输出在各采集时刻冻结，末尾未到达结果标记 pending，超过缓冲窗口且已到达的标记 expired。RMSE 仅对有效输出计算，availability 和 success10 分母为全部查询时刻。该仿真不能替代飞行硬件实测。


## 保留历史状态的简化决策

工程候选使用 `--variant auto`，默认 `full` 保留原实验口径。两者从同一初始地图区域启动，首帧没有历史定位时全局搜索。auto 仍需要相机标定、地图及 IMU。使用 ESKF 把已到达的历史观测传播至当前帧，不读下一帧、真值位置或预先计算的整条航迹。

- 在 auto 中，60 内点与 10 m 只作历史对照，不决定是否追加求解。单瓦片无严格解时保留联合求解机会。有严格解时，消除已有查询像素及冲突地图对应，按当前位姿筛选可重投影的新点。用新增信息预测最弱水平轴标准差，只有预测值下降或原解无法计算水平协方差时才尝试联合求解。
- 若已有可观的严格解，联合严格解须使最弱方向标准差下降，且任何水平方向的方差均不增大，才能加入候选。新增信息仅供选择，不重复写入滤波器。该判据仍依赖局部信息近似，不保证真实误差下降。
- 发生拒绝、失配、过期、多候选或只靠先验恢复时，下一次可用先验仍参与弱候选判断，但地图搜索扩大至给定区域。高位置不确定度也会触发扩大搜索。已超过有效时限的预测不用于视觉验收，IMU 滤波状态仍保留。杆臂与姿态交叉项纳入预测位置协方差。
- `auto_global` 仅作无历史视觉反馈消融，后端仍融合 IMU。固定比例 gain 系列仅供研究对照。auto 不需要设置预测和实测收益百分比，仍沿用基础匹配质量、DSM 噪声、先验时效与安全门限。

运行 `python -m experiments.short_gain` 可复核短航段几何代理实验。只拆分旧版已接受的内点集合，内参由其余帧近似估计。该实验缺少真实多瓦片误匹配、同步 IMU 和滤波反馈，不能代替真实航迹闭环精度评测。GPU 实验应在相同测试集分别比较 full 和 auto 的 10 m 成功率、弱候选误接受率、宽范围检索次数和排队延迟。

## GeoFusion 1.1 候选版 · 选择性岸线约束

使用 `shore` 与 `auto` 配对。两者保留 ESKF 历史先验和相同的自动合并策略。只有 shore 启用岸线校验。旧版冻结清单绑定配置文件哈希，修改配置后须生成新的清单，原结果保留。

```powershell
& $py -m experiments.geofusion @base --split configs/development.json --variant auto --variant shore --delay 0 --out runs/shore_geometry
& $py -m experiments.summary runs/shore_geometry
& $py -m experiments.geofusion @base --split configs/development.json --variant auto --variant shore --out runs/shore_timed
& $py -m experiments.summary runs/shore_timed
```

零服务时间用于隔离几何效应。实测服务时间包括第一次按需生成地图水域掩膜，以及后续校验。正式测试使用新的 --plan 和 --partition test 代替 --split，并用 experiments.protocol compare 比较 shore/dsm-1.5 与 auto/dsm-1.5。

只有唯一、未通过严格几何覆盖且已被弱候选机制接受的位姿进入辅助路径。无先验、严格解、多解、无解及缺少点支持时不修改基础候选。沿用旧版纹理水域掩膜、地图一致性和边界距离阈值，未加入逐场景参数。水域掩膜属于低纹理启发式，阴影和低纹理地面仍有误判风险。

将岸线反投影到 DSM，在局部平移近似下提取带符号地图距离和法向。沿跨度最大方向划分两半，一半拟合，一半验证。每个候选仅添加一个法向标量量测。对水平位置直接加权，六维状态的相关项可能间接改变其他方向或姿态。仅当最弱水平轴改善、先验与物理条件通过、留出边界距离下降、原有 PnP 点的中位重投影误差不增且水陆一致率不降时，才用新候选替换原解。原始 PnP 点用于一致性检查，不能视为独立测试集。

汇总中 shore_checked 为进入校验的帧数，shore_accepted 为通过校验的帧数，shore_rejected 为退回原解的帧数。shore_improved、shore_worse 和 shore_delta_m 均由导航完成后使用参考轨迹计算，比较同帧修正前后的原始视觉误差。负差值表示改善。岸线通过不等于 ESKF 接受。还需比较各地形闭环成功率、P95、最大误差和延迟。当前路径不恢复完全无候选的帧，不保证其他场景整体精度不变。
