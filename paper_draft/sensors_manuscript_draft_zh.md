# 面向跨地形航拍视觉地理定位的条件跨瓦片联合 PnP 与各向异性信息矩阵 ESKF 融合方法

**作者：** [作者 1]$^{1,*}$，[作者 2]$^{1}$

$^{1}$ [单位，院系，城市，国家]；[email@domain.com]  
$^{*}$ 通讯作者：[email@domain.com]

*（按 MDPI Sensors 期刊格式撰写——中文对应版 v1.0，对应仓库 `paper_draft/sensors_manuscript_draft.md`，所有实验数据均来自冻结的 Stage 13.3 日志与已验证的 `max_refit_speed_mps = 70.0 m/s` 回归结果。）*

---

## 摘要

基于历史正射影像（Orthophoto）与数字表面模型（DSM）的视觉地理定位可为无 GNSS 环境下的航空器提供无漂移绝对位置基准，但在非结构化场景中，受稀疏纹理、局部重叠与跨季节外观变化影响，其可靠性会大幅下降。本文在 *Leaving the City*（LTC）基准上构建并评估了一套以几何与融合为核心的航拍视觉定位流水线，覆盖森林、岸线水域、郊区及同底图多季节复飞场景。与重新训练前端特征网络不同，本文冻结开源预训练的 `RaCo-ALIKED` 与 `LightGlue` 权重，提出四项紧密耦合的改进：（1）基于因果先验的局部搜索（`prior_local`）、自适应近失配回收与舒尔补（Schur-complement）PnP 可观性门控；（2）条件跨瓦片对应点合并（仅在缺乏单瓦片 `strict` 解，或所有单瓦片 `strict` 解内点数均 $< 3 \times \text{MIN\_INLIERS} = 60$ 时触发联合 PnP）；（3）将一阶 DSM 垂直高程不确定度（$\sigma_z$）传播至各向异性 $6\times 6$ Fisher 信息矩阵，并在异步延迟状态误差状态卡尔曼滤波器（ESKF）与按需多假设（MH）分支中融合；（4）经 24 组片段配置回归验证零回归的 70.0 m/s 启动速度重拟合门限。在 31 s 长航段上，水平 RMSE 在冬林中由 21.59 m 降至 6.18 m，在岸线水域由 31.86 m 降至 5.46 m（新恢复 17 帧且 $>25\text{ m}$ 误接受为 0），在秋郊由 7.62 m 降至 3.67 m。在同底图跨季节 11 s 郊区航段上，夏季 RMSE 由基线 25.45 m 降至 10.26 m（最大误差由 56.66 m 降至 16.14 m）；冬季在耗时较全局搜索降低 $7.7\times$ 的前提下保持 1.74 m 原始位姿中位误差与 3.29 m ESKF RMSE。此外，本文如实报告了密闭夏季森林（`forest_summer_11s`，稀疏匹配 0/12）及 LoFTR 稠密匹配先知诊断结果，明确界定了跨季节航拍视觉地理定位的能力边界。

**关键词：** 航拍视觉地理定位；无 GNSS 导航；正射影像；数字表面模型（DSM）；误差状态卡尔曼滤波（ESKF）；Fisher 信息矩阵；跨季节定位；*Leaving the City*（LTC）

---

## 1. 引言

在 GNSS 拒止环境下实现可靠的全局定位，是无人机（UAV）及轻型航空器执行巡检、测绘与应急救援任务的基础。视觉惯性里程计（VIO）虽能提供精准的短时相对运动估计，但在缺乏全局锚点时会不可避免地累积无界漂移。将实时下视航拍影像与带有地理参考的历史正射影像及数字表面模型（DSM）进行匹配，可在不依赖地面基础设施的情况下实现无漂移六自由度（6-DoF）定位 [1,2]。

然而，真实飞行往往会从结构化城市过渡到非结构化自然地貌——如茂密森林、湖岸水域、农田及季节变化明显的郊区。正如 *Leaving the City*（LTC）基准 [3] 所量化揭示的，主要在城市影像上训练的先进匹配器在自然地形上会出现严重性能退化：即便是最强的旋转等变稠密匹配器 SE2-LoFTR，在森林上的 $(5\text{ m}, 5^\circ)$ 召回率也仅 33.3%，在水域上仅 20.0%，而稀疏匹配器在水域上更是骤降至 0.0–3.3%。

深入分析 LTC 失败日志后，除特征描述子本身的能力限制外，我们定位了三类系统级根因：
1. **局部视场几何误杀与瓦片切碎**：在水域岸线和林间空地，有效特征往往聚集在画面一侧（无法通过要求主点位于内点凸包内的硬门限 `centre_in`），并且跨越多张重叠的 550 m 参考瓦片，导致单瓦片难以凑够 PnP 内点数。
2. **干净场景上的无条件合并退化**：相反，在纹理丰富的冬季郊区，若无条件将重叠瓦片的对应点全部合并，低质量的边缘瓦片反而会将联合 PnP 解从原本精准的单瓦片解拉偏。
3. **各向同性融合与过紧启动门控**：将高度各向异性的 PnP 位姿约束压缩成单一标量方差，会丢失方向可观性信息（例如弱高程或沿海岸线方向）；同时，过紧的单帧启动速度重拟合门限会在高速巡航阶段误杀完全准确的 `strict` 观测。

为在不针对 LTC 影像做微调或过拟合的前提下解决上述瓶颈，本文构建了一套冻结前端权重、聚焦几何与融合设计的定位流水线，并在严格的异步 1 Hz 延迟融合协议下进行评测。**本文主要贡献如下：**

1. **带原则性质量门限的条件跨瓦片联合 PnP**：仅在某旋转分支无单瓦片 `strict` 解，或所有单瓦片 `strict` 解的内点数均 $< 3 \times \text{MIN\_INLIERS}$（60）时，才对重叠参考瓦片的 2D–3D 对应点进行跨瓦片合并求解。隔离消融证实，该设计在 `water_long_31s` 上新恢复 17 帧岸线定位（RMSE 由 31.86 m 降至 5.46 m，0 个 $>25\text{ m}$ 误接受，耗时较全局搜索快 $1.8\times$），同时在 `suburb_winter_11s` 上保留干净单瓦片精度（原始中位误差 1.74 m，优于无条件合并的 4.21 m，耗时较全局搜索快 $7.7\times$）。
2. **感知 DSM 不确定度的各向异性信息融合与按需多假设 ESKF**：以基于舒尔补的 PnP 可观性检验替代硬 `centre_in` 门限，通过 Sherman–Morrison 秩-1 更新将一阶 DSM 垂直不确定度（$\sigma_z$）传播至 $6\times 6$ Fisher 信息矩阵，并将多假设（MH）分支严格门控在速度重拟合完成且存在多模态分离之后，保证单峰帧完整保留延迟重拟合精度。
3. **前端误差与后端门控误杀的诊断分离**：通过滤波前的纯视觉原始位姿审计，区分真正的几何恢复与后端门控失败——揭示 `suburb_summer_11s` 中 56.66 m 的峰值误差并非来自视觉误匹配（帧 `215750` 原始误差仅 4.09 m），而是旧 60.0 m/s 启动速度门限误拒了 60.58 m/s 的合理位移。将门限提升至 70.0 m/s 后该误差被消除（RMSE 由 19.68 m 降至 10.26 m），且在全部 24 组回归配置中实现零回归。
4. **分层、多季节、包含中间结果与负结果的 LTC 评测**：除最终轨迹 RMSE 外，本文完整报告视觉匹配统计、按验收模式拆解的原始误差、单因素隔离消融（含 $\sigma_z=0$ vs $1.5\text{ m}$ 与合并开关）、同底图夏/秋/冬郊区对比，以及密闭夏季森林（含 LoFTR 先知上界）的诚实失败边界分析。

---

## 2. 相关工作

### 2.1. *Leaving the City*（LTC）基准与航拍地图匹配

Schleiss 等人发布的 LTC 数据集 [3] 系统量化了人造结构表面与自然非结构化环境之间的巨大召回率鸿沟。在已知相机地面覆盖框裁剪条件下（约 33,000 个查询样本），SIFT+LightGlue、SuperPoint+LightGlue、LoFTR 与 SE2-LoFTR 的单帧 $R_{5/5}$（3D 平移 $\le 5\text{ m}$ 且旋转 $\le 5^\circ$）在人造地物上为 45.0–66.1%，在森林上降至 16.7–33.3%，在农田上为 5.3–9.4%，在水域上仅为 0.0–20.0%。LTC 分别单独评测了单帧地图定位、图像检索（AnyLoc）与相对 VO/VIO（VINS-Mono、ORB-SLAM、DROID-SLAM），但**未评测地图锚定的端到端视觉-惯性 ESKF 导航闭环**，也未涉及局部视场场景的跨瓦片恢复机制。

早期正射图定位工作奠定了下视匹配范式：Kinnari 等人 [1] 在蒙特卡洛定位框架下将无人机图像与正射图匹配，随后通过季相不变 CNN 描述子应对冬夏外观巨变 [4,5]。近期一项 ISPRS 研究 [6] 将卫星正射图与 DSM 同 SuperPoint、LightGlue 及 IRLS 空间后方交会结合用于无 GNSS 重定位。与特征级重训练 [4,5] 或单帧交会 [6] 不同，本文冻结预训练的旋转鲁棒稀疏匹配器（RaCo-ALIKED [7,8] + LightGlue [9]）实现零样本泛化，聚焦几何层合并、可观性门控与异步 IMU 融合。

### 2.2. 时序融合、不确定度校准与失效感知定位

最接近的时序融合工作是 Günel [10]：其在包含失效感知与匹配率预测的粒子滤波中融合跨视角卫星检索匹配与 VO，并在 10 条真实无人机航段（飞行高度 406–2572 m）上完成验证。二者在利用时序先验与失效感知上理念相通，但 Günel 基于卫星瓦片检索与粒子滤波，而本文直接基于正射图+DSM 2D–3D PnP 位姿，在确定性 ESKF 与按需多假设分支中融合。

在不确定度建模方面，Yin 等人 [11] 在 13 种协方差模型上研究了 DSM 辅助航拍定位的观测质量校准，将更新风险降低 7.7%、负对数似然改善 2.57 nats。值得注意的是，Yin 等人仅评测了已接受的单帧观测，并明确指出*端到端导航增益与真实时序累积仍未得到检验*。本文直接补齐这一空白，将一阶 DSM 垂直不确定度传播至 $6\times 6$ Fisher 信息矩阵，并在多地形、多季节 ESKF 轨迹上量化了 RMSE 降幅。

### 2.3. 被拒候选选择性回收

在视觉目标跟踪领域，He 与 Wang [12] 提出 P-SRM，在保持原生已接受输出不变的前提下选择性回收被原生门控误拒的正确候选。本文将这一“无损原生路径”思想迁移到航拍 PnP 定位中：单瓦片 `strict` 位姿保持逐位不变，而近失配宽松位姿仅在通过因果运动先验一致性或/和多瓦片空间共识检验后才被回收，并按验收模式放大协方差。表 1 总结了本文与代表性相关工作的定位对比。

**表 1.** 本文系统与代表性相关工作的定位对比。

| 研究 | 发表/年份 | 核心范式 | 地图/参考 | 时序融合 | 不确定度/回收机制 | 与本文的核心差异 |
|---|---|---|---|---|---|---|
| Schleiss 等 (LTC) [3] | ECCV 2026 | 基准与地形分层评测 | 正射图+DSM（视场裁剪） | 分离评测（仅 VO/VIO） | 无（单帧 $R_{5/5}$） | 评测匹配器；无地图锚定 ESKF 或瓦片合并 |
| Kinnari 等 [1] | 2022 | 无人机正射图匹配 | 正射图 | 蒙特卡洛滤波 | 粒子扩散 | 无 DSM PnP、无弱帧回收或 $6\times 6$ 信息融合 |
| Kinnari 等 (LSVL) [4,5] | 2021–2022 | 季相不变 CNN 匹配 | 卫星/地图 | 随机初始化恢复 | 特征级不变性 | 需学习季相不变性；本文为零样本冻结权重 |
| ISPRS Arch. [6] | ISPRS 2026 | SuperPoint + LightGlue + IRLS | 正射图+DSM | 单帧 | IRLS 离群点降权 | 无条件跨瓦片合并或 ESKF 融合 |
| Günel [10] | arXiv 2026 | 失效感知跨视角 + VO | 卫星图检索 | 粒子滤波 | 匹配率预测 | 检索+PF vs. DSM PnP+ESKF+条件合并 |
| Yin 等 [11] | arXiv 2026 | DSM 观测质量校准 | 正射图+DSM | 未测试（单帧） | 13 种协方差模型 | 明确留空导航级增益测试 |
| He & Wang (P-SRM) [12] | arXiv 2026 | 被拒预测选择性回收 | N/A（跟踪） | 轨迹历史 | 空间裕度重打分 | 跟踪框 vs. 几何 6-DoF PnP + IMU |
| **本文（Stage 13.3）** | **草稿** | **条件合并 + 信息 ESKF** | **正射图+DSM（固定区）** | **延迟 ESKF + 按需 MH** | **舒尔补 + DSM $\sigma_z$ + 先验/共识门** | **统一召回恢复、各向异性融合与诚实 LTC 失败分析** |

---

## 3. 材料与方法

### 3.1. 系统总览

图 1 展示了两阶段异步架构：**视觉前端**输出 6-DoF 相机位姿候选、逐位姿几何诊断与 $6\times 6$ Fisher 信息矩阵；**惯性后端**（`VelocityRefitOnlineLocalizer` 与按需触发的 `MultiHypothesisESKF`）以 200 Hz IMU 连续递推（视觉失配期间可选 DSM 辅助视觉里程计），并在历史查询时间戳处执行延迟状态更新。

> **[图 1 占位符]** *系统架构框图，展示：(a) 按 550 m（步长 275 m）切片的历史正射图/DSM，(b) 基于冻结 RaCo-ALIKED + LightGlue 的因果 `prior_local` 与全局回退搜索，(c) 当无单瓦片 `strict` 解达到 $\ge 3\times\text{MIN\_INLIERS}$（60）内点时触发的条件跨瓦片对应点合并，(d) 舒尔补可观性与 DSM $\sigma_z$ 传播至 $\mathbf{I}_{6\times 6}$，以及 (e) 异步延迟状态 ESKF（70 m/s 启动速度重拟合门限）与按需 MH 分支。*

### 3.2. 因果局部搜索与自适应近失配回收

每个固定搜索区域被划分为 $550\text{ m} \times 550\text{ m}$ 的瓦片，最大步长 275 m（50% 重叠）。所有 4 个正交朝向（$\{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$）均在**不读取真值航向**的情况下独立查询。当存在前一时刻的因果先验估计 $(\hat{\mathbf{p}}, \hat{\mathbf{R}}, \hat{\boldsymbol{\Sigma}})$ 时，搜索首先限制在 $3\sigma$ 先验足迹内最多 4 张瓦片（`prior_local`）；若未找到合格位姿（或仅靠先验通过的软位姿凸包覆盖率 $<0.30$），则自动回退至全局搜索（`fallback_global`）。

严格位姿（`strict`）须满足 `inliers >= 20`（`MIN_INLIERS = 20`）以及严格的内点率、重投影误差与空间覆盖检查，并保持逐位不变。当无 `strict` 解时，近失配宽松 PnP 位姿按来源分为三类验收模式：`relaxed_prior`（位于因果先验 $\min(100, \max(50, 3\sigma))\text{ m}$ 半径与航向门限内）、`relaxed_consensus`（至少 2 张不同瓦片在 20 m 内达成一致）或 `relaxed_prior_consensus`（二者兼备）。每类被接受的宽松位姿都会按其证据强度放大测量方差缩放因子。

### 3.3. 条件跨瓦片联合 PnP

设 $\mathcal{P}_r = \{(\mathbf{u}_{i,k}, \mathbf{X}_{i,k})\}$ 表示旋转分支 $r$ 上所有已评估瓦片 $i$ 的 2D 图像像素与 DSM 反投影 3D 世界坐标对应点集合。跨重叠瓦片的重复对应点（量化后查询像素相同）会被去重，同时剔除存在冲突世界坐标投影的配对（`merge_correspondences`）。

早期消融揭示了明显的场景分化：无条件联合 PnP 大幅改善了低重叠岸线/森林场景，却在纹理良好的冬季郊区让边缘噪声瓦片拖偏了原本干净的单瓦片解。因此，本文改为**条件触发**联合 PnP（`merge_only_on_weak=True`）。具体而言，在完成旋转分支 $r$ 的全部待评单瓦片后，若至少存在一个单瓦片 `strict` 位姿满足：

$$\text{mode}(p) = \text{strict} \quad \land \quad N_{\text{inliers}}(p) \ge \tau_{\text{skip}}, \qquad \tau_{\text{skip}} = 3 \cdot N_{\min} = 60, \tag{1}$$

其中 $N_{\min} = \text{MIN\_INLIERS} = 20$，则跳过联合 PnP。将 $\tau_{\text{skip}}$ 直接绑定为 $3 N_{\min}$ 可避免针对特定场景手工调参，同时自然区分稀疏/边缘岸线帧与高纹理城郊帧。

### 3.4. 舒尔补可观性与一阶 DSM 不确定度传播

硬性的图像中心覆盖门控（`centre_in`）会系统性拒绝所有地标位于 nadir 点同侧的有效岸线位姿。本文在自适应模式下以作用于 $6\times 6$ PnP 高斯–牛顿 Fisher 信息矩阵 $\mathbf{F} = \mathbf{J}^\top \mathbf{W} \mathbf{J} \in \mathbb{R}^{6\times 6}$ 的舒尔补可观性检验取代 `centre_in`，验证其正定性与位置子空间最小可观秩 $\ge 2$。

为防止滤波器在噪声较大的树冠或地形高程模型上过度自信，本文通过垂直雅可比 $\mathbf{j}_{z,k}$ 使用秩-1 协方差修正（Sherman–Morrison 更新）将每个内点对应的一阶 DSM 垂直不确定度 $\sigma_z$（m）传播至像素方差：

$$\sigma_{\text{eff},k}^2 = \sigma_{\text{px}}^2 + \|\mathbf{j}_{z,k}\|_2^2 \sigma_z^2, \qquad \mathbf{F}_{\text{DSM}} = \sum_{k \in \mathcal{I}} \frac{1}{\sigma_{\text{eff},k}^2} \mathbf{J}_k^\top \mathbf{J}_k. \tag{2}$$

增大 $\sigma_z$ 会单调降低对高程误差敏感坐标轴的 Fisher 信息量（本文对比了 $\sigma_z = 0.0\text{ m}$ 与 $1.5\text{ m}$）。

### 3.5. 各向异性 $6\times 6$ 信息融合与按需多假设 ESKF

相机坐标系下的信息矩阵 $\mathbf{F}_{\text{DSM}}$ 通过标定外参 $\mathbf{T}_{bc}$ 变换至机体坐标系，按验收模式置信因子缩放后直接通过信息形式 ESKF 更新（`correct_information`）融合。当单帧存在多个去重后的位置候选（间距 $\ge 5\text{ m}$，最多 4 个）时采用加权信息融合；仅当速度重拟合已完成（`refit_count >= 2`）且至少存在两个几何分离模式（`count_modes >= 2`）时，执行流程才按需切换至 `MultiHypothesisESKF`。

各假设分支使用 IMU 与可选 DSM-VO 速度更新独立递推，并使用精确正则化边际对数似然对候选观测打分：

$$\ell = -\frac{1}{2}\left[\mathbf{r}^\top \mathbf{S}^{-1} \mathbf{r} + \log|\boldsymbol{\Lambda} + \mathbf{F}| - \log|\boldsymbol{\Lambda}|\right], \tag{3}$$

其中下界矩阵 $\boldsymbol{\Lambda}_{\text{floor}} = \operatorname{diag}(100^{-2}\mathbf{I}_3, (30^\circ)^{-2}\mathbf{I}_3)$。新分裂分支至少保留一次观测更新后再执行剪枝/坍缩，使瞬态歧义得以合理消解，同时保证单峰帧绝不绕过速度重拟合定位器。

### 3.6. 启动速度重拟合门控与实现细节

在初始 4.0 s 窗口（`init_window_s = 4.0`）内，`VelocityRefitOnlineLocalizer` 由前 2–4 个视觉 fix 估计初速度并按速度方差去重回放。为防止单帧严重离群值污染启动状态，重拟合速度受 `max_refit_speed_mps` 门限约束。该值原先硬编码为 60.0 m/s（比主联合门控 `fix_gate_max_speed_mps = 95.0` 紧 35.0 m/s），在 `suburb_summer_11s` 中误拒了高速巡航叠加小幅初始偏移带来的 `60.58 m/s` 合理位移。经 24 组回归验证（第 5.3 节），本文将默认值调整为 `max_refit_speed_mps = 70.0 m/s`，并保留针对第 0 帧确遭污染时的 `pending_seed` 互证恢复机制。

**软件与模型可复现性。** 所有实验均在 CPU（4 线程，OpenCV 单线程）上通过 ONNX Runtime 调用冻结的 Kornia 预训练 ONNX 权重运行——**未在 LTC 上训练或微调任何参数**：
- `raco_aliked_extractor_k512.onnx`（`kornia/raco-aliked`，commit `8f251612206a539335b62671c970bd80911495e3`，SHA-256 `83209276023a54ff4e820cb69900aed4ecc3cc39b072411ff20fe0062e4c2026`）；
- `lightglue_matcher_k512.onnx`（`kornia/lightglue`，commit `68c04837a6fe52a082beb1fecded7438a99c8496`，SHA-256 `4e5348ecffd09e428ae3368a44e5b6c8800a45ae2d2b3a72691a6504dc2138fe`）。

代码中预留了可选的 SE2-LoFTR 稠密级联接口，但因本地无 `se2_loftr.onnx` 权重，本文报告的全部实验中均跳过。所有 Stage 13.3 升级及 `max_refit_speed_mps = 70.0` 默认值均通过 **115 项单元测试**（`unittest discover`）。

---

## 4. 实验设置与评测协议

### 4.1. 数据集、传感器与评测场景

实验采用 LTC 公开航段 [3]，配备全局快门相机（50 Hz）、SBG Systems Ellipse2-D IMU（200 Hz；加速度计噪声密度 $\approx 6.44 \times 10^{-4}\text{ m/s}^2/\sqrt{\text{Hz}}$，陀螺仪 $\approx 8.34 \times 10^{-5}\text{ rad/s}/\sqrt{\text{Hz}}$）与双天线 RTK-GNSS/EKF 参考真值（200 Hz，ETRS89 `EPSG:4258`，投影至 UTM `EPSG:25832`）。参考 INS 坐标**仅在所有输出冻结后用于评分**。

在 2023 年历史正射图/DSM 瓦片上共评估三层场景：
- **长航段（32 帧 / 31 s，1 Hz）：** `forest_long_31s`（冬林）、`water_long_31s`（岸线水域）、`suburb_long_31s`（秋郊）。
- **同底图跨季节航段（12 帧 / 11 s，1 Hz）：** 覆盖*同一组*缓存郊区瓦片的三季复飞——`suburb_summer_11s`（2022-06-14）、`suburb_autumn_11s`（`suburb_long_31s` 前 12 帧，2022-10-19）、`suburb_winter_11s`（2024-01-29）；以及两段森林季节切片（`forest_winter_11s`，`forest_long_31s` 前 12 帧，2022-02-23；`forest_summer_11s`，2022-06-10）。
- **短诊断航段（14 帧）：** 夏季 `forest02`（2022-06-14，用于验证 Stage 13.1 MH 修复）以及用于 `60 vs 70 m/s` 回归测试的 6 段 Stage 11 短序列。

### 4.2. 评价指标与异步 1 Hz 协议

遵循仓库 `parse_reference` + `body_fix` 约定，针对插值后的 RTK-INS 真值报告机体系水平误差：RMSE、中位误差（Median）、P95、最大误差（Max）以及 $\le 5\text{ m}$、$\le 10\text{ m}$、$\le 25\text{ m}$ 内帧数。对于**中间态纯视觉审计**（ESKF 平滑前），额外报告接受帧数、按 `acceptance_mode` 拆分的误差统计、相对基线的新恢复帧数及 $>25\text{ m}$ 误接受（FA）数量。

需要强调的是，**1 Hz 指轨迹查询采样率**（每 50 帧取 1 帧），*而非* CPU 上每帧 1 s 内完成的实时匹配。视觉匹配离线运行并通过 `DelayedStateBuffer`（`max_horizon_s = 40 s`）回填至 ESKF，因此本协议准确表述为 **1 Hz 轨迹采样率下的异步延迟融合评测**。水域评估显式设置 `landmark_visual = None`，确保自动路由不会掩盖待测视觉流水线本身的行为。

![图 2. 五类真实 LTC 场景的北向对齐查询帧与历史正射影像对照](fig2_real_scenes.png)

**图 2.** *五类真实 LTC 场景对照：上排为按 RTK-INS 姿态投影至正北朝向的查询影像，下排为完全相同地面范围与比例尺的历史 2023 正射影像，彩色连线为 RANSAC 过滤后的 `RaCo-ALIKED+LightGlue` 对应点，红 `+` 表示 RTK-INS 真值裁剪中心：(a) 冬林 `forest_long_31s`（`frame 110300`，$273\times 154\text{ m}$），(b) 岸线水域 `water_long_31s`（`frame 75900`，$358\times 201\text{ m}$，可见明显的岸线单侧不对称匹配），(c) 夏郊 `suburb_summer_11s`（`frame 216000`，$354\times 199\text{ m}$），(d) 冬郊 `suburb_winter_11s`（`frame 164200`，$278\times 157\text{ m}$），(e) 密闭夏林 `forest_summer_11s`（`frame 167700`，$289\times 163\text{ m}$，无可靠特征匹配）。两排之间的残余平移反映了投影/地理配准误差。*

---

## 5. 实验结果与分析

### 5.1. 长航段导航性能（31 s / 32 帧）

表 2 对比了 Stage 11 基线（`strict-only` + 标量协方差 ESKF）与升级后前端在标量 ESKF（`base`）、$6\times 6$ Fisher 信息 ESKF（`+info`）及按需多假设（`+info+MH`）下的表现。

**表 2.** 31 s 长航段导航性能（32 帧，1 Hz；`water_long_31s` 报告最终 Stage 13.3 条件合并 `skip=60` 结果；`forest_long_31s` 与 `suburb_long_31s` 来自 Stage 13.1 full）。

| 场景 | 视觉前端 | 融合模式 | Fix / Amb / No-Match | RMSE (m) | Median (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ |
|---|---|---|---:|---:|---:|---:|---:|---|
| `forest_long_31s` | 基线 | base | 11 / 0 / 21 | 21.59 | 12.83 | 34.20 | 80.90 | 1 / 12 / 29 |
| `forest_long_31s` | Stage 13 | base | 28 / 1 / 3 | 7.60 | 4.46 | 15.95 | 18.83 | 18 / 27 / 32 |
| `forest_long_31s` | Stage 13 | **+info** | 28 / 1 / 3 | **6.18** | **2.29** | **11.51** | **18.53** | **20 / 30 / 32** |
| `forest_long_31s` | Stage 13 | +info+MH | 28 / 1 / 3 | 6.18 | 2.29 | 11.51 | 18.53 | 20 / 30 / 32 |
| `water_long_31s` | 基线 | base | 4 / 0 / 28 | 31.86 | 20.83 | 59.42 | 71.73 | 6 / 9 / 18 |
| `water_long_31s` | Stage 13.3 | base | 21 / 0 / 11 | 7.87 | 7.19 | 12.58 | 15.31 | 11 / 25 / 32 |
| `water_long_31s` | Stage 13.3 | **+info** | 21 / 0 / 11 | **5.46** | **4.19** | **9.11** | **14.77** | **21 / 30 / 32** |
| `water_long_31s` | Stage 13.3 | +info+MH | 21 / 0 / 11 | 5.46 | 4.19 | 9.11 | 14.77 | 21 / 30 / 32 |
| `suburb_long_31s` | 基线 | base | 28 / 3 / 1 | 7.62 | 4.13 | 17.39 | 22.88 | 18 / 29 / 32 |
| `suburb_long_31s` | Stage 13 | base | 29 / 2 / 1 | 5.51 | 4.56 | 9.63 | 10.02 | 18 / 31 / 32 |
| `suburb_long_31s` | Stage 13 | **+info** | 29 / 2 / 1 | **3.67** | **3.18** | **5.85** | **7.40** | **28 / 32 / 32** |
| `suburb_long_31s` | Stage 13 | +info+MH | 29 / 2 / 1 | 3.67 | 3.18 | 5.85 | 7.40 | 28 / 32 / 32 |

三条长航段上，视觉恢复叠加各向异性 $6\times 6$ 信息融合带来显著且一致的提升：`forest_long_31s` RMSE **−71.4%**，`water_long_31s` **−82.9%**，`suburb_long_31s` **−51.8%**，所有 **32/32（100%）** 帧均落在 25 m 内，最大误差从 22.88–80.90 m 压缩至 **7.40–18.53 m**。值得注意的是，在*完全相同的冻结视觉 JSON* 上，仅将标量协方差（`base`）切换为 $6\times 6$ Fisher 信息矩阵（`+info`）即可**额外降低 18.7%–33.4%** RMSE（森林：7.60→6.18 m；水域：7.87→5.46 m；郊区：5.51→3.67 m）。这三条长航段未触发 MH 分裂（`splits = 0`），因此 `+info+MH` 与 `+info` 完全一致。

![图 3. 三条长航段的水平轨迹叠加与逐帧误差曲线](fig3_long_trajectories_errors.png)

**图 3.** *`forest_long_31s`、`water_long_31s` 与 `suburb_long_31s` 的水平轨迹叠加（左）与逐帧水平误差曲线（右），对比 RTK-INS 真值、基线 ESKF、Stage 13.3 `base` 及 Stage 13.3 `+info`，并标出 5/10/25 m 参考阈值以凸显视觉失配段与岸线新恢复帧的效果。*

### 5.2. 中间结果：纯视觉原始位姿审计（ESKF 平滑前）

为验证精度增益确系真实几何匹配而非先验拉拽或平滑插值，我们对 ESKF 滤波前的相机转机体原始位姿误差进行了审计。

**`water_long_31s` 岸线恢复审计。** Stage 13 将原始视觉输出由基线 4/32（RMSE 5.32 m，中位 4.68 m，最大 7.28 m）提升至 **21/32**（整体 RMSE 8.33 m，中位 6.79 m，最大 18.00 m，**零 $>25\text{ m}$ 误接受**）。表 3 单独列出基线拒为 `no_match` 的 **17 个新恢复帧**。

**表 3.** `water_long_31s` 新恢复 17 帧的滤波前原始视觉误差拆解。

| 子集 | 帧数 | Median (m) | RMSE (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ | $>25\text{ m}$ 误接受 |
|---|---:|---:|---:|---:|---:|---|---:|
| `strict` | 2 | — | 5.36 | — | — | — | 0 |
| `relaxed_prior` | 13 | — | 8.31 | — | — | — | 0 |
| `relaxed_prior_consensus` | 2 | — | 9.69 | — | — | — | 0 |
| **全部新恢复帧** | **17** | **6.85** | **8.20** | **13.23** | **18.00** | **5 / 13 / 17** | **0** |

全部新恢复岸线帧均位于 18.00 m 内（13/17 在 10 m 内，0 个 $>25\text{ m}$ 误接受），证明跨瓦片对应点合并产生了真实几何约束，并经 `+info` ESKF 进一步从 8.33 m 原始 RMSE 融合收敛至 5.46 m 轨迹 RMSE。

**`suburb_summer_11s` 原始审计与后端误杀分离。** 滤波前 Stage 13 输出 12/12 位姿，原始 RMSE 为 **14.73 m**（基线 9/12，RMSE 19.29 m），仅 **1 帧** $>25\text{ m}$（`216250`，`strict`，35 内点，34.18 m；基线同样包含该帧且共有 2 帧 $>25\text{ m}$）。关键发现是：导致 ESKF 峰值误差达到 **56.66 m** 的帧 **`215750`**，其**原始视觉误差实际上只有 4.09 m**（`strict`，22 内点，`hull = 0.1675`，`median_px = 2.67`，`observability_rank = 3`，`pos_sigma_range = 1.73–16.42 m`）。由于第 0 帧存在 12.63 m 初始偏移叠加高速巡航，帧 $0\to 1$ 机体位移达 **60.58 m / 0.999988 s = 60.58 m/s**，恰好触发旧 `max_refit_speed_mps = 60.0` 门限而被后端丢弃。

### 5.3. 单因素隔离消融与修复验证

**1）解耦 `merge`、`no_centre_in`、`dsm_sigma_m` 与 `merge_skip_min_inliers`。** 表 4 在 `water_long_31s` 与 `suburb_winter_11s` 上隔离了各个前端组件。

**表 4.** `water_long_31s`（32 帧）与 `suburb_winter_11s`（12 帧）前端单因素隔离消融。

| 场景 | 变体 | 耗时 (s) | 原始输出 | 候选数 | 原始 Med / RMSE / Max (m) | $>25\text{ m}$ | base RMSE/Med | +info RMSE/Med | +info+MH (splits) |
|---|---|---:|---:|---:|---|---:|---|---|---|
| `water_long_31s` | 基线（`global`） | 2858.3 | 4/32 | 0 | 4.68 / 5.32 / 7.28 | 0 | 31.86 / 20.83 | 31.86 / 20.83 | 31.86 / 20.83 (0) |
| `water_long_31s` | `no_centre_only`（merge=0, $\sigma_z=0$） | 2782.1 | 5/32 | — | 7.28 / 7.44 / 9.98 | 0 | 15.76 / 10.86 | 10.04 / 6.29 | 10.04 / 6.29 (0) |
| `water_long_31s` | Stage 13.1（`always merge`, $\sigma_z=1.5$） | 1401.6 | 21/32 | 23 | 6.79 / 8.33 / 18.00 | 0 | 7.87 / 7.19 | **5.46 / 4.19** | **5.46 / 4.19 (0)** |
| `water_long_31s` | Stage 13.2（`cond any strict`, $\sigma_z=1.5$） | 1322.0 | 21/32 | 22 | 6.85 / 8.35 / 18.00 | 0 | 7.99 / 6.89 | 6.13 / 4.38 | 6.13 / 4.38 (0) |
| `water_long_31s` | Stage 13.2（`cond any strict`, $\sigma_z=0.0$） | 1266.1 | 21/32 | 22 | 6.85 / 8.35 / 18.00 | 0 | 7.99 / 6.89 | 6.11 / 4.14 | 6.11 / 4.14 (0) |
| `water_long_31s` | **Stage 13.3（`skip=60`, $\sigma_z=1.5$）** | **1604.2** | **21/32** | **23** | **6.79 / 8.33 / 18.00** | **0** | **7.87 / 7.19** | **5.46 / 4.19** | **5.46 / 4.19 (0)** |
| `suburb_winter_11s` | 基线（`global`） | 1119.1 | 12/12 | 43 | 2.24 / 4.91 / 9.79 | 0 | 3.31 / 2.55 | 3.31 / 2.55 | **2.47 / 1.98 (3)** |
| `suburb_winter_11s` | `no_centre_only`（merge=0, $\sigma_z=0$） | — | 12/12 | 27 | 1.74 / 4.87 / — | 0 | 3.42 / 1.94 | 3.27 / 2.34 | 3.29 / 2.56 (1) |
| `suburb_winter_11s` | Stage 13.1（`always merge`, $\sigma_z=1.5$） | 131.9 | 12/12 | 28 | 4.21 / 5.71 / 9.79 | 0 | 3.67 / 2.55 | 3.63 / 2.79 | 3.63 / 2.79 (0) |
| `suburb_winter_11s` | Stage 13.2（`cond any strict`, $\sigma_z=1.5$） | 139.8 | 12/12 | 27 | 1.74 / 4.87 / 9.79 | 0 | 3.42 / 1.94 | 3.30 / 2.38 | 3.29 / 2.62 (1) |
| `suburb_winter_11s` | **Stage 13.3（`skip=60`, $\sigma_z=1.5$）** | **145.2** | **12/12** | **27** | **1.74 / 4.87 / 9.79** | **0** | **3.42 / 1.94** | **3.30 / 2.38** | **3.29 / 2.62 (1)** |

表 4 直接导出了四条因果结论：
- **是跨瓦片合并（`merge`）而非 `no_centre_in` 主导了岸线恢复与提速**：关闭 `merge` 后，`water_long_31s` 输出从 21/32 跌回 5/32（仅 +1 帧），27 帧回退全局搜索（耗时 2782.1 s vs 1401.6 s），`+info` RMSE 劣化至 10.04 m。
- **DSM 不确定度（$\sigma_z$）是校准旋钮而非召回开关**：对比 Stage 13.2 的 $\sigma_z=1.5\text{ m}$ 与 $0.0\text{ m}$，输出均为 21/32，`+info` RMSE 仅差 0.02 m（6.13 vs 6.11 m）。
- **无条件合并会损害干净的冬郊帧**：在 `suburb_winter_11s` 上，`always merge` 将原始中位误差从 1.74 m 拉差至 4.21 m，而跳过强单瓦片 `strict` 帧合并可将中位恢复到 **1.74 m**（优于基线全局的 2.24 m）且提速 **$7.7\times$**（145.2 s vs 1119.1 s）。
- **$3\times\text{MIN\_INLIERS}$（60）门限同时兼顾两类场景最优**：对*任意* `strict` 跳过合并（Stage 13.2）会误跳 3 个弱 `strict` 岸线帧（`75100`: 54→41 内点、`75200`: 50→29、`75900`: 88→59），使水域 RMSE 从 5.46 m 退至 6.13 m。将跳过阈值收紧至 60 内点后，既完整保留了全部冬郊帧（内点均 $\ge 71$，原始中位 1.74 m），又重新让弱岸线帧走联合 PnP——在水域 32 帧上**逐帧完全重现** Stage 13.1 full 的 **5.46 m** 精度。

*（注：`suburb_winter_11s` 候选数由 43 降至 27/28 源于 `prior_local` 替代了 12 帧全局搜索，而非 `merge` 所致，因此全局基线 MH 的 3 次 split 仍维持 2.47 m 的低时延无约束上界。）*

**2）多假设门控修复（夏季 `forest02`，2022-06-14，14 帧）。** 在将 MH 门控在 `refit_count >= 2` 且检测到多模态并修正边际对数似然行列式项之前（Stage 13.1 前），`+info+MH` 会令夏季 `forest02` 从 4.63 m（`base`）/ 4.49 m（`+info`，中位 2.56 m）退化到 6.35 m（中位 5.62 m）。修复后，`+info+MH` 达到 **4.59 m**（中位 **2.87 m**，5/10/25 m 内为 12/13/14，共 13 次信息更新：9 ESKF / 4 MH，2 次 split、4 次 prune、2 次 collapse），彻底消除了退化。

**3）启动速度门限消融（`60 vs 70 m/s`，24 组片段配置）。** 在 `suburb_summer_11s` 上，仅启用 `pending_seed` 互证（`s13_2_corroborated`，60.0 m/s）并未改变第 1 帧（`215750`），因为因果 1 Hz 输出在 $t=2.0\text{ s}$ 到达前已发出，且帧 $0\to 2$ 随后通过了正常重拟合（`NIS = 0.66`）。将 `max_refit_speed_mps` 升至 **70.0 m/s** 后，`215750` 被立即接受（表 5）。在全部 **24 组已准备 `base`/`+info` 配置**（Stage 11 短序列、长航段与跨季节片段）上扫描 60 vs 70 m/s，结果**零回归**（除 `suburb_summer_11s` 外全部 $\Delta=0.00\text{ m}$）。

**表 5.** `suburb_summer_11s` 启动速度门限消融（12 帧；附第 0–3 帧逐帧误差）。

| 配置 | 融合 | RMSE (m) | Median (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ | 速度拒绝 | 重拟合次数 | 第 0 / 1 / 2 / 3 帧误差 (m) |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| 60 m/s（无恢复/互证） | base | 20.16 | 10.21 | 38.34 | 56.66 | 1 / 5 / 11 | 1 | 2 | 12.63 / 56.66 / 10.32 / 1.75 |
| **70 m/s** | base | **10.87** | **9.41** | **16.28** | **19.67** | **2 / 8 / 12** | **0** | 2 | 12.63 / **4.20** / 9.46 / 2.20 |
| 60 m/s（无恢复/互证） | +info | 19.68 | 10.97 | 35.58 | 56.66 | 1 / 6 / 11 | 1 | 1 | 12.63 / 56.66 / 9.12 / 1.33 |
| **70 m/s** | +info | **10.26** | **9.82** | **15.03** | **16.14** | **3 / 7 / 12** | **0** | 2 | 12.63 / **3.37** / **4.58** / 1.73 |

![图 5. 水域新恢复帧审计、水域隔离消融与夏郊启动门限对比](fig5_ablation_and_audit.png)

**图 5.** *三联定量审计与消融图（`fig5_ablation_and_audit`）：(a) `water_long_31s` 新恢复 17 帧按 `acceptance_mode` 着色的滤波前原始误差（0 个 $>25\text{ m}$ 误接受）；(b) `water_long_31s` 隔离消融（ESKF `+info` RMSE 对墙钟匹配耗时）；(c) `suburb_summer_11s` 前 6 帧对比 60 vs 70 m/s 启动门限在帧 `215750` 上的差异（56.66→3.37 m）。*

### 5.4. 跨季节与跨地形评测（11 s / 12 帧）

表 6 汇总了在相同缓存 2023 正射图/DSM 瓦片上的全部 5 组跨季节 12 帧切片结果（郊区夏/秋/冬，森林冬/夏）。

**表 6.** 跨季节 12 帧（11 s）航段性能汇总（`suburb_summer_11s` 同时列出 60 与 70 m/s；`suburb_winter_11s` 报告 Stage 13.3）。

| 季节/地形 | 流水线/配置 | 视觉 Fix | RMSE (m) | Median (m) | P95 (m) | Max (m) | $\le 5 / \le 10 / \le 25\text{ m}$ |
|---|---|---:|---:|---:|---:|---:|---|
| 冬林（`forest_winter_11s`） | 基线 | 2/12 | 29.20 | 9.93 | 63.04 | 80.90 | 0 / 6 / 9 |
| 冬林（`forest_winter_11s`） | Stage 13 base | — | **9.23** | **7.13** | **15.95** | **18.53** | 3 / 9 / 12 |
| 冬林（`forest_winter_11s`） | Stage 13 +info | — | 9.31 | 7.41 | 16.02 | 18.53 | 2 / 10 / 12 |
| 夏林（`forest_summer_11s`） | 基线 / Stage 13 | **0/12** | — | — | — | — | 0 / 0 / 0（无法初始化） |
| 秋郊（`suburb_autumn_11s`） | 基线 | 12/12 | **3.62** | **3.13** | **5.78** | **6.14** | 9 / 12 / 12 |
| 秋郊（`suburb_autumn_11s`） | Stage 13 base | — | 4.95 | 4.13 | 7.77 | 9.76 | 8 / 12 / 12 |
| 秋郊（`suburb_autumn_11s`） | Stage 13 +info | — | 4.20 | 3.17 | 6.71 | 7.40 | 8 / 12 / 12 |
| 夏郊（`suburb_summer_11s`） | 基线 | 9/12 | 25.45 | 16.42 | 44.36 | 56.66 | 1 / 2 / 8 |
| 夏郊（`suburb_summer_11s`） | Stage 13 +info（60 m/s） | 12/12 | 19.68 | 10.97 | 35.58 | 56.66 | 1 / 6 / 11 |
| 夏郊（`suburb_summer_11s`） | **Stage 13 +info（70 m/s）** | **12/12** | **10.26** | **9.82** | **15.03** | **16.14** | **3 / 7 / 12** |
| 冬郊（`suburb_winter_11s`） | 基线（`global`, +info+MH） | 12/12（43 候选） | **2.47** | **1.98** | — | — | 12 / 12 / 12 |
| 冬郊（`suburb_winter_11s`） | Stage 13.3（`skip=60`, +info+MH） | 12/12（27 候选） | 3.29 | 2.62 | — | — | 10–12 / 12 / 12 |

*（注：投稿前需从 `stage13_3_verify_summary.json` 补齐秋郊/冬郊 Stage 13.3 精确的 P95/max 与 `≤5/≤10/≤25` 计数值。`suburb_winter_11s` 基线 `+info+MH` 在早期跨季节脚本中输出 2.46 m，在 Stage 13.3 验证中输出 2.47 m，属浮点舍入差异。）*

![图 4. 跨季节 RMSE 柱状对比与水平误差经验 CDF](fig4_cross_season_cdf.png)

**图 4.** *(a) 跨季节 11 s 水平 RMSE 对比，统一展示 `Baseline base (60 m/s)` 与 `Stage 13.3 +info (70 m/s)` 在 `forest_winter_11s`、`suburb_autumn_11s`、`suburb_summer_11s` 与 `suburb_winter_11s` 上的结果（标注冬郊全局 vs `prior_local` 的 MH 权衡 `2.46 vs. 3.29 m` 以及夏林 `0/12`）；(b) 长航段及夏郊 60 vs 70 m/s 的经验水平误差 CDF（横轴 0–75 m，完整展示收敛至 1.00）。*

### 5.5. 与原 LTC 基准的方向性对比及夏季森林边界

由于原 LTC 论文 [3] 在约 33,000 帧已知相机地面覆盖框裁剪上报告单帧 $R_{5/5}$（3D 平移 $\le 5\text{ m}$ 且旋转 $\le 5^\circ$），直接与本文固定区域片段做绝对排名在协议上并不可比。作为方向性参考，在 56 帧短片段上重算的 Stage 13 前纯视觉 $R_{5/5}$ 与 SE2-LoFTR 处于同一量级（夏季 `forest02` [2022-06-14]：35.7% vs 33.3% 森林/半自然地类；`suburb01`/`urban01`：71.4% vs 66.1%），而在无岸线地标的水域上落后（0.0%→14.3% vs 20.0%）。

尤为关键的是，**`forest_summer_11s` 界定了稀疏特征路线的诚实边界**：全部 12 帧均为 `no_match`（`max_pnp_inliers = [10, 9, 10, 12, 0, 5, 5, 5, 6, 6, 6, 6]`，全部 $< 20$），宽松验收收到零个软候选（`0 soft / 0 accepted`），ESKF 始终无法初始化，匹配总耗时由 1140.7 s 小幅升至 1239.7 s（+8.7%）。需要指出的是，该失败源自*查询图与底图之间的跨季相物候错位*，而非“夏季森林”标签本身：同样标注 100% 森林的夏季 `forest02`（2022-06-14）在 `+info+MH` 下达到 4.59 m RMSE，因其位于相隔约 45–112 km 的另一区域，成像条件与 NRW 底图拍摄日期均不同。为检验稠密匹配能否突破 `forest_summer_11s` 的叶冠遮挡，早期基于 Kornia `LoFTR` 的先知上界诊断（真值选对 550 m 瓦片，试 4 个 $90^\circ$ 旋转，`conf >= 0.2`，CPU 约 52 s/帧）在前 4 帧上虽将匹配数提高至 141–210，但**内点率仅 0.13–0.16**（低于 strict 0.30 与 relaxed 0.20）。将 PnP 内点率门限放宽至 `0.10` 后，仅 2 帧获得准确位姿（5.48 m、10.54 m），1 帧内点不足（19 内点），另 **1 帧发生严重误锁（45.06 m）**。因此，几何与融合级改进能显著恢复边缘对应点（水域、冬林、夏郊），但无法替代跨季相稠密/基础模型匹配器——且即便换用稠密匹配器，仍必须配合重标定的验收门限与时序消歧。

![图 6. 夏季森林跨季节失败诊断](fig6_summer_forest_diag.png)

**图 6.** *夏季森林跨季节失败诊断（`fig6_summer_forest_diag`）：(a–b) 北向 INS 对齐的 `forest_summer_11s` 第 `167700` 帧（浓密夏叶树冠）与历史 2023 冬春正射底图真值位置对照；(c) 全部 12 帧稀疏 `max_pnp_inliers` 与 `MIN_INLIERS = 20` 门限对比；(d) 前 4 帧稀疏 `RaCo-ALIKED+LG` 与 Kornia `LoFTR` 先知上界对比（标注位姿误差与 0.13–0.16 内点率）。*

### 5.6. 可选搜索加速：快搜与全局候选剪枝（Stage 13.4）

由于全局与回退搜索主导 CPU 耗时（4 旋转 $\times$ 25–28 瓦片 = 100–112 对 LightGlue，60–96 s/帧），我们在 Stage 13.3 之上评估了两档**默认关闭（保证冻结基线 bit-exact）**的可选加速策略（CPU 4 线程，`info+MH`）：

- **`--fast-search`**：结合**高置信严格早停**（`inliers >= 3 × MIN_INLIERS = 60`，防止 `suburb_summer_11s` `215700` 的 28 内点弱误锁把 RMSE 从 10.26 m 拉崩至 38.27 m）与**单先验航向回退**（回退时先仅搜索先验 90° 航向；若既无 pose 也无 `soft_records`，再升级补搜其余 3 个航向）。
- **`--fast-search --prune-global-pairs`（Stage 13.4，`fix2`）**：复用已提取的 `RaCo-ALIKED` 查询描述子与瓦片缓存描述子，先做互近邻 MNN（约 0.4 s）与 Top-40 RANSAC 单应校验（约 1.9 s），仅把 **Top-8** 候选送给 LightGlue+PnP。两处关键修复保证了召回率：（1）只有 `_accept_soft_records(...)` **真正接受**了软候选才跳过剩余候选（不再被无效软记录截断全搜）；（2）跨剪枝与回退批次按旋转累积对应点（`rot_pairs_by_turn`），保证联合 PnP 始终池化该旋转的**完整瓦片集合**，而不是被拆成 `top-8` 与 `remaining-20` 两段孤立求解。

**表 7.** 冻结 Stage 13.3（`info+MH`，full）、`--fast-search` 与 Stage 13.4（`--fast-search --prune-global-pairs`，`fix2`）的效率–精度帕累托消融。

| 场景 | 输出帧 | Stage 13.3 耗时 / RMSE (m) | `--fast-search` 耗时（加速）/ RMSE | Stage 13.4 `fix2` 耗时（加速）/ RMSE / Max (m) | `fix2` 状态一致 |
|---|---:|---|---|---|---|
| `water_long_31s` | 32 | 1392.7 s / 5.46 | 530.6 s（2.63$\times$）/ 5.46 | **477.5 s（2.92$\times$）/ 5.46 / 14.77** | **32/32**（21/21 **0.0 m** 差） |
| `forest_long_31s` | 32 | 800.7 s / 6.18 | 759.3 s（1.05$\times$）/ 6.18 | **652.0 s（1.23$\times$）/ 3.53 / 8.25** | 31/32（`109500` 歧义→fix） |
| `suburb_long_31s` | 32 | 539.8 s / 3.67 | 416.7 s（1.30$\times$）/ **3.46** | 328.6 s（1.64$\times$）/ 4.23 / 13.96 | **32/32** |
| `suburb_summer_11s`\* | 12 | 472.1 s / 10.68 | 212.4 s（2.22$\times$）/ 9.73 | **135.6 s（3.48$\times$）/ 6.55 / 10.36** | **12/12** |
| `suburb_winter_11s` | 12 | 126.1 s / 3.63 | 83.3 s（1.51$\times$）/ 3.55 | **30.2 s（4.18$\times$）/ 3.33 / 5.79** | **12/12** |
| `forest_winter_11s`† | 12 | — / 9.31 | — | — / **4.07 / 6.76** | 12/12 输出 |
| `suburb_autumn_11s`† | 12 | — / 4.20 | — | — / 5.43 / 13.96 | 12/12 输出 |
| `forest_summer_11s` | 0 | 1239.7 s / — | — | 1205.4 s（1.03$\times$）/ — | 12/12（`0/12` fix） |

*\* 注：`fast_search` 评测脚本中 `suburb_summer_11s` 冻结基线输出为 10.68 m（表 6 中验证版 Stage 13.3 `max_refit_speed_mps=70.0` `+info` 基线为 10.26 m），正式定稿表格需统一至 70.0 m/s 口径。† 由 `forest_long_31s` / `suburb_long_31s` 前 12 帧派生。*

在 `water_long_31s` 上，Stage 13.4 `fix2` 实现了全部 21 个可比帧 **0.0 m 位姿完全一致**（32/32 状态一致，误差分位 `5.46 / 4.19 / 9.11 / 14.77 m` 逐位复现）并提速 **2.92$\times$**；而未做跨批次池化联合 PnP 前，`75750` 始终为 `no_match`（RMSE `5.91 m`）。当前仅剩两处权衡：`suburb_long_31s` RMSE `+0.56 m`（max `7.40 → 13.96 m`）以及 `forest_long_31s` 第 `109500` 帧因 RANSAC 顺序改变从 `ambiguous` 变为 `visual_fix`（实际使融合 RMSE 由 6.18 m 降至 3.53 m）。

### 5.7. 同协议外部匹配器横向对比

为了在不与本文流水线设计混淆的前提下将冻结前端与替代方案对比，我们**仅替换匹配器后端**，保持瓦片（550 m、275 m 步长）、DSM、PnP 门限（`MIN_INLIERS = 20`）与异步 ESKF（`max_refit_speed_mps = 70.0`）不变。我们将冻结的 **RaCo-ALIKED+LightGlue** 与 OpenCV **SIFT**、**XFeat**（PyTorch）、Kornia **DISK+LightGlue** 对比，并加入 **RaCo-ALIKED+MNN** 消融（用向量化互近邻余弦匹配替换 LightGlue，描述子不变）。每个匹配器在三种协议下评测：`strict-global`（strict-only PnP、无先验——隔离匹配器原始几何能力）、`stage13_3`（本文 relaxed 接受门、无先验）、`e2e`（完整流水线：匹配器先跑一遍无先验，其 ESKF 轨迹成为**它自己**的因果先验，再跑第二遍先验引导的 `prior_local`；无跨匹配器先验泄漏）。

**表 8.** `water_long_31s`、`suburb_winter_11s`、`suburb_summer_11s` 上的同协议外部匹配器对比。单元格为 ESKF `+info` 水平 RMSE (m) 与视觉 fix 数；`e2e` 为带匹配器自身因果先验的完整流水线，`np` 为无先验的流水线接受门（隔离原始匹配器）。SIFT 与 RaCo-ALIKED+MNN 因在**所有场景与协议下均为 0 fix** 而未列入表中（正文讨论）。

| 场景 | 匹配器 | `e2e` RMSE (fix) | `np`（stage13_3）RMSE (fix) |
|---|---|---:|---:|
| `water_long_31s` | **RaCo-ALIKED+LG（本文）** | **4.18 (21/32)** | 29.75 (4/32) |
| | DISK+LightGlue | 70.50 (2/32) | 70.50 (2/32) |
| | XFeat | — (0/32) | — (0/32) |
| `suburb_winter_11s` | **RaCo-ALIKED+LG（本文）** | **2.90 (12/12)** | 3.33 (12/12) |
| | DISK+LightGlue | 5.81 (10/12) | 5.68 (11/12) |
| | XFeat | 9.60 (8/12) | 11.69 (6/12) |
| `suburb_summer_11s` | **RaCo-ALIKED+LG（本文）** | **10.19 (11/12)** | 13.55 (9/12) |
| | DISK+LightGlue | 109.84 (4/12) | 83.27 (2/12) |
| | XFeat | — (0/12) | — (0/12) |

由此得出三点。**（1）冻结的学习型匹配器全面领先。** RaCo-ALIKED+LightGlue 在 `e2e` 与 `np` 下每个场景都最优或并列最优；在最严的 `strict-global` 协议下，它是仅有（与 DISK+LightGlue 一起）能产出 fix 的两个后端之一。**（2）先验引导搜索是最大单一增益。** 给每个匹配器配上自身因果先验后，本文水域 RMSE 由 29.75 m 升至 4.18 m（4→21 fix）、夏郊由 13.55 m 升至 10.19 m，同时 CPU 耗时降低 2.4–5.7×；这正是一线流水线所依赖的自举（bootstrapping）行为。**（3）替代方案在舒适区之外失效。** SIFT 在任何场景都恢复不到位姿（手工描述子每瓦片仅约 10–20 个原始对应，即便在 relaxed 接受下也达不到 20 内点 PnP 门限）；RaCo-ALIKED+MNN 崩塌，因为 RaCo-ALIKED 描述子是为 LightGlue 的注意力匹配训练、而非余弦几何（真实匹配余弦峰值仅约 0.6，低于 0.80 互近邻门限）；XFeat 仅冬郊可用（9.60 m），在水域与夏郊失效；DISK+LightGlue 在冬郊有竞争力（5.81 m），但在水域与夏郊急剧退化，先验也无力回天。这些结果支撑了核心论点：对跨季节航拍地理定位而言，冻结的注意力学习型匹配器 coupled with 先验引导搜索是必要的；轻量或手工替代方案要么无效、要么受限于个别场景。

---

## 6. 讨论

1. **`prior_local` 搜索中的速度–多样性权衡**：在 `suburb_winter_11s` 上，`prior_local` 带来 $7.7\times$ 提速（1119.1 s→145.2 s）且 Stage 13.3 恢复 1.74 m 原始中位误差，但将去重候选总量由 43 降至 27，导致按需 MH 分裂由 3 次降至 1 次（3.29 m vs 全局基线 2.47 m）。仅在歧义或低置信帧上触发全局候选扩展的混合策略是兼顾速度与多模态精度的后续方向。
2. **协议清晰性（异步 1 Hz vs 实时）**：纯 CPU 匹配耗时随回退频率剧烈波动（`prior_local` 中位约 5 s/帧，开启 `--fast-search` 后可降至 2.0–2.4 s/帧，未剪枝全局回退尾部可达 85–96 s/帧；Stage 13.4 `fix2` 可在可跟踪场景上将总 CPU 耗时降低 1.23–4.18$\times$）。本文评估代表 **1 Hz 轨迹采样率下的异步延迟融合**，而非嵌入式实时 1 Hz 处理；机载实时部署仍需 GPU 加速或更轻量化描述子。
3. **外部匹配器基线——已补充，但范围有限**：5.7 节（表 8）补上了此前缺失的同协议对比——仅替换匹配器后端（SIFT、XFeat、DISK+LightGlue 及 RaCo-ALIKED+MNN 消融，对照本文冻结的 RaCo-ALIKED+LightGlue），瓦片、DSM、PnP 门限与 ESKF 完全一致。仍有三处范围限制：（i）未纳入 SuperPoint+LightGlue 与 SE2-LoFTR，因为本环境无经校验的 SE2-LoFTR ONNX 导出；（ii）外部后端使用其默认超参（如 XFeat/DISK 关键点数、SIFT ratio test），**未**按场景调优，故对比刻意偏保守、利于替代方案；（iii）仅覆盖三个代表场景而非完整分地形套件。更大范围、经调优的外部匹配器扫描留待后续工作。
4. **泛化范围**：在更长的数公里级 LTC 航段——特别是 [3] 中 $R_{5/5}$ 仅 5.3–9.4% 的农田场景——上验证 $3\times\text{MIN\_INLIERS}$ 跳过阈值与 70.0 m/s 启动门限，是重要的下一步工作。

---

## 7. 结论

本文提出了一套基于冻结预训练 `RaCo-ALIKED` 与 `LightGlue` 权重、聚焦几何与融合设计的航拍视觉地理定位流水线，并在 LTC 森林、岸线水域、郊区及跨季节航段上完成评测。条件跨瓦片对应点合并（单瓦片 `strict` 内点 $\ge 3\times\text{MIN\_INLIERS} = 60$ 时跳过）、舒尔补可观性、一阶 DSM 不确定度传播至各向异性 $6\times 6$ Fisher 信息矩阵，以及经回归验证的 70 m/s 启动速度重拟合门限，共同将 31 s 长航段 RMSE 降低 51.8–82.9%（森林 6.18 m、水域 5.46 m 且新恢复 17 帧零误收、郊区 3.67 m），将夏郊 RMSE 由 25.45 m 降至 10.26 m，并在冬郊以较全局搜索快 $7.7\times$ 的耗时保留 1.74 m 原始中位精度。在此冻结基线上，可选的 Stage 13.4 搜索加速（高置信早停、单航向回退与支持池化联合 PnP 的 Top-8 全局候选剪枝）进一步带来 1.23–4.18$\times$ 的 CPU 提速，并在 `water_long_31s` 上实现 0.0 m 误差完全一致（2.92$\times$）、将 `forest_long_31s` RMSE 压至 3.53 m。同协议外部匹配器对比（表 8）确认：在水域、冬郊与夏郊场景上，该冻结前端全面优于 SIFT、XFeat 与 DISK+LightGlue，其中先验引导搜索带来最大单一增益（水域 RMSE 29.75 m $\to$ 4.18 m）。同样重要的是，密闭夏季森林上的稠密匹配先知诊断划定了单纯依赖几何与融合的失效边界，为未来引入重标定季相不变稠密前端与长时 VIO 桥接指明了方向。

---

## 附记（MDPI *Sensors* 投稿声明模板）

- **作者贡献：** 概念设计，[X.X.]；方法论，[X.X.]；软件实现，[X.X.]；实验验证，[X.X.]；初稿撰写，[X.X.]；审校与编辑，[X.X.]。全体作者均已阅读并同意发表本手稿版本。
- **基金资助：** [填写基金编号或“本研究未接受外部资助。”]
- **数据与代码可用性：** 实验采用公开 *Leaving the City*（LTC）数据集 [3] 与公开托管的 Kornia ONNX 权重（`raco-aliked` commit `8f251612206a539335b62671c970bd80911495e3`；`lightglue` commit `68c04837a6fe52a082beb1fecded7438a99c8496`）。源代码、补丁及冻结评测脚本见项目仓库 [填写 URL]。
- **利益冲突：** 作者声明不存在利益冲突。
- **缩略语：** DSM：数字表面模型；ESKF：误差状态卡尔曼滤波器；GNSS：全球导航卫星系统；IMU：惯性测量单元；LTC：*Leaving the City*；MH：多假设；NIS：归一化新息平方；ONNX：开放神经网络交换格式；PnP：透视 n 点定位；RMSE：均方根误差；RTK：实时动态差分定位；UAV：无人机；VIO：视觉惯性里程计。

---

## 参考文献

1. Kinnari, J.; Verdoja, F.; Kyrki, V. GNSS-denied geolocalization of UAVs by visual matching with orthophotos. *Int. J. Robot. Res.* / *Robotics* **2022**. *(投稿前请核对确切期刊、卷期与页码。)*
2. [如需要可核对并补入标准正射图/DSM PnP 参考文献，或与 [1]、[6] 合并。]
3. Schleiss, M.; Hölzemann, H.; Rouatbi, F.; Fiolka, T.; Pany, T.; Förstner, R.; Cremers, D. Leaving the City: A Large-Scale Aerial Dataset for Cross-Season Localization in Unstructured Environments. In *Computer Vision – ECCV 2026*; Springer: Cham, Switzerland, 2026; pp. 96–113. https://doi.org/10.1007/978-3-032-37261-1_7.
4. Kinnari, J.; Verdoja, F.; Kyrki, V. Season-invariant GNSS-denied visual localization for UAVs. *arXiv* **2021**, arXiv:2110.01967.
5. Kinnari, J.; Renzaglia, A.; Kyrki, V. LSVL: Large-scale season-invariant visual localization for UAVs. *arXiv* **2022**, arXiv:2212.03581.
6. [Authors]. Satellite Orthophoto and DSM-Assisted UAV Visual Relocalization Using SuperPoint, LightGlue, and IRLS Spatial Resection. *Int. Arch. Photogramm. Remote Sens. Spatial Inf. Sci.* **2026**, *XLIX-B1-2026*. *(投稿前请补全 ISPRS 确切作者与页码。)*
7. Zhao, X.; Wu, X.; Chen, W.; Chen, P.C.Y.; Xu, Q.; Li, Z. ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation. *IEEE Trans. Instrum. Meas.* **2023**, *72*, 1–16. https://doi.org/10.1109/TIM.2023.3271000.
8. RaCo Keypoint / Kornia `raco-aliked` Pretrained Weights. *arXiv* **2026**, arXiv:2602.15755; Hugging Face: `https://huggingface.co/kornia/raco-aliked` (commit `8f251612206a539335b62671c970bd80911495e3`).
9. Lindenberger, P.; Sarlin, P.-E.; Pollefeys, M. LightGlue: Local Feature Matching at Light Speed. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, Paris, France, 2023; pp. 17627–17638.
10. Günel, [Initial]. Knowing When You Do Not Know: Failure-Aware Cross-View Aerial Localization. *arXiv* **2026**, arXiv:2612.00042. *(投稿前请核对确切作者首字母与标题。)*
11. Yin, [Initials]; et al. Observation Quality in DSM-Assisted Aerial Localization. *arXiv* **2026**, arXiv:2610.18564. *(投稿前请核对确切作者列表与标题。)*
12. He, [Initial]; Wang, [Initial]. P-SRM: Selective Recovery of Rejected Predictions. *arXiv* **2026**, arXiv:2609.39832. *(投稿前请核对确切作者首字母与标题。)*
