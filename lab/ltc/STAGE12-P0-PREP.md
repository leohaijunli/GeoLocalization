# Stage12 P0 投稿前补强记录（Sensors）

> 目标：完成投稿 `Sensors` 前的三项 P0：①同址跨季节短片段对照；②held-out 叙事/门限敏感性与失败帧分析；③实时性口径与延迟/硬件统计。
> 数据与脚本位于临时工作目录 `C:\Users\leeli\AppData\Local\Temp\opencode\trailfix-ltc`；仓库默认值未因本 P0 改动。

## 1. 跨季节短片段对照（夏季 2022-06-10 vs 冬季 2022-02-23）

### 1.1 为什么是 11 s 短片段

对同一森林子区（与 `forest_long_31s` 相同搜索边界 `(357850, 5613850, 359050, 5615850)`、同一 2023 年底图、相同 9 个瓦片）扫描 6 个航次后，只有三个航次覆盖该子区：冬 `2022-02-23-11-45`（forest_long 所用）、冬 `2022-02-23-15-53`、夏 `2022-06-10-10-42-22`。夏季满足严格 staging 约束（所有 50 Hz 帧 4 角足迹在界内、森林覆盖 ≥95%、连续 50 Hz）的最长连续段为 **11.7 s（584 帧，index 167577–168160）**，选其中 **12 帧 @1 Hz（index 167600–168150，11 s）** 作为可运行片段；无法构造与 forest_long 31 s 完全等长的严格夏季片段。

### 1.2 实验协议

- 夏季片段：`forest_summer_11s`，campaign `2022-06-10-10-42-22`，12 帧（1 Hz），森林覆盖最低 96.2%，2206 个 IMU 样本；底图复用 `forest_long_31s` 的同一 2023 ortho+DSM（SHA 相同）。
- 冬季对照：`forest_long_31s` 的**前 12 帧**（109500–110050，11 s，因果截断与完整 32 帧前 12 帧逐位一致）。
- 每个片段对比两种视觉前端：
  1. **baseline**：Stage11 strict-only（全局搜索，无 adaptive）；
  2. **Phase 4**：因果先验 + adaptive relaxed acceptance（由 baseline 视觉导出 causal prior；同上回放参数）。
  - 冬季 12 帧两种前端均实际重放；夏季 baseline 12/12 no_match（无任何 strict fix → 因果先验为空），Phase 4 实际重放也为 12/12 no_match（0 soft / 0 accepted，见 1.3）。
- 同一 Stage11 ESKF 评估代码、同一森林视觉分支、同一误差口径（1 Hz 水平误差 vs INS 参考）。

### 1.3 结果

| 片段（12 帧 / 11 s） | 版本 | 视觉状态（12 帧） | ESKF 输出 | RMSE | median | P95 | max | ≤5/≤10/≤25 m | 视觉匹配总时延 |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| 夏 2022-06-10（167600–168150） | baseline | no_match 12 | 0（无法初始化） | — | — | — | — | — | 1140.7 s |
| 夏 2022-06-10（167600–168150） | **Phase 4** | **no_match 12, 0 soft / 0 accepted** | 0（无法初始化） | — | — | — | — | — | 1140.4 s |
| 冬 2022-02-23 前 12 帧（109500–110050） | baseline | fix 2 / no_match 10 | 11 | 29.20 | 9.93 | 63.04 | 80.90 | 0/6/9 | 1185.4 s |
| 冬 2022-02-23 前 12 帧（109500–110050） | **Phase 4** | fix 10 / amb 1 / no_match 1 | 12 | **8.96** | **5.69** | **15.95** | **18.53** | **5/9/12** | **327.3 s (3.6×)** |

夏季片段（`forest_summer_11s`，12 帧）数据：
- 每帧 `max_pnp_inliers` = `[10, 9, 10, 12, 0, 5, 5, 5, 6, 6, 6, 6]`，**全部 < 20**；12/12 `no_match`，ESKF 从未初始化（0 输出）。
- **Phase 4 实际重放结果**：`forest_summer_11s_phase4_visual.json` 12/12 `no_match`，`0 soft / 0 accepted`，与 baseline 完全一致；原因是 relaxed PnP 仍需 ≥20 内点，所有帧无 soft candidate，`_accept_soft_records` 无可验收对象；因果先验也为空。
- 备注：夏季 baseline 视觉回放实际耗时 1140.7 s，Phase 4 为 1140.4 s（约 95 s/帧，CPU-only，均走全局搜索）；冬季前 12 帧 baseline 为 1185.4 s，Phase 4 因 prior-local 命中降到 327.3 s。

**结论（诚实负结果）**：
1. 在 2023 年底图（冬季/早春无叶或不同物候）上，夏季 2022-06-10 叶冠期同一森林子区的 RaCo-ALIKED + LightGlue 匹配几乎失效（max PnP inliers 0–12，没有一帧达到 20 门限）；**跨季节差异在对应点层面就已经断裂，不是验收层能恢复的问题**。
2. 因此当前方法/匹配器**不能宣称跨季节鲁棒**；这与 LTC 论文强调的"跨季节 + 非结构化环境"难点一致，也解释了为什么 LTC 基准强调 season-invariant 表示/匹配器（SE2-LoFTR、LSVL 等）。
3. 冬季匹配 12 帧对照验证了 Phase 4 在短片段上同样有效（RMSE 29.20→8.96，−69%；12/12 输出 ≤25 m；3.6× 提速），说明 Phase 4 的收益本身不依赖长轨迹。
4. **论文处理建议**：把该实验作为"跨季节失败边界"的诚实证据写入 limitations/discussion，而不是把它写成正面的跨季节泛化结果；若要正面跨季节结论，需要 P1 的季相不变匹配器（SE2-LoFTR/LSVL）或大航线夏/秋/冬 2024 多季片段（且选区需避开纯密林/前先检查 PnP 内点可达性）。

## 2. Held-out 叙事与门限敏感性（可直接用于论文）

### 2.1 场景分工

| 角色 | 场景 | 用途 |
|---|---|---|
| 门控设计/标定 | `forest_long_31s`（冬 2022-02-23，31 s，32 帧，森林） | 用 17 帧离线候选回放做门控消融并确定 Phase 4 默认值；不用于外部泛化结论 |
| 跨地形外部评测 | `water_long_31s`（水，31 s，32 帧）、`suburb_long_31s`（郊区/城区，31 s，32 帧） | 冻结 Phase 4 默认参数后直接评估，不做任何再调参；报告召回、误差与时延权衡 |
| strict 回归校验 | 6 个短用例（forest01/suburb01/urban01/forest02/water_base/water_landmark） | adaptive 关闭时与冻结基线 `regress_short/summary.json` 逐位一致，验证 strict 路径无损 |

**论文表述（诚实版）**：Phase 4 的门限（OR prior∨consensus、共识抑制、10° 航向下限、100 m 半径上限、40 m σ 下限、协方差尺度 1.2/1.4/1.6）均在 `forest_long_31s` 上标定；`water_long_31s` 与 `suburb_long_31s` 作为跨地形评测场景冻结使用。由于样本只有 3 条长轨迹，这仍是**跨地形外部验证**而非严格统计意义上的独立测试集；最终稿应再补独立 held-out 片段（P1）。

### 2.2 门限敏感性（forest_long_31s 17 帧离线候选回放，BASE = OR 先验∨共识 + 共识抑制）

| 配置 | 范围 | n_ok | amb | 中位 (m) | max (m) | >25 m 误收 | 结论 |
|---|---|---:|---:|---:|---:|---|---|
| **BASE** | 全局 | 17 | 0 | 6.4 | 23.3 | 无 | strict 5 + 软 12 |
| BASE | 局部+回退 | 17 | 1 | 6.4 | 19.2 | 无 | 109650 局部双簇 → ambiguous |
| AND（仅 prior_consensus） | 全局 | 10 | 0 | 6.9 | 23.3 | 无 | 丢 7 帧，召回过低 |
| 无先验（仅共识） | 全局 | 11 | 0 | 6.4 | 23.3 | 无 | 丢 6 帧 prior-only 软 fix |
| 无共识（仅先验） | 全局 | 16 | 2 | 6.9 | 16.3 | 无 | 丢 109500（无先验），伪歧义增多 |
| `min_inlier_ratio=0.30` | 全局 | 15 | 1 | 5.5 | 16.3 | 无 | 丢 110100/110800 |
| `max_median_px=5` | 全局 | 15 | 0 | 7.9 | 23.3 | 无 | 丢 109800/109850 |
| `prior_max_radius_m=90` | 全局 | 17 | 0 | 6.4 | **14.6** | 无 | 单帧调参收益，未采纳 |
| `prior_min_heading_deg=15/25` | 全局 | 17 | 1 | 6.4 | **59.7** | **110500** | **放宽航向门即引入误收** |
| `allow_partial_geometry` | 全局 | 17 | 0 | 6.4 | 23.3 | 无 | 本数据无增益 |

关键结论：
- **OR 门 + 共识抑制**在召回 17/17 与误收 0 之间最优；AND 召回太低。
- **航向门是唯一误收隔离器**：110500 的 59.7 m / 66.8 m 误收 yaw 为 11.9° / 13.4°，被 10° 下限拒绝；全部真值 fix 的 yaw ≤ 6.6°。这是最需要写进论文的敏感性结论。
- 位置半径在本数据不是判别器（通过候选 max dprior=93.1 < 100），100 m 上限只是抗漂移兜底。
- 验收软 fix 中位误差 6.4 m、max 23.3 m；max 接近 25 m 线（109650，23.3 m），是已知边界样本。

### 2.3 失败帧/边界分析（论文"适用边界"素材）

1. **forest 剩余 no_match（5 帧：109900/110100/110850/110900/110950）**：max PnP inliers 均 <20，relaxed PnP 无法成解；ESKF 靠 coast/VO 桥接后误差仍 ≤5.5 m。另有匹配非确定性：110100 在存盘候选上 19 inliers（<20）→ no_match，在另一轮 25 inliers（可回收），属阈值边界翻转。
2. **forest Phase 4 最大误差帧 110150（21.77 m）**：基线同为 22.78 m 的难 strict 帧，非 Phase 4 回归；109550/109950 等 ±3 m 波动来自 ESKF 轨迹整体变化，strict fix 本身未变。
3. **water 瓶颈在几何门而非匹配器**：诊断帧 76000 有 79 inliers，0 次物理门失败、21 次 `geometry` 失败（全部来自 `centre_in`）、82 次 `too_few_pairs`；高内点候选 hull=0.18、cells=3 达标，仅 `centre_in`（相机主点不在内点凸包）失败。水域匹配集中在岸线/岸边结构，凸包不含画面中心，因此 Phase 4 软验收救不了水域，且 27/32 帧回退全局导致无提速；这是 `water_landmark` 分支存在的原因。
4. **suburb median 回退（4.13→6.06 m）、≤5 m 18→14**：Phase 4 引入 `candidates` 后触发 Phase 1 多候选融合（12 帧更新、6 歧义、23 候选）；尾部改善（P95 17.39→10.71、max 22.88→13.54）但典型帧略被拉偏，属 Phase 1 融合叠加效应而非 strict 回归。
5. **负结果（见 `STAGE12-LITERATURE-REVIEW-AND-IMPROVEMENTS.md` 4A/4B）**：软候选真实误差不可由 PnP/先验诊断预测（全特征 corr≈0）；共识簇空间离散度对选中位姿无正预测力，仅先验航向裕度/共识 tiles 方向支持且导航增益很小、不稳健。

## 3. 实时性口径、延迟与硬件

### 3.1 硬件与软件环境

- CPU-only 笔记本：12th Gen Intel Core i7-1255U（10 核 / 12 逻辑线程），16.8 GB RAM，Windows（NT 10.0.26300），无 GPU。
- Python 3.13.5，NumPy 2.2.6，OpenCV 4.12.0，onnxruntime 1.23.2；匹配器 RaCo-ALIKED (k512) + LightGlue (k512) ONNX。
- 视觉匹配以 `--threads 4` 运行；ESKF 离线评估本身约 5–11 s/32 帧（不含视觉匹配）。

### 3.2 每帧视觉匹配延迟（来自冻结 visual JSON `latency_ms`，表内单位 s）

| 场景 | 版本 | 帧数 | 总时延 (s) | 均值 (s) | 中位 (s) | P95 (s) | max (s) | 搜索模式 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| forest_long_31s | baseline | 32 | 3123.6 | 97.61 | 96.77 | 103.19 | 118.64 | global×32 |
| forest_long_31s | Phase 4 | 32 | **947.4** | 29.60 | **4.99** | 93.55 | 96.04 | prior_local×23, fallback×7, global×2 |
| water_long_31s | baseline | 32 | 2858.3 | 89.32 | 92.43 | 99.18 | 100.78 | global×32 |
| water_long_31s | Phase 4 | 32 | 2773.2 | 86.66 | 94.82 | 119.77 | 136.62 | prior_local×4, fallback×27, global×1 |
| suburb_long_31s | baseline | 32 | 2859.1 | 89.35 | 88.83 | 97.64 | 110.65 | global×32 |
| suburb_long_31s | Phase 4 | 32 | **466.7** | 14.58 | **4.64** | 85.00 | 85.64 | prior_local×28, fallback×3, global×1 |

- 总时延提速：forest **3.3×**（3123.6→947.4 s）、suburb **6.1×**（2859.1→466.7 s）、water **1.0×**（回退 27/32，无提速）。
- 口径说明：`forest_long_31s_candidates_visual.json` 的总时延为 2825.2 s，与冻结基线 `forest_long_31s-visual.json` 的 3123.6 s 不是同一文件；论文统一采用主基线文件口径：**3124 s → 947 s（3.3×）**（`STAGE12-PHASE4-IMPLEMENTATION.md` 已同步修正）。

### 3.3 1 Hz 口径与论文写法

- **1 Hz 指查询/轨迹采样率**（50 Hz 相机每 50 帧取 1 帧 query，共 32 帧 / 31 s），**不等于** CPU 上每帧 1 s 内完成匹配。
- 视觉地图匹配在主线程外异步执行，ESKF 以历史时间戳回填并重传播（`DelayedStateBuffer`，OnlineConfig 默认 `max_horizon_s=40 s` 覆盖全局匹配 6–27 s 尾部及更长尾延迟）；本文/本评估使用冻结视觉结果的离线回放。
- 因此论文应写为：**"1 Hz trajectory-rate, asynchronous delayed-fusion evaluation"**，不要写 "real-time 1 Hz"；如要主张在线/实时，需补 GPU/并行化吞吐与端到端延迟实测（P1/P2）。
- 建议 limitation 句：*"Map matching is the dominant cost; on a CPU-only laptop the prior-local median is ~5 s/frame, while global fallback tails reach ~85–96 s/frame. The present evaluation therefore uses a 1 Hz trajectory sampling rate with offline/delayed fusion rather than claiming real-time 1 Hz processing."*

## 4. P0+ 跨季节前端/参考图可行性诊断

### 4.1 LoFTR dense matcher（oracle tile 上界诊断）

**协议**：用 INS 真值只做“选对 550 m 瓦片”的 oracle 选择，然后在该瓦片上试 4 个 90° 航向旋转；Kornia `LoFTR(pretrained='outdoor')`，输入 512/长边重采样；PnP 用 20 内点、ratio=0.10、max_median=7 px（放松 ratio 是为了观察 dense matcher 的几何上限）。这是匹配器可行性上界，不是完整定位实验；CPU 4 线程约 52 s/帧（4 旋转）。

| 帧（夏） | RaCo-ALIKED+LG baseline max PnP inliers | LoFTR conf≥0.2 matches | LoFTR PnP inliers | 位姿误差 (m) |
|---|---:|---:|---:|---:|
| 167600 | 10 | 210 | 31 | **45.06（误锁）** |
| 167650 | 9 | 178 | 26 | 10.54 |
| 167700 | 10 | 198 | 31 | 5.48 |
| 167750 | 12 | 141 | 19 | —（<20） |

- conf=0.5 时（167600）只剩 39 matches / 8 inliers；conf=0.2 显著增加候选，但 inlier ratio 仅 **0.13–0.16**（< strict 0.30，也 < Phase 4 relaxed 0.20）。
- 放松 ratio 到 0.10 后，**4 帧中 2 帧得到 5.5/10.5 m 级位姿，1 帧 19 内点不足，1 帧误锁 45 m**——说明 LoFTR 能恢复部分夏季对应点，但**单靠 dense matcher + 放松门不够**，必须配合多帧/多 tile 共识、DSM 结构验证与全局先验来剔除 45 m 误锁。
- 这个结果支持架构：**L1 dense matcher（SE2-LoFTR/LoFTR）+ 重新标定的 weak-pose 验收（Phase 4 的 ratio/inlier 门需按 dense matcher 分布重定）+ L2 全局 fallback/多帧消歧**，而不是继续在 Phase 4 现有稀疏 matcher 阈值上微调。

### 4.2 多时相正射底图（L0）

- 目标：取同一森林瓦片的夏季/叶冠期 NRW DOP（替代 2023 冬春底图）做同协议对照。
- 阻塞：`www.opengeodata.nrw.de` / `opengeodata.nrw.de` 从本机 **ConnectTimeout**（2026-12-23 多次重试失败），无法下载多时相瓦片；已有缓存只有 2023 瓦片。
- **重要替代发现**：扫描 6 个航次在已有缓存底图区域上的覆盖，发现 `suburb_long_31s` 的缓存底图（tiles 363–365 × 5669–5671，2023）同时被大航线三季覆盖：
  - 夏 `2022-06-14-10-16-48`：1743 帧（215377–217119）
  - 秋 `2022-10-19-14-14-59`：2303 帧（176038–178340，已有 suburb_long_31s 由此航次截取）
  - 冬 `2024-01-29-12-31-01`：1952 帧（163638–165589）
- 因此不需要下载新瓦片，就能在**同一郊区底图**上做夏/秋/冬三季同址对照（P1 首选）；`water_long` 区域也被全部 6 航次覆盖，但水域存在 `centre_in` 瓶颈；`forest_long` 区域只有冬季和夏季 2022-06-10（已证负结果）。
- **已完成**：三季 12 帧对照结果见 `STAGE12-P1-MULTISEASON.md`（秋/冬 12/12 strict fix、RMSE 3.3–3.6 m；夏 9/12 strict fix、RMSE 25.45 m，Phase 4 夏负收益 RMSE 34.92 m）。

### 4.3 SE2-LoFTR

- 官方 repo 需要 `torchvision`/`einops`/`e2cnn` 与 Google Drive 权重；当前 `.venv` 只有 torch 2.16 CPU + kornia 0.9.2（无 torchvision/einops/e2cnn）。本次用 Kornia LoFTR 作为 dense matcher 代理先验证“dense 是否能在夏季产生对应点”；SE2-LoFTR 作为旋转等变升级留待依赖/权重可得后接入（预期主要改善航向/召回，不改变“需验收+全局 fallback”的结论）。

## 5. 与 P0 对应的待办状态

- [x] 夏季 2022-06-10 同一森林子区 11 s 片段 staging（12 帧，同 2023 底图，INS 切片）。
- [x] 夏季 baseline 视觉回放与跨季节评测（12/12 no_match；Phase 4 代码路径判定 0/12；冬季 12 帧对照 RMSE 29.20→8.96）。
- [x] held-out 叙事、门限敏感性表、失败帧分析整理（第 2 节）。
- [x] 延迟分布、硬件环境、1 Hz/实时性口径（第 3 节）。
- [x] P0+ LoFTR oracle 诊断（4 帧；dense 可恢复部分帧但存在 45 m 误锁，需 weak-pose 验收+全局 fallback）。
- [ ] P0+ 多时相底图对照（NRW 站点 ConnectTimeout，阻塞；替代方案：用已缓存 suburb 底图做大航线夏/秋/冬三季对照，P1）。
- [ ] P0+ SE2-LoFTR 接入（缺 torchvision/e2cnn/权重）。
- [x] 夏季 Phase 4 实际回放（12/12 no_match，0 soft / 0 accepted，与 baseline 一致）。
