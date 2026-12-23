# Stage12 Phase 4 实施记录：自适应近失配验收（prior / 共识门控）

## 目标

在不改动 `baseline-stage8.1` 与 Stage11 严格（strict）主路径的前提下，回收 `forest_long_31s` 长航迹中因 PnP 近失配（near-miss）而 `no_match` 的帧：

- 严格路径保持逐位不变：`adaptive` 关闭时 `solve_pose` / `solve_pose_info` 与 Phase 1 完全一致；
- 仅当一帧**没有任何 strict 位姿**时，才对该帧的 relaxed PnP 近失配做受控验收；
- 软验收必须由**因果 ESKF 先验一致性**或**多 tile 空间共识**至少之一门控，绝不接受孤立近失配；
- 软候选永不压过、也永不扰动 strict 帧；软 fix 的观测协方差按模式保守放大；
- 搜索从「全图 4 旋转 × 28 窗」收缩为「先验局部 tile」，软 fix 命中即跳过全局回退以省时。

## 算法细节

### 1. relaxed PnP 与 strict/soft 分流

文件：`trailfix/core/matcher.py`、`lab/ltc/ltc_forest_vision.py`

- 新增 `PnpAttempt` dataclass：单次 PnP 的完整诊断（`pose`、`count`、`total`、`raw_inliers`、`median_px`、`hull_fraction`、`grid_cells`、`centre_in`、`physical_ok`、`reason`）。
- `_solve_pnp_attempt` 为唯一 PnP 内核，strict 与 relaxed 仅以阈值参数区分：
  - strict `solve_pose`：`min_inlier_ratio=0.30`、`max_median_px=4.0`、`min_hull=0.10`、`min_cells=4`，`enforce_geometry_gate=True`；
  - relaxed `solve_pose_relaxed`：`min_inlier_ratio=0.20`、`max_median_px=7.0`、`min_hull=0.06`、`min_cells=3`，但 `pose.geometry_ok` 仍按 strict 阈值回填（`strict_partial_reference=True`），低覆盖近失配标为 partial geometry。
- RANSAC 本身与 `min_inlier_ratio` 无关（比例只是后处理门限），因此同一对 correspondences 下 relaxed 与 strict 的位姿解逐位一致；`_strict_attempt` 再施加 strict 原始比例门限，保证 adaptive 路径下的 strict 集合与 Phase 1 相同（见测试 `test_strict_attempt_preserves_raw_ransac_ratio_gate`）。
- `_run_search`（adaptive 开启）对每一对调用 `solve_pose_relaxed`：
  - `_strict_attempt` 通过 → `acceptance_mode="strict"`，入 `poses`；
  - 否则 → `acceptance_mode="soft"`，入 `soft_records`（含 `turns` / `tile` / `attempt`）。
- `_strict_attempt` 判定：`physical_ok` 且 `raw_inliers/total >= 0.30` 且 `count/total >= 0.30` 且 `median_px <= 4.0` 且（`hull >= 0.10` 且 `cells >= 4` 且 `centre_in`）；`allow_partial_geometry` 时退化为 PnP 可观测秩 `>= min_pos_rank`。

### 2. 软验收门控 `_accept_soft_records`

输入：一帧的全部 `soft_records`、该帧因果先验 `PriorHint | None`、`AdaptiveAcceptance` 配置。

1. **硬物理/几何筛**（进入聚类前）：`physical_ok` 且 `centre_in` 且 `count/total >= min_inlier_ratio(0.20)` 且 `median_px <= max_median_px(7.0)` 且 `hull_fraction >= min_hull(0.06)` 且 `grid_cells >= min_cells(3)` 且（`geometry_ok` 或允许 partial）。不满足者直接丢弃，计入 `soft_records_valid`。
2. **空间聚类**：按 `Pose.key`（geometry_ok、inliers、hull、-median）降序，贪心把水平距离 `<= consensus_radius_m(20 m)` 的候选并入首簇。
3. **每簇判定**（仅用 `geometry_ok` 成员，除非 `require_strict_geometry=False`）：
   - `consensus_ok`：簇内**互异 tile 数** `>= min_consensus_tiles(2)`；
   - `prior_ok`：簇内存在成员通过先验门（见 §3）；
   - 两者皆否 → 该簇 `rejected`。
4. **模式与候选选取**：
   - `prior_ok 且 consensus_ok` → `relaxed_prior_consensus`，候选池 = 先验一致成员；
   - 仅 `prior_ok` → `relaxed_prior`，候选池 = 先验一致成员；
   - 仅 `consensus_ok` → `relaxed_consensus`，候选池 = 全部合格成员；
   - 每模式取 `Pose.key` 最优者作为该簇代表。
5. **共识抑制**：若存在任一共识簇，则抑制所有「仅先验、单 tile」簇（`suppressed_prior_only`），避免弱证据与强证据并存造成不必要歧义。
6. 输出 `accepted: list[Pose]`（写入 `acceptance_mode`）与 `summary`（`soft_records_valid` / `soft_clusters` / `soft_accepted` / `soft_suppressed_prior_only` / `soft_cluster_modes`）。

### 3. 先验一致性门 `_prior_consistent`

- 位置半径：`sigma_m = max(prior.sigma_m, prior_min_sigma_m=40)`，`radius = min(prior_max_radius_m=100, max(prior_min_radius_m=50, prior_k_sigma=3 · sigma_m))`；候选水平距离 `<= radius` 才通过。
  - `prior_min_sigma_m=40` 是**抗过度自信**下限：ESKF 长时间视觉 coast 后协方差偏小，若直接用协方差会把门限收得过紧、误拒真值；抬到 40 m 相当于放宽到 3σ=120 m，再被 100 m 硬上限截断，故有效半径恒为 100 m。
- 航向角：候选与先验旋转的测地角 `<= max(prior_min_heading_deg=10, prior_heading_k_sigma=2 · prior.heading_sigma_deg)`。本数据 `heading_sigma≈2–3°`，故 2σ≈4–6° 恒小于 10° 下限，有效门限恒为 10°。

### 4. 搜索收缩与全局回退 `visual_row`

- 有先验且提供 `tile_boxes` → `prior_search_plan`（`prior_search_k_sigma=3`、`prior_max_tiles=4`）选局部旋转/tile，`search_mode="prior_local"`；否则全图 `search_mode="global"`。
- 局部搜索后若无 strict 位姿，调用 `_accept_soft_records`；若软验收命中且为 `prior_local`，置 `fallback_skipped_soft=True`，**跳过全局回退**省时；未命中则继续全局回退（复用已缓存 query 特征、跳过已试 `(turns,tile)`）。
- 全局回退后再次尝试软验收（此时 `soft_records` 已合并局部+全局，证据更充分）。
- **strict 优先**：一旦 `strict_count > 0`，置 `soft_accepted=0`、`skipped_strict_present=True`，软候选仅作诊断，绝不进入 `poses`。
- 歧义判定沿用 Stage11：`geometry_ok` 相同、`inliers >= 0.72·best` 且水平距离 `> 25 m` → `ambiguous`（保留 `candidates` 供在线融合，不输出单一 `camera_pose`）。

### 5. 协方差保守放大 `trailfix/core/filter.py`

`ACCEPTANCE_COV_SCALES`（标准差倍率，`observation_cov` 中平方）：

| acceptance_mode | 倍率 | 含义 |
|---|---:|---|
| `strict` | 1.0 | 基线 |
| `relaxed_prior_consensus` | 1.2 | 先验+共识一致，最强软证据 |
| `relaxed_consensus` | 1.4 | 仅多 tile 共识 |
| `relaxed_prior` | 1.6 | 仅单 tile 先验，最弱软证据 |

`quality_scale` 乘以对应倍率；未知/缺失模式回退 1.0（strict）。在线端 `_stage12_multi_fixes` 透传 `acceptance_mode`，使软 fix 在 ESKF 中天然降权。

### 6. 评估端 strict-only 强重捕获 `lab/ltc/ltc_stage11_eval.py`

`strong` 重捕获门新增 `strict_mode` 条件：仅 `acceptance_mode == "strict"`（或缺失，视为 strict）的位姿可触发强重捕获。软 fix 不触发，避免近失配以高置信重置 ESKF。

## 工程鲁棒性措施

| 风险 | 处理 |
|---|---|
| 改动波及 strict 主路径 | adaptive 默认关闭；`_strict_attempt` 复刻 Phase 1 strict 门限；55 项测试 + 6 短用例回归逐位一致 |
| 孤立近失配被误收 | 必须 prior 或 ≥2 tile 共识门控；无先验且无共识的孤立候选一律 `rejected` |
| 过度自信 ESKF 先验误拒真值 | `prior_min_sigma_m=40` 下限抬升，半径取 `min(100, max(50, 3σ))` |
| 先验位置漂移引入远距误收 | `prior_max_radius_m=100` 硬上限（严于 3σ=120） |
| 航向歧义（1/4 旋转对称） | 航向门 `max(10°, 2σ_heading)`；本数据 10° 下限恰好隔离 59.7 m/66.8 m 误收（yaw 11.9°/13.4°） |
| 软 fix 与 strict 并存 | `strict_count>0` 时软候选清零，仅诊断 |
| 弱证据（单 tile 先验）与强证据（共识）并存 | 共识簇抑制单 tile 先验簇，减少伪歧义 |
| 软 fix 污染 ESKF | 观测协方差按模式放大 1.2–1.6×，软 fix 不触发强重捕获 |
| partial geometry 近失配 | 默认 `require_strict_geometry=True` 仅收 `geometry_ok`；显式 `--adaptive-allow-partial-geometry` 才放宽 |
| 局部搜索漏检 | 局部软验收未命中自动回退全局（合并证据再验收） |
| 旧结果兼容 | 无 `acceptance_mode` 字段的旧 JSON 视为 strict，行为不变 |

## 测试

文件：`tests/test_stage12_phase4.py`，共 12 项：

1. 双 tile 共识接受、单 tile（同 tile 不同旋转）拒绝；
2. `_strict_attempt` 保留原始 RANSAC 比例门限（refine 后比例抬过 0.30 仍拒）；
3. 先验门要求 XY 半径 + 航向，禁用先验则拒绝；
4. prior+consensus 模式与 partial geometry 策略（含物理/覆盖门失败不入聚类）；
5. `visual_row` 软验收仅在无 strict 时生效、strict 存在时清零；
6. 共识簇抑制单 tile 先验候选；
7. `visual_row` 局部软命中跳过全局回退、局部软被拒则回退全局；
8. 默认先验门半径上限（90 m 收 / 110 m 拒）与 10° 航向门（12° 拒）；
9. 非 strict 几何不参与共识播种；
10. `ACCEPTANCE_COV_SCALES` 对 `quality_scale` / `observation_cov` 的平方放大；
11. `_stage12_multi_fixes` 透传 `acceptance_mode`；
12. relaxed 接受低比例近失配、strict 拒绝（合成 PnP，12/42=0.286）。

全量回归：`test_stage12_phase4 + test_stage12_multifix + test_ltc_forest + test_stage2_upgrades` = **55 项全部通过**。

## 真实数据消融与结果

数据：`forest_long_31s`（1 Hz，32 帧）。基线 `forest_long_31s_candidates_visual.json`：`visual_fix=11`、`no_match=21`、`ambiguous=0`。对 21 个 `no_match` 中 max PnP inliers ≥ 20 的 **17 帧**离线导出 correspondences 并回放（`pairs_forest_long_replay.json`）；其余 4 帧（`109900`/`109850`/`109900`/`109950` 中 inliers < 20 者）relaxed PnP 仍无法成解。

### 门控消融（17 帧回放，BASE = 默认门控）

`n_ok` = 成功给出 fix（strict + 软）的帧数；`gt25` = 误差 > 25 m 的误收。

| 配置 | 范围 | n_ok | amb | 中位(m) | max(m) | gt25 | 说明 |
|---|---|---:|---:|---:|---:|---|---|
| **BASE** | 全局 | 17 | 0 | 6.4 | 23.3 | 无 | strict 5 + 软 12 |
| **BASE** | 局部+回退 | 17 | 1 | 6.4 | 19.2 | 无 | 109650 局部双簇 → ambiguous |
| AND（仅 prior_consensus） | 全局 | 10 | 0 | 6.9 | 23.3 | 无 | 丢 7 帧，召回过低 |
| 无先验（仅共识） | 全局 | 11 | 0 | 6.4 | 23.3 | 无 | 丢 109800/109850/110250/110500/110800/111000 |
| 无共识（仅先验） | 全局 | 16 | 2 | 6.9 | 16.3 | 无 | 丢 109500（无先验），伪歧义增多 |
| `min_inlier_ratio=0.30` | 全局 | 15 | 1 | 5.5 | 16.3 | 无 | 丢 110100/110800 |
| `max_median_px=5` | 全局 | 15 | 0 | 7.9 | 23.3 | 无 | 丢 109800/109850 |
| `prior_max_radius_m=90` | 全局 | 17 | 0 | 6.4 | **14.6** | 无 | 109650 误差 23.3→14.6 |
| `prior_min_heading_deg=15/25` | 全局 | 17 | 1 | 6.4 | **59.7** | **110500** | 放宽航向门引入 59.7 m 误收 |
| `allow_partial_geometry` | 全局 | 17 | 0 | 6.4 | 23.3 | 无 | 本数据无增益 |

结论：
- **OR（先验 ∨ 共识）+ 共识抑制**在召回（17/17）与误收（0）间最优；AND 召回过低，仅先验丢无先验帧且伪歧义增多。
- **航向门是唯一的误收隔离器**：`110500` 的 59.7 m / 66.8 m 误收 yaw 为 11.9° / 13.4°，被 10° 下限拒绝；全部真值 yaw ≤ 6.6°。放宽到 15°/25° 即引入误收。
- 位置半径在本数据**不是**判别器（通过候选 max dprior=93.1 < 100 上限），100 m 上限是抗先验漂移的保守兜底。
- `prior_max_radius_m=90` 可把 109650 误差从 23.3 降到 14.6，但属对单帧调参，未采纳为默认。

### 验收候选门限裕度（BASE，12 个软 fix）

| 指标 | 实际 | 门限 | 裕度 |
|---|---:|---:|---|
| 最大误差 | 23.3 m | < 25 m | 1.7 m |
| 最小 inlier 比例 | 0.272 | ≥ 0.20 | 0.072 |
| 最大 median | 5.83 px | ≤ 7.0 | 1.17 px |
| 最小 hull | 0.242 | ≥ 0.06 | 充足 |
| 最小 cells | 4 | ≥ 3 | 1 |
| 最大先验距离 | 93.1 m | ≤ 100 | 6.9 m |
| 最大航向差 | 4.8° | ≤ 10° | 5.2° |

各软 fix 模式分布：`relaxed_prior_consensus` 6 帧、`relaxed_prior` 5 帧、`relaxed_consensus` 1 帧（109500，无先验靠共识）。

### 短用例基线回归（adaptive 关闭 = 默认）

当前评估代码重跑 6 短用例，与冻结 `regress_short/summary.json` **逐位一致**：

| 用例 | RMSE | median | P95 | max |
|---|---:|---:|---:|---:|
| forest01 | 8.92 | 6.85 | 16.10 | 18.06 |
| suburb01 | 2.84 | 2.39 | 4.63 | 4.69 |
| urban01 | 2.30 | 1.94 | 3.72 | 4.41 |
| forest02 | 6.56 | 7.05 | 8.81 | 9.71 |
| water_base | 13.53 | 11.72 | 20.15 | 23.60 |
| water_landmark | 13.53 | 11.72 | 20.15 | 23.60 |

strict-only 强重捕获门不影响基线（旧 JSON 无 `acceptance_mode` → 视为 strict）。

### forest_long_31s 实际重放（adaptive 开启 + 因果先验）

用 `--prior-trajectories forest_long_31s_causal_prior.json --adaptive-acceptance` 对 32 帧重新做完整视觉重放（参考窗 tile 缓存命中），再以当前评估代码同口径重跑基线与 Phase 4。

视觉状态：

| 版本 | visual_fix | ambiguous | no_match |
|---|---:|---:|---:|
| Stage11 基线 | 11 | 0 | 21 |
| **Phase 4 自适应** | **25** | **2** | **5** |

ESKF 轨迹指标（1 Hz，同口径重跑）：

| 版本 | outputs | RMSE | median | P95 | max | ≤5 / ≤10 / ≤25 m |
|---|---:|---:|---:|---:|---:|---|
| Stage11 单 fix 基线 | 31 | 21.59 | 12.83 | 34.20 | 80.90 | 1 / 12 / 29 |
| Stage12 Phase1 多候选 | 31 | 21.70 | 12.58 | 34.20 | 80.90 | 1 / 12 / 29 |
| **Phase 4 自适应** | **32** | **8.09** | **4.89** | **15.95** | **21.77** | **17 / 26 / 32** |

要点：

- **RMSE 21.59 → 8.09（-62%）、median 12.83 → 4.89（-62%）、P95 34.20 → 15.95（-53%）、max 80.90 → 21.77（-73%）**，且 32 帧全部收敛到 25 m 内（基线仅 29/31）。
- 增益来自回收原 `no_match` 帧、消除 45–81 m 漂移段：frame2 45.18→5.45、frame3 80.90→8.78（原最大误差帧）、frame14–15 22.9/23.2→9.1/5.4、frame28–29 21.1/21.7→1.8/1.7。
- 剩余 5 个 `no_match`（109900/110100/110850/110900/110950）max PnP inliers 均 < 20，relaxed PnP 仍无法成解，属预期；ESKF 靠 coast/VO 桥接后误差仍 ≤ 5.5 m。
- Phase 4 最大误差帧 110150（21.77 m）在基线即为 22.78 m 的难 strict 帧，非 Phase 4 回归；个别帧 ±3 m 波动（如 109550 11.40→13.84、109950 9.33→12.47）是解析原缺失帧后 ESKF 轨迹整体变化所致，strict fix 本身未变。
- 109500 / 110700 为 `ambiguous`（各 2 个互异候选），交由在线 multi-fix 融合（`multi_fix_updates=3`、`multi_fix_ambiguous=1`、`multi_fix_candidates_used=5`），110700 融合后误差 4.30 m。
- 实际重放存在匹配非确定性：110100 在已存 correspondences 回放中为 25 inliers（可回收），实际重放为 19 inliers（< 20）→ `no_match`，属阈值边界翻转。
- 搜索模式：绝大多数帧 `prior_local`（局部 tile，省时），109500（无先验）走 `global`，109900/110100/110800/110850/110900/110950/111050 触发 `fallback_global`；软 fix 命中即跳过全局回退。
- 32 帧归属（互斥）：单一候选 `visual_fix` 25 帧 = strict 8 + `relaxed_prior_consensus` 6 + `relaxed_prior` 11；`ambiguous` 双候选 2 帧（109500 为 `relaxed_consensus`、110700 为 `relaxed_prior`）；`no_match` 5 帧。软回收（非 strict）共 17 帧 = 11 `relaxed_prior` + 6 `relaxed_prior_consensus`（另 109500 无先验靠 `relaxed_consensus`，计入 ambiguous）。

### 多场景扩展测速与精度（water / suburb）

为验证 Phase 4 的泛化性，对另外两个 31 s 长场景重复同一流程：用各场景冻结的 Stage11 基线视觉导出因果先验（`dump_causal_prior.py`），再以 `--adaptive-acceptance` 重放，最后用同一评估代码在 **forest 视觉默认分支**（landmark=None）上对比基线与 Phase 4。三个场景地形与召回差异极大，构成互补测试。

视觉状态与搜索模式：

| 场景 | 基线状态 | Phase 4 状态 | 基线搜索 | Phase 4 搜索 |
|---|---|---|---|---|
| forest_long_31s | fix 11 / no_match 21 | fix 25 / amb 2 / no_match 5 | global×32 | prior_local×23, fallback×7, global×2 |
| water_long_31s | fix 4 / no_match 28 | fix 5 / no_match 27 | global×32 | prior_local×4, fallback×27, global×1 |
| suburb_long_31s | fix 28 / amb 3 / no_match 1 | fix 29 / amb 2 / no_match 1 | global×32 | prior_local×28, fallback×3, global×1 |

ESKF 精度与时延（1 Hz，同口径 forest 视觉分支）：

| 场景 | 版本 | RMSE | median | P95 | max | ≤5/≤10/≤25 m | 总时延 | 提速 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| forest_long_31s | 基线 | 21.59 | 12.83 | 34.20 | 80.90 | 1/12/29 | 3124 s | — |
| forest_long_31s | **Phase 4** | **8.09** | **4.89** | **15.95** | **21.77** | **17/26/32** | **947 s** | **3.3×** |
| water_long_31s | 基线 | 31.86 | 20.83 | 59.42 | 71.73 | 6/9/18 | 2858 s | — |
| water_long_31s | **Phase 4** | **15.76** | **10.86** | **28.20** | **37.52** | **8/15/29** | 2773 s | 1.0×（无提速） |
| suburb_long_31s | 基线 | 7.62 | 4.13 | 17.39 | 22.88 | 18/29/32 | 2859 s | — |
| suburb_long_31s | **Phase 4** | **6.44** | 6.06 | **10.71** | **13.54** | 14/30/32 | **467 s** | **6.1×** |

关键结论：

- **提速取决于局部软门控命中率**：forest（23/32 局部命中）3.3×、suburb（28/32 局部命中，且多数 strict）6.1×；water 仅 4/32 局部命中、27/32 全局回退，故无提速。Phase 4 的算力收益来自 prior_local 命中，低纹理水域不成立。
- **精度普遍改善**：forest RMSE -62%、water -50%、suburb -15%；water/suburb 的 P95/max 均大幅下降。water 仅回收 2 帧（75150/75550）即靠中段重锚定使 RMSE 减半、≤25 m 从 18→29。
- **suburb median 略降（4.13→6.06）、≤5 m 18→14**：基线 suburb 视觉文件无 `candidates`（单 fix 路径），Phase 4 引入候选后触发 Phase 1 多候选矩匹配融合（12 帧融合、6 歧义、23 候选）。融合改善尾部（P95 17.39→10.71、max 22.88→13.54）但把典型帧略微拉偏，属 Phase 1 融合与 Phase 4 叠加效应，非 strict 路径回归。
- **water 瓶颈在几何门而非匹配**：诊断帧 76000（79 inliers）显示 0 次物理门失败、21 次 `geometry` 失败、82 次 `too_few_pairs`。高内点候选 hull=0.18、cells=3 均达标，唯一失败的是 **`centre_in`（相机主点不在内点凸包内）**——水面匹配集中于岸线/岸边结构，凸包不含画面中心，几何门拒绝 → 无软候选。这正是 Phase 4 软验收救不了水域、而需独立 `water_landmark` 岸线筛选分支（方案 A）的原因。
- **口径说明**：water 生产基线走 landmark 分支（冻结 RMSE 23.61），Phase 4 改的是 forest 视觉分支；上表 water 对比为 forest 视觉同口径（基线 31.86）。Phase 4 将 forest 视觉在水域提升至 15.76，已优于 landmark 分支，但是否切换水域分支属集成决策，不在本阶段。

## 当前限制与下一步

1. 软验收已在 `forest_long_31s` 完成门控标定与回放，并在 `water_long_31s`、`suburb_long_31s` 完成多场景测速/精度验证；
2. 离线回放基于已存 correspondences，实际重放存在 ONNX/数值边界非确定性（个别帧 inlier 数在 20 阈值附近翻转，如 110100 实际重放 19 inliers → `no_match`）；
3. 先验半径/航向门在本数据分别由 100 m 上限与 10° 下限定为常数，`k_sigma`/`heading_k_sigma` 自适应项未生效（先验 σ 较小），仅作为其他场景旋钮保留；
4. 软 fix 误差最大 23.3 m（109650），接近 25 m 判定线；局部搜索下该帧为 ambiguous（双簇），需在线融合消歧；
5. 下一步：Phase 3 更强匹配器（SE2-LoFTR，待 ONNX/GPU）可进一步降低近失配比例；或对 109650 类双簇帧引入跨帧假设消歧。