# Stage12 P1：大航线郊区三季同址对照（夏 2022-06-14 / 秋 2022-10-19 / 冬 2024-01-29）

## 目的

森林同址夏季片段（2022-06-10）在 RaCo-ALIKED+LightGlue 下 0/12 PnP，跨季节差异在对应点层断裂。
为检验 Phase 4 与当前匹配器在**非密林/有人造结构**的跨季节场景是否有效，选择已有缓存底图的
`suburb_long_31s` 区域（同边界 `(363450, 5669450, 365050, 5671050)`、同 2023 ortho+DSM）做三季对照：

- 夏 `suburb_summer_11s`：campaign `2022-06-14-10-16-48`，12 帧（1 Hz，215700–216250），最低郊区覆盖 60.8%
- 秋 `suburb_long_31s` 前 12 帧：campaign `2022-10-19-14-14-59`，176400–176950（已有 32 帧冻结结果的因果前 12 帧）
- 冬 `suburb_winter_11s`：campaign `2024-01-29-12-31-01`，12 帧（1 Hz，163900–164450），最低郊区覆盖 67.5%

三个 12 帧片段均位于同一郊区补丁，INS 轨迹中心相距约 120–160 m（最小 59 m，位于同一底图区域内），但非逐帧同一位置。

## 协议

- `baseline`：Stage11 strict-only，全局搜索（无 adaptive）。
- `Phase 4`：由各自 baseline 视觉导出 causal prior（`dump_causal_prior_injected.py`），再以
  `--adaptive-acceptance` 同默认参数重放（`replay_suburb_season.py phase4`）。
- 同一 Stage11 ESKF 评估代码、同一 suburb 视觉分支、同一 INS 误差口径；`eval_suburb_seasons.py`。
- 季节差异只来自航次/物候/光照，底图相同（2023 瓦片）。

## 结果

| 季节 | 版本 | 视觉状态（12 帧） | ESKF RMSE | median | P95 | max | ≤5/≤10/≤25 m | 匹配总时延 |
|---|---|---|---:|---:|---:|---:|---|---:|
| 秋 2022-10-19 | baseline | fix 12 | 3.62 | 3.13 | 5.78 | 6.14 | 9/12/12 | 1066.7 s |
| 秋 2022-10-19 | **Phase 4** | fix 12（strict 18 candidates） | 4.87 | 4.38 | 7.04 | 7.52 | 6/12/12 | **135.7 s (7.9×)** |
| 冬 2024-01-29 | baseline | fix 12 | 3.31 | 2.55 | 5.45 | 6.03 | 11/12/12 | 1119.1 s |
| 冬 2024-01-29 | **Phase 4** | fix 12（strict 27 candidates） | 3.42 | **1.94** | 6.06 | 6.59 | 9/12/12 | **156.0 s (7.2×)** |
| 夏 2022-06-14 | baseline | fix 9 / no_match 3 | 25.45 | 16.42 | 44.36 | 56.66 | 1/2/8 | 1122.3 s |
| 夏 2022-06-14 | Phase 4（旧） | fix 9 / ambiguous 3（strict 9, relaxed_prior 10） | 34.92 | 19.91 | 61.59 | 67.62 | 1/2/7 | 227.9 s (4.9×) |
| 夏 2022-06-14 | **Phase 4（P1 规则，新默认）** | fix 10 / ambiguous 2（strict 14, relaxed_prior 6） | **25.67** | 17.73 | 46.31 | **56.66** | 1/2/7 | 643.8 s (1.7×) |

关键观察：
1. **有人造结构郊区，秋/冬两季对当前匹配器很稳**：12/12 strict fix、RMSE 3.3–3.6 m；Phase 4 无软 fix，主要贡献是 prior-local **7.2–7.9× 提速**；因引入 `candidates` 触发 Phase 1 多 fix 融合，秋/冬精度有轻微变化（冬 median 2.55→1.94，RMSE 3.31→3.42；秋 RMSE 3.62→4.87）。
2. **夏季郊区虽退化但仍有 9/12 strict fix（RMSE 25.45 m）**，明显好于同季纯森林 0/12；再次说明跨季节退化是**地形相关**的。
3. **夏季郊区旧 Phase 4 出现负收益**（RMSE 25.45→34.92、max 56.66→67.62），根因：
   - 夏季 baseline 先验误差大（RMSE 25 m、个别帧 45–57 m），prior-local 搜索在 216000/216050/216200 等帧只找到 `relaxed_prior` 候选并判为 ambiguous/软 fix；
   - `relaxed_prior` 软 fix 接受后“软命中即跳过全局回退”，错误的局部解锁死阻止了全局纠错（如 216200：baseline 11.83 m → 旧 Phase 4 56.13 m；216000 20.21→28.69；216250 29.39→67.62）。
4. **P1 规则修复有效**：只有共识模式或 hull ≥0.30 的 prior-only 软 fix 才允许跳过 global fallback。夏季郊区重放后：
   - 216000/216050/216200 触发 fallback_global 并找回 **strict** 位姿（216000 错误 28.69→12.59、216200 56.13→27.45、216250 67.62→25.36）；
   - 整体 RMSE 34.92→**25.67**（与 baseline 25.45 基本一致）、max 67.62→**56.66**、P95 61.59→46.31；median 19.91→17.73（仍略差 baseline 16.42），≤25 m 仍 7 vs baseline 8；
   - 代价：fallback_global 6/12 帧，时延 227.9→643.8 s（仍 1.7× 快于 baseline 1122.3 s）；这是精度恢复与算力之间的明确权衡。
   - 对旧长场景默认的影响：仅 `forest_long_31s` 的 110500（prior-only hull=0.29<0.30 → 多一次 global fallback；baseline 该帧本为 no_match，预计位姿不变、时延 +~90 s）；`water_long_31s` / `suburb_long_31s` 无 prior-only hull<0.30 的接受候选，不受影响。

## 统计汇总（frame-level bootstrap，5000 次重采样，说明性 CI）

| 场景 | 版本 | RMSE [95% CI] | median [95% CI] | P95 [95% CI] |
|---|---|---|---|---|
| forest_long_31s | baseline | 21.59 [13.41, 30.64] | 12.83 [9.38, 16.12] | 34.20 [21.77, 80.90] |
| forest_long_31s | Phase 4 | 8.09 [5.84, 10.24] | 4.89 [3.33, 6.59] | 15.95 [10.59, 21.77] |
| water_long_31s | baseline | 31.86 [24.43, 38.48] | 20.83 [10.23, 32.05] | 59.42 [45.17, 71.73] |
| water_long_31s | Phase 4 | 15.76 [12.38, 19.08] | 10.87 [7.46, 15.94] | 28.20 [21.42, 37.52] |
| suburb_long_31s（前 12 帧） | baseline | 3.62 [2.70, 4.47] | 3.13 [2.23, 4.30] | 5.78 [3.59, 6.14] |
| suburb_long_31s（前 12 帧） | Phase 4 | 4.87 [3.73, 5.84] | 4.38 [2.65, 6.22] | 7.04 [6.16, 7.52] |
| suburb_summer_11s | baseline | 25.45 [15.97, 34.83] | 16.42 [10.73, 29.55] | 44.36 [26.75, 56.66] |
| suburb_summer_11s | Phase 4 | 34.92 [21.75, 46.01] | 19.91 [10.88, 47.85] | 61.59 [39.57, 67.62] |
| suburb_winter_11s | baseline | 3.31 [2.38, 4.17] | 2.55 [1.86, 4.07] | 5.45 [3.59, 6.03] |
| suburb_winter_11s | Phase 4 | 3.42 [2.12, 4.51] | 1.94 [1.64, 4.18] | 6.06 [3.00, 6.59] |

说明：按帧独立重采样，未考虑帧间轨迹相关性；仅作描述性不确定性（论文里需注明显著性检验/多飞行样本有限），结果文件 `long_assets/p1_bootstrap_summary.json`。匹配非确定性此前已记录（如 forest 110100 在 19/25 inliers 之间翻转），本表为冻结视觉输出下的条件统计。

## P1 修补：prior-only 软 fix 不再无条件跳过全局回退

**代码改动**（`lab/ltc/ltc_forest_vision.py`）：
- `AdaptiveAcceptance` 新增 `fallback_skip_min_hull: float = 0.30`（CLI `--adaptive-fallback-skip-min-hull`）。
- `visual_row`：prior-local 软 fix 要被接受并跳过 global fallback，需满足：
  - 共识模式（`relaxed_consensus` / `relaxed_prior_consensus`），或
  - 所有接受的 soft pose 的 `hull_fraction >= fallback_skip_min_hull`。
- prior-only 且 hull 较低（如夏季郊区 0.19–0.29）时，保留 accepted soft 暂不结算，继续跑 global fallback；若全局找到 strict fix 则以 strict 为准，否则再按软验收结算。
- 新增测试 `test_visual_row_weak_prior_only_soft_forces_global_fallback`；相关测试 `test_stage12_phase4 + test_stage12_multifix + test_ltc_forest + test_stage2_upgrades` = **56 tests OK**。

**夏季郊区重放（P1 规则）**：`suburb_summer_11s_phase4_p1_visual.json` 已完成；status = visual_fix 10 / ambiguous 2（strict 14, relaxed_prior 6）；search = global 1, prior_local 5, fallback_global 6；RMSE 25.67、median 17.73、P95 46.31、max 56.66、≤5/≤10/≤25 m = 1/2/7、时延 643.8 s。旧 Phase 4 为 RMSE 34.92、median 19.91、P95 61.59、max 67.62、≤25 m 7、时延 227.9 s；修复恢复了精度尾部并避免错误局部锁死，同时保留 1.7× 相对 baseline 的提速。

## 后续改进（对应本文前面 L0–L3）

- **L1**：SE2-LoFTR/LoFTR dense matcher（oracle 诊断已见夏季林可恢复部分帧，但需 ratio 重标定与误锁验证）。
- **L2**：AnyLoc/LSVL 式全局粗定位 belief，为夏季郊区/森林提供更可靠的先验，避免用 45–57 m 漂移先验做 prior-local 锁死。
- **L3/Phase 4 修补**：prior-only soft fix 不应无条件跳过 global fallback；可要求 consensus（≥2 tiles）或多帧运动一致，或按 prior 协方差/外观退化指标 gate。

## 备注

- 两季 baseline 均已确认存在大量 strict visual_fix：
  - 冬：12/12 `visual_fix`，max PnP inliers 71–108
  - 夏：9/12 `visual_fix`，3 帧 `no_match`（max PnP inliers 49/42/44，可能为 strict ratio/geometry 拒绝，适合检验 Phase 4 软验收）
- 森林三季对照结果见 `STAGE12-P0-PREP.md`（夏 0/12，Phase 4 0 soft）。
