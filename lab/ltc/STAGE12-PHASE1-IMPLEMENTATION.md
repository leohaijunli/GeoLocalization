# Stage12 Phase 1 实施记录：多候选视觉 fix 矩匹配融合

## 目标

在不改变 Stage11 单 fix 主路径的前提下，为视觉定位增加**多候选假设融合**能力：

- 视觉端保留同一帧内多个位置互异的有效 PnP 候选；
- 在线端不再只信任单一 winner，而是对候选做门控、加权、一致性检查和矩匹配融合；
- 候选离散度 / 模式歧义只作为受控风险项，不能导致 ESKF 忽略高质量观测；
- 融合结果必须与单 fix 路径共享同一套速度重拟合、门控、heading bias 与延迟状态缓冲逻辑。

## 算法细节

### 1. 视觉端候选生成

文件：`lab/ltc/ltc_forest_vision.py`

- `_run_search` 仍返回所有通过 PnP 验收的 `Pose`；
- `_select_candidates`：
  1. 按 `Pose.key` 降序排序（geometry_ok、inliers、hull_fraction、median_px）；
  2. 贪心去重：与已保留候选水平距离 `< MULTI_CANDIDATE_DEDUP_M = 5 m` 的视为重复；
  3. 最多保留 `MULTI_CANDIDATE_MAX = 4` 个；
- 输出字段 `candidates`：
  - `enu_m`
  - `r_world_camera`
  - `inliers`
  - `hull_fraction`
  - `median_px`
  - `geometry_ok`
  - 可选 `info_6x6` / `pixel_sigma` / `observability_rank` / `pos_sigma_range_m`
- `ambiguous` 帧仍然不输出单一 `camera_pose`，但会输出 `candidates`，供在线端融合或后续消歧；
- `no_match` / pregate skip 输出空 `candidates`，保持向后兼容。

### 2. 在线端矩匹配融合

文件：`trailfix/core/online.py`，新增 `AsyncOnlineLocalizer.apply_multi_fix`。

输入：

- `fixes: list[Fix]`：同一时间戳的多个候选；
- `qualities: list[dict | None]`：每个候选的视觉质量；
- `imu` / `noise` / `current_t` / `strong_reacq` / `single_candidate`。

步骤：

1. **输入清洗**
   - 所有候选必须共享同一时间戳（误差 `< 1e-3 s`），否则抛 `ValueError`；
   - 丢弃位置或旋转非有限的候选；
   - 每个候选计算 `R_i = observation_cov(quality)`，无效 / 异常质量字典直接丢弃该候选。

2. **候选门控**
   - 对每个候选执行与单 fix 相同的 `_joint_fix_gate`：
     - 速度门控；
     - 航向门控；
     - NIS 门控。
   - 只有通过门控的候选进入融合；
   - 若没有任何候选通过，按单 fix 路径拒绝该帧，并计入 `delayed_fixes_rejected` / `fixes_gate_rejected` / `multi_fix_rejected`。

3. **加权与数量上限**
   - 候选权重：
     \[
     w_i \propto \frac{1}{\operatorname{mean}(\operatorname{diag}(R_i^{pos}))}
     \]
   - 归一化后最多保留 `multi_fix_max_candidates = 4` 个；
   - 权重和必须有限且大于 0。

4. **水平聚类与模式判别**
   - 以已通过门控、按权重降序的候选为输入；
   - 贪心水平聚类：与某簇种子水平距离 `<= multi_fix_cluster_m = 15 m` 则归入该簇；
   - 第一个簇（包含最强候选）为 dominant mode，仅融合该簇；
   - 其他簇的距离 `d`：
     - `d > multi_fix_multimodal_reject_m = 75 m`：整帧拒绝，计 `multi_fix_ambiguous` 与 `multi_fix_rejected`；
     - `0 < d <= 75 m`：帧计 `multi_fix_ambiguous`，但默认不膨胀位置协方差，仍使用 dominant mode 融合结果。

5. **矩匹配**
   - 位置均值：
     \[
     \bar p = \sum_i w_i p_i
     \]
   - 旋转均值在最高权重候选的切空间计算：
     \[
     \delta_i = \log(R_{ref}^{T} R_i), \quad
     \bar \delta = \sum_i w_i \delta_i, \quad
     \bar R = R_{ref} \exp(\bar \delta)
     \]
   - 默认 `multi_fix_kernel_m = 0`，即 dominant mode 内按逆方差加权；可选高斯核 `exp(-d_i^2 / (2 h^2))` 仅作为后续标定旋钮保留。

6. **融合协方差（默认关闭过保守膨胀）**
   - 基础协方差为候选协方差的加权平均：
     \[
     R_{mix}^{base} =
     \begin{bmatrix}
     \sum_i w_i R_i^{pos} & 0 \\
     0 & \sum_i w_i R_i^{rot}
     \end{bmatrix}
     \]
   - 对加权平均估计而言，该式已相对独立估计的 `sum w_i^2 R_i` 偏保守；同区域地图块候选高度相关，直接叠加 mixture scatter 会重复计不确定性；
   - 两个可选膨胀项默认均为 0：
     - `multi_fix_scatter_scale`：叠加候选离散度 `sum w_i (p_i - p_bar)(p_i - p_bar)^T` 与旋转切空间离散度；
     - `multi_fix_mode_inflation`：叠加 `w_dom * w_sec * d^2`（仅位置块）。
   - 见下方真实数据消融：full inflation 会让高速段 ESKF 观测增益过低；因此默认关闭，仅保留为标定旋钮。

7. **数值鲁棒性**
   - 对称化 `R_mix`；
   - 用特征值分解将最小特征值抬到 `multi_fix_cov_floor = 1e-4`；
   - 非有限结果直接拒绝；
   - 若融合协方差的水平 std 超过 `multi_fix_ambiguity_m = 25 m` 计歧义，超过 `3x` 拒绝（与聚类 reject 共同构成兜底）。

8. **委托单 fix 路径（关键）**
   - 将融合后的 `Fix(t_ref, p_bar, r_bar)` 与 `R_mix` 交给
     `self.apply_delayed_fix(..., r_pose=r_mix)`，而不是直接调用 `buffer.apply_delayed_fix`；
   - 由此自动复用：
     - `VelocityRefitOnlineLocalizer` 的速度重拟合（seed fix 回放、NIS 门控）；
     - 融合后 fix 的 `_joint_fix_gate`；
     - heading bias 观测；
     - delayed state buffer 记录与滞后统计。
   - 历史问题：早期实现直接写 buffer，绕过 refit（forest02 `refit_count = 0`），导致 t=1 有 ~43.6 m 先验滞后无法被拉回；修复后 forest02 才出现真实增益。

9. **强重捕获**
   - `strong_reacq=True` 时不做多候选融合，回退到最高权重单候选的原有 inflation 路径，并传递该候选的 `r_pose`。

### 3. 评估端接入

文件：`lab/ltc/ltc_stage11_eval.py`

- 新增 `_stage12_multi_fixes`：
  - 只接受 Stage12 `pose` schema（含 `enu_m` 与 `r_world_camera`）；
  - 跳过旧 landmark schema（`candidates` 元素为嵌套 `pose`/`window` 等）；
  - 跳过非 3 维位置、非 3x3 旋转、非有限或构造失败的候选；
  - 仅当有效候选 `> 1` 或 `status == "ambiguous"` 且存在有效候选时走 `loc.apply_multi_fix(...)`；
- 有单 fix 或多候选时均跳过 DSM-VO；
- 旧 JSON 没有 Stage12 `candidates` 时自动回退到原单 `camera_pose` 路径。

## 工程鲁棒性措施

| 风险 | 处理 |
|---|---|
| 候选时间戳不一致 | 直接抛错，避免错误融合 |
| 非有限位置/旋转/协方差 | 丢弃该候选 |
| 质量字典异常/非数值 | 捕获异常并丢弃该候选 |
| 旧 landmark `candidates` schema | 按字段过滤器忽略，不进入 multi-fix |
| 候选形状错误 | 校验 `(3,)` / `(3,3)`，跳过畸形候选 |
| 全部候选被门控拒绝 | 按单 fix 拒绝，不更新状态 |
| 权重退化 | 归一化并检查有限性 |
| 协方差非 PSD | 特征值 floor |
| 多峰歧义 | 超过 75 m 拒绝；15–75 m 计歧义但默认不膨胀；可选 inflation 旋钮保留 |
| 绕过速度重拟合 | 融合 fix 委托 `self.apply_delayed_fix`，由子类接管 |
| 强重捕获 | 回退单候选 inflation 路径并保留其 `r_pose` |
| 旧结果兼容 | 无 Stage12 `candidates` 时走原路径 |

## 测试

文件：`tests/test_stage12_multifix.py`，共 10 项：

1. 两个一致候选融合到加权均值附近；
2. 全部候选被速度/航向门控拒绝；
3. 配置 `multi_fix_mode_inflation=1.0` 时中等歧义被标记并膨胀，极端歧义被拒绝；
4. 次级模式不拖拽融合均值；
5. 非有限候选被丢弃；
6. 单候选经过 `apply_multi_fix` 与 `apply_delayed_fix` 结果一致；
7. 融合 fix 委托到 `self.apply_delayed_fix` 并传入 `R_mix`；
8. `VelocityRefitOnlineLocalizer` 经 multi-fix 路径正确触发速度重拟合；
9. 评估端过滤旧 landmark schema、非有限与畸形候选；
10. 时间戳不一致抛错。

全量测试：91 项全部通过。

## 真实数据消融与结果

### 关键修复：委托 refit 前后（forest02 多候选，基线 RMSE 6.56）

| 版本 | RMSE | 中位 | P95 | Max | refit_count |
|---|---:|---:|---:|---:|---:|
| Stage11 单 fix 基线 | 6.56 | 7.05 | 8.81 | 9.71 | 2 |
| 早期 multi-fix（绕过 refit） | 8.68 | 4.81 | 16.07 | 26.28 | 0 |
| 委托 refit 后（最终默认） | **3.44** | **3.63** | **4.76** | **5.03** | **2** |

### 协方差 / 核宽消融（委托 refit 后，forest02）

| scatter_scale | mode_inflation | kernel_m | RMSE | 中位 | P95 | Max |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | **3.44** | 3.63 | **4.76** | **5.03** |
| 0 | 0 | 8 | 3.89 | 4.00 | 5.57 | 5.85 |
| 1 | 0 | 8 | 3.79 | 3.77 | 5.52 | 5.83 |
| 1 | 1 | 8 | 4.29 | 3.95 | 6.15 | 6.45 |
| 1 | 0 | 0 | 3.65 | 3.48 | 5.17 | 5.21 |

结论：默认关闭 scatter/mode inflation 与核宽衰减在 RMSE/P95/Max 上均最好，同时保留配置项便于 Phase 2 标定。

### forest02_13s 最终结果（1 Hz，14 帧）

- baseline Stage11：RMSE 6.56、median 7.05、P95 8.81、max 9.71、≤5 m 5/14；
- Stage12 Phase1：RMSE **3.44**、median **3.63**、P95 **4.76**、max **5.03**、≤5 m **13/14**；
- `multi_fix_updates=13`，`multi_fix_ambiguous=6`，`multi_fix_rejected=0`，`multi_fix_candidates_used=46`，`refit_count=2`；
- 误差序列：`[4.15, 0.88, 4.26, 4.36, 5.03, 2.70, 2.07, 2.23, 3.60, 4.62, 3.70, 3.65, 2.32, 1.23]` m。

### forest01_13s

候选仅出现在初始化帧附近，`multi_fix_updates=0`：

- RMSE 8.92、median 6.85、P95 16.10、max 18.06，与 Stage11 基线逐项一致。

### forest_long_31s（1 Hz，32 帧）

使用当前 `ltc_forest_vision` 重新生成 `forest_long_31s_candidates_visual.json`（耗时约 47 min），再用 Stage12 多候选路径评估：

| 版本 | 输出 | RMSE | 中位 | P95 | Max | ≤5 / ≤10 / ≤25 m |
|---|---:|---:|---:|---:|---:|---|
| Stage11 单 fix 基线 | 31 | 21.59 | 12.83 | 34.20 | 80.90 | 1 / 12 / 29 |
| Stage12 Phase1 多候选 | 31 | 21.70 | **12.58** | 34.20 | 80.90 | 1 / 12 / 29 |

- 32 帧视觉状态：`visual_fix=11`、`no_match=21`、`ambiguous=0`；
- 仅 6 帧有多个候选，其中 row1 为初始化帧不融合，row16 因 `strong_reacq` 走单候选，实际 `multi_fix_updates=4`；
- `multi_fix_ambiguous=3`、`multi_fix_rejected=0`、`multi_fix_candidates_used=6`、`refit_count=1`；
- 多候选帧候选误差与融合效果：

| 帧 | 候选误差（m） | 候选间距（m） | 处理 | 该帧误差变化（m） |
|---|---|---:|---|---:|
| row16 | 15.1 / 7.3 | 9.2 | `strong_reacq` 单候选 c0 | 16.12 → 16.12 |
| row18 | 0.8 / 7.2 / 20.6 | 7.1（c0-c1） | 融合 c0+c1，c2 判为次级模式 | 2.24 → 3.96 |
| row22 | 10.4 / 10.3 | 9.3 | 同簇融合 | 7.01 → 8.26 |
| row23 | 21.0 / 11.6 | 24.8 | 不同模式，选 dominant c0 | 13.51 → 14.63 |
| row25 | 15.5 / 9.1 | 24.3 | 不同模式，选 dominant c0 | 12.83 → 12.58 |

结论：`forest_long_31s` 的主要瓶颈是**视觉召回**（21/32 帧 `no_match`，row2–3 连续失配造成 45–81 m 漂移），而不是候选融合；且少数多候选帧中，融合会将被次级候选污染的近真值 c0 拉偏，或在不同模式时仍选中质量较高但误差更大的 dominant 模式。多候选融合单独无法提升该长航迹，需要配合 Phase 2 质量权重、更强匹配器/自适应搜索或跨帧假设消歧。

### 基线回归

无 Stage12 `candidates` 的 6 个短用例与其余 31 s 长用例复跑结果与 Stage11 基线一致：

| 用例 | Stage11 / 当前 RMSE |
|---|---:|
| `forest01` | 8.92 |
| `suburb01` | 2.84 |
| `urban01` | 2.30 |
| `forest02` | 6.56 |
| `water_base` | 13.53 |
| `water_landmark` | 13.53 |
| `forest_long_31s` | 21.59 |
| `water_long_31s` | 23.61 |

## 当前限制与下一步

1. 目前具备多候选视觉重放的长用例只有 `forest_long_31s`（6 帧多候选、仅 4 次实际融合，未提升 RMSE）；`water_long_31s` 尚未重新生成候选；
2. 融合仍只用 `observation_cov` 质量协方差，未利用 `info_6x6`；
3. 歧义只做计数与阈值拒绝，未维护跨帧多假设或后续帧显式消歧；
4. 初始化帧使用第一候选，未融合该帧全部候选；refit 的 seed #0 使用 `BASE_R_POSE`；
5. 候选未记录来源窗口/旋转，无法做来源多样性加权；
6. 下一步按 `STAGE12-IMPROVEMENT-PLAN.md` 进入 Phase 2 质量权重标定。
