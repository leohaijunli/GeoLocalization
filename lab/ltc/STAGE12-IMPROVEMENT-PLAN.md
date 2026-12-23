# Stage11 后续提升实施方案

> 目标：在 `baseline-stage8.1` / Stage11 基础上，针对森林、水面、跨季节匹配和长航迹鲁棒性，
> 引入多候选融合、更强匹配器、更细质量权重和自适应搜索区域。
> 原则：分阶段、可评估、可回滚；每阶段都必须通过 6 个 13 s 场景 + 3 个 31 s 长场景验证。

## 0. 当前基线与瓶颈

Stage11 代表结果：

| 场景 | RMSE | 主要问题 |
|---|---:|---|
| `urban01_13s` | 2.30 m | 基本稳定 |
| `suburb01_13s` | 2.84 m | 基本稳定 |
| `forest02_13s` | 6.56 m | 视觉歧义/失配 |
| `forest01_13s` | 8.92 m | 前段 no_match 导致大误差 |
| `water_base_13s` | 13.53 m | 依赖 landmark，尾段仍漂移 |
| `forest_long_31s` | 21.59 m | 长段视觉缺失 |
| `water_long_31s` | 23.61 m | 普通视觉几乎不可用 |

核心瓶颈：

1. **单 fix 融合**：一次只采纳一个 PnP 结果，误匹配会直接污染状态；
2. **匹配器跨域能力有限**：森林/农业/水面召回低；
3. **质量权重粗糙**：主要靠 inliers/hull/median_px，无法反映空间分布和候选一致性；
4. **搜索区域静态**：`local_prior` / `global_full` 切换不够细，不能随不确定性缩放。

---

## 1. 改进点 A：多候选假设 + 加权融合

### 设计

当前视觉输出通常只给一个 `camera_pose`。改为保留 **Top-K 候选**：

- 每个候选包含：位置、姿态、内点数、hull、重投影残差、PnP 信息矩阵、来源窗口/旋转；
- 在线端不再“单选一个 fix”，而是：
  1. 对每个候选做独立门控；
  2. 检查候选间一致性（位置/姿态离散度）；
  3. 用**矩匹配融合**：加权均值作为测量，加权协方差 + 候选离散度作为测量不确定度；
  4. 若候选持续多峰且无法区分，保留小型假设库，用后续帧/VO 消歧。

### 代码改动

| 文件 | 改动 |
|---|---|
| `lab/ltc/ltc_forest_vision.py` | 输出 `candidates` 列表，而不只 `camera_pose` |
| `trailfix/core/online.py` | `apply_delayed_fix` 支持候选列表；新增候选一致性检查 |
| `trailfix/core/online_refit.py` | 重拟合与门控使用候选集合 |
| `trailfix/core/filter.py` | 可选：候选矩匹配工具 |

### 测试与评估

- 合成多候选测试：两个接近候选、两个远离候选、多峰歧义；
- 真实场景：`forest02`、`forest_long_31s`、`water_long_31s`；
- 回归：6 个 13 s 场景不能变差。

### 接受标准

- 森林/水面有效 fix 覆盖率提升；
- 尾部误差（P95/Max）不劣化；
- suburb/urban 保持 ≤5 m 或仅轻微变化。

---

## 2. 改进点 B：更强跨域匹配器

### 设计

引入可替换匹配后端：

1. **SE2-LoFTR**：优先尝试。LTC 论文显示其在森林召回显著高于 sparse 方法；
2. **GIM_DKM**：GPU 可选，作为 `no_match` / `ambiguous` 的二次精化，不默认全量使用；
3. **级联策略**：
   - 先跑当前 RaCo-ALIKED + LightGlue；
   - `no_match` / `ambiguous` 时再跑 dense matcher；
   - 控制总时间预算。

### 代码改动

| 文件 | 改动 |
|---|---|
| `trailfix/core/matcher.py` | 抽象 matcher backend；新增 SE2-LoFTR / GIM_DKM adapter |
| `lab/ltc/ltc_forest_vision.py` | 扩展 `--matcher`，加入模型 SHA256 校验 |
| `lab/ltc/ltc_bench_*.py` | 增加新 backend 的基准脚本 |

### 评估

- 模型可得性、许可证、ONNX/GPU 支持；
- 在 `forest01/forest02/water_long` 上比较召回与误差；
- 记录每帧耗时。

### 接受标准

- 森林召回或 RMSE 有明确改善；
- 若只有 CPU，SE2-LoFTR 必须可运行或暂缓；
- GIM_DKM 仅在 GPU 环境作为可选增强。

---

## 3. 改进点 C：更细的匹配质量权重

### 设计

扩展 `observation_cov(pose)` 的输入特征：

- 现有：`inliers`、`hull_fraction`、`median_px`；
- 新增：
  - 匹配对数量；
  - 内点空间分布：特征值比、象限覆盖、空间 spread；
  - PnP 几何一致性：条件数、残差分布、姿态协方差特征值；
  - 候选间一致性：Top-K 候选位置/姿态离散度；
  - 时序一致性：与上一帧 fix / VO 的运动一致性。

用 LTC 结果做**数据驱动校准**：将质量特征映射到实际误差，调整协方差缩放，使 NIS/NEES 更接近理论值。

### 代码改动

| 文件 | 改动 |
|---|---|
| `trailfix/core/filter.py` | `observation_cov` 支持扩展字段，保持向后兼容 |
| `trailfix/core/matcher.py` | 输出更多几何/分布量 |
| `lab/ltc/ltc_forest_vision.py` | 写入扩展 quality |
| `lab/ltc/ltc_quality_calibration.py` | 新增校准脚本 |

### 接受标准

- NIS/NEES 一致性改善；
- 误接受 fix 减少；
- 良好场景不回退。

---

## 4. 改进点 D：VO 先验自适应搜索区域

### 设计

当前 `choose_search_mode` 只按 `max_prior_age_s` / `max_prior_sigma_m` 切换。改为连续自适应：

- 搜索半径/窗口大小随 `sigma_xy_m`、VO 创新、coast 时长变化；
- 高置信且匹配稳定：缩小搜索，降低算力和误匹配；
- 低置信、长掉点或 VO 与 fix 不一致：扩大搜索或 `global_full`；
- 旋转候选也按需启用： confident 时减少旋转组合，失配时恢复四旋转。

### 代码改动

| 文件 | 改动 |
|---|---|
| `trailfix/core/online.py` | `OnlinePrior` / `choose_search_mode` 输出自适应参数 |
| `trailfix/core/matcher.py` | `prior_search_plan` / `select_prior_tiles` 接受动态窗口 |
| `trailfix/core/online_refit.py` | 传入状态不确定性 |

### 接受标准

- 森林歧义误匹配下降；
- confident 段计算量下降；
- 召回率不降低。

---

## 5. 阶段路线图

| 阶段 | 内容 | 依赖 | 工作量 | 风险 |
|---|---|---|---|---|
| Phase 1 | 多候选输出 + 矩匹配融合 | 无新模型 | M | 中 |
| Phase 2 | 质量特征扩展 + 校准 | Phase 1 候选 | M | 中 |
| Phase 3 | SE2-LoFTR 级联 | 模型/GPU | M–L | 高 |
| Phase 4 | 自适应搜索区域 | Phase 1/2 | M | 中 |
| Phase 5 | 假设库 / GIM_DKM 二次精化 / 完整航迹分块评估 | GPU/大磁盘 | L | 高 |

建议优先顺序：

1. **Phase 1 + Phase 2**：不需要新模型，直接针对森林/水面误匹配；
2. **Phase 4**：降低算力并减少歧义；
3. **Phase 3**：如果有模型/GPU，作为增益放大；
4. **Phase 5**：作为长期研究或完整航迹验证。

---

## 6. 评估协议

每阶段固定运行：

- 6 个 13 s 场景：`forest01`, `forest02`, `suburb01`, `urban01`, `water_base`, `water_landmark`；
- 3 个 31 s 长场景：`suburb_long_31s`, `forest_long_31s`, `water_long_31s`；
- 指标：
  - Median / RMSE / P95 / Max；
  - ≤5 / ≤10 / ≤25 m；
  - 视觉 fix 覆盖率；
  - DSM-VO 有效率；
  - 门控拒绝数；
  - 候选一致性；
  - NEES/NIS。

对比基线：

- `baseline-stage8.1`；
- 当前 Stage11 结果。

长航迹完整评估参考：`LTC-FULL-TRAJECTORY-EVAL.md`。

---

## 7. 风险与回滚

| 风险 | 缓解 |
|---|---|
| 多候选增加状态复杂度 | 先做矩匹配融合，不直接上完整多滤波器 |
| 新匹配器模型不可得/许可受限 | SE2-LoFTR 优先，GIM_DKM 仅作可选 |
| 质量校准过拟合 LTC | 用跨场景交叉验证，保守缩放 |
| 自适应搜索导致漏检 | 保留 global_full 回退和最大搜索上限 |
| 计算超时 | 级联匹配设置时间预算；GPU 不可用时降级 |

每阶段独立提交并打标签，可单独回滚。

---

## 8. 结论

短期最值得做的是：

1. **多候选 + 加权融合**；
2. **更细质量权重 + 校准**；
3. **自适应搜索区域**。

这三项不需要新 GPU 模型，直接改善森林/水面误匹配和长航迹稳定性。
更强匹配器（SE2-LoFTR / GIM_DKM）作为后续放大手段，在模型和算力可用时引入。
