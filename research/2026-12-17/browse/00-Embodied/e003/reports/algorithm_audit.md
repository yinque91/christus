# E003 算法与数据审计

日期：2026-10-31
范围：A0/A1/A2 实现、训练/评估流程、数据隔离、可复现性。

## 1. 逐项检查

| 检查项 | 方法 | 结果 |
|---|---|---|
| A0/A1/A2 合法动作规则一致 | `test_legal_sets_agree`、`test_linear_q_respects_mask` | 通过；A0 的 `RandomLegal` 与环境的 `legal_actions` 集合一致，A1/A2 的 `act` 在掩码下只返回合法动作 |
| TD 更新使用合法下一动作 | `test_td_target_uses_legal_next_actions` | **修复后通过**：原先 `LinearQ.update` 对全部 5 个动作取 max，包含了撞墙动作；现改为传入 `next_legal` |
| A1/A2 训练预算公平 | 同一 `episodes` 参数、同一任务池生成逻辑；`run_e003` 中两次 `train_model` 使用相同 seeds/episodes | 通过 |
| 训练/验证/测试地图严格隔离 | `test_map_splits_disjoint` + `manifests/maps.csv` | 通过（ID 无交集） |
| 测试任务不参与调参 | 评估只读 `heldout_by_map`，训练池只读 `train_tasks_by_map`；特征/α 由诊断决定，未看正式测试 | 通过（结构上隔离）；诊断阶段曾用测试图选择候选，已记录为设计修订 |
| 不同模型评估任务配对 | `test_eval_instances_paired` | 通过（A1/A0/A2 的 (map, task, seed) 集合完全相同） |
| 成功率分母计算正确 | `test_success_denominator` | 通过（行数 = 地图 × 种子 × 每图任务数） |
| 随机种子可复现 | `test_environment_seed_reproducible` | 通过（相同地图 + 相同动作序列，逐步结果一致） |
| 观测无泄漏 | `test_observation_has_no_leak`、`audit_observation.py` | 通过（观测仅 5 个整数；地图通道隔离） |
| 正式运行保护 | `test_formal_guard_refuses`、`test_formal_guard_refuses_overrides` | 通过（无 approval 或无 freeze 哈希时拒绝；任何 CLI 覆盖都拒绝） |

## 2. 发现的问题

1. **TD 目标包含非法动作**（已修复）：`update` 的 max 遍历全部动作，撞墙动作的 Q 值会进入 bootstrap 目标；
2. **动作约束曾不公平**（已修复，v0.3）：A1/A2 未加掩码；
3. **绝对位置 one-hot**（已修复，v0.4/F1）：导致共享权重无法迁移；
4. **统计口径不一致**（已修复，A1）：旧脚本仅地图聚类，低估种子方差；
5. **`POST_AUDIT_RECHECK.md` 不存在**（未解决）：任务书提到该文件，但仓库中从未生成；本报告与 `statistical_method.md` 取代其作用；
6. **A0 没有“训练种子”**（设计使然）：A0 与 A1/A2 按评估种子配对；A0 的随机流独立，但地图/任务/环境种子一致。

## 3. 修复后的验证

- 22 项测试全部通过（环境 7、统计 5、审计 10）；
- TD 修复后未重跑正式实验（未到正式阶段）；诊断数据是修复前生成的，因此**正式实验必须重新生成数据**，不能沿用诊断 CSV；
- 旧诊断结果仅用于候选选择，不作为正式证据。

## 4. 未解决

- 正式运行前需要研究负责人创建 `freeze_hashes.json` 与 `formal_approval.json`；
- 诊断用的 `stats_diagnostics.py` 保留作历史对照，正式统计以 `stats_formal.py` 为准；
- 未做代码风格/类型检查（环境无 mypy/ruff）。
