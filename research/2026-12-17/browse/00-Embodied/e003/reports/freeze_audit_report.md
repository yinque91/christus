# E003 冻结前审计报告

日期：2026-10-31
状态：**审计完成，未冻结、未运行正式实验、未创建批准文件。**

## 1. 修改了哪些文件？

| 文件 | 改动 |
|---|---|
| `src/agents/linear_q.py` | `update` 增加 `next_legal`，TD 目标只在合法动作中取 max |
| `src/experiments/run_e003.py` | v0.5：正式模式禁止 CLI 覆盖；校验 `formal_approval.json` 与 `freeze_hashes.json`；校验配置/预注册/源码 SHA-256；写 `run_records/<run_id>.json`；训练更新传入合法下一动作 |
| `reports/stats_formal.py` | 新增：地图×种子双重 bootstrap（10000）+ 符号翻转置换（10000） |
| `tests/test_statistics.py` | 新增：5 项统计测试（模拟数据） |
| `tests/test_audit.py` | 新增：10 项算法/数据审计测试 |
| `reports/build_manifest.py` | 新增：生成 `source_manifest.json` 与 `environment_manifest.json` |
| `preregistration.md` | 升级为候选 v1.1（统计方法、冻结机制、TD 修复） |
| `reports/statistical_method.md` | 新增：口径说明与新旧对比 |
| `reports/algorithm_audit.md` | 新增：逐项审计结果 |
| `manifests/source_manifest.json`、`environment_manifest.json` | 新增 |

旧数据、旧配置（`configs/e003_draft_v04.json`）、旧诊断 CSV 均未删除或覆盖。

## 2. 发现了哪些问题？

1. **TD 目标包含非法动作**（算法 bug，已修）；
2. 正式运行没有哈希校验与 CLI 覆盖保护（已补）；
3. 统计口径不一致：旧脚本只按地图聚类，低估种子方差（已用双重 bootstrap 替代）；
4. `POST_AUDIT_RECHECK.md` 不存在（任务书提到的文件从未生成）；
5. A0 没有训练种子，只能按评估种子与 A1/A2 配对（设计使然，已在统计方法中写明）。

## 3. 哪些已修复？

- TD 合法下一动作：已修并有测试 `test_td_target_uses_legal_next_actions`；
- 哈希冻结 + 禁止 CLI 覆盖 + run_id：已实现，两项保护测试通过；
- 统计口径：`stats_formal.py` 双重重采样，5 项模拟测试通过；
- 源码/环境清单：已生成（22 个 Python 文件）。

## 4. 哪些仍未解决？

- `POST_AUDIT_RECHECK.md` 缺失：以 `statistical_method.md` 与 `algorithm_audit.md` 代替；
- 诊断 CSV 是在 TD 修复**之前**生成的；正式实验必须重新生成数据，不能沿用；
- 正式运行仍缺 `freeze_hashes.json` 与 `formal_approval.json`（应由研究负责人创建）；
- 未做类型检查/静态分析（无 mypy/ruff）；
- 样本量与效应量在正式预算下可能变化，诊断结论只作候选依据。

## 5. 单元测试通过多少项？

- 环境与冻结机制：7/7；
- 统计：5/5；
- 审计：10/10；
- **合计 22/22 通过**。

## 6. 原始数据能否独立复算？

能。`reports/stats_formal.py` 只读取 `results/raw/.../a*_test.csv`、`a*_heldout.csv`，从逐回合行重新聚合到 `(map, seed)` 单元格并重算；`results/processed/diagnostic_recomputed.json` 即本次从原始 CSV 重算的结果，未读取旧报告数字。

## 7. 统计结果是否与报告一致？

不一致——**新口径的 CI 更宽**（这是预期的修正）：

| 对比 | 旧（仅地图聚类） | 新（地图×种子） |
|---|---|---|
| 测试 A1−A0 | 0.185 [0.122, 0.247] | 0.186 [0.095, 0.277] |
| 测试 A1−A2 | 0.216 [0.154, 0.281] | 0.215 [0.099, 0.327] |
| 留出 A1−A0 | 0.091 [0.053, 0.129] | 0.091 [0.011, 0.173] |
| 留出 A1−A2 | 0.052 [−0.004, 0.110] | 0.053 [−0.046, 0.154] |

方向与旧结果一致；H2 在训练留出上仍跨 0，不能声称成立。

## 8. 正式运行保护是否有效？

有效，且已实测：
- 无 approval 文件 → 拒绝（`REFUSED: formal mode is blocked ...`）；
- 带 `--seeds 1` 覆盖 → 拒绝（`forbids CLI overrides`）；
- 缺 `freeze_hashes.json` → 拒绝；
- 哈希不匹配 → 拒绝（代码路径存在，测试覆盖了前两项）。

## 9. 是否创建了正式批准文件？

**否。** `manifests/formal_approval.json` 与 `manifests/freeze_hashes.json` 均未创建。

## 10. 是否运行了正式实验？

**否。** 只运行了诊断与测试；正式入口被拒绝。

## 附：当前哈希

- 配置 `configs/e003.json`：`a20cddcda9f21a83…`（见 `source_manifest.json` 完整值）
- 预注册 `preregistration.md`：`45ae57d5b2eadbab…`
- 源码清单：22 个文件，逐文件 SHA-256 见 `manifests/source_manifest.json`
- 环境：Python 3.14.6 32-bit；numpy 2.5.4 当前可导入（策略拦截已解除），但项目仍只用标准库
