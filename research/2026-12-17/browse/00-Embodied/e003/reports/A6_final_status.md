# A6 最终状态

日期：2026-10-31
状态：**A6 完成；未冻结、未创建批准文件、未运行正式实验。**

## 1. 修改了什么？

| 文件 | 改动 |
|---|---|
| `reports/stats_formal.py` | 重写：观测均值直接计算、明确分位数、严格 `(map,seed)` 配对（不一致抛错）、删除确认性 p 值、增加模型实例对齐校验 |
| `tests/test_statistics.py` | 重写：10 项模拟测试（覆盖率、功效、地图/种子/交叉随机效应、不平衡、缺失键、任务数不等、分位数、嵌套均值） |
| `src/experiments/run_e003.py` | v0.6：批准文件内容校验（批准人/时间/配置/预注册/统计脚本/环境/源码哈希）、环境清单哈希、运行记录 started/completed/failed、训练预算计数（episodes/env steps/TD updates/tasks/maps/ε） |
| `tests/test_audit.py` | 改用修复后的 `smoke_postfix` 数据；去除对旧诊断成功率 0.614 的依赖 |
| `preregistration.md` | 候选 v1.2：只用双重 bootstrap CI 判定，删除确认性 p 值 |
| `reports/A6_*.md` | 新增四份报告 |
| `manifests/source_manifest.json`、`environment_manifest.json` | 重新生成 |

## 2. 统计方法是否通过模拟校验？

通过：10/10 模拟测试。零效应下 CI 覆盖率在 0.80–1.0（名义 0.95，模拟次数有限）；明确效应下 CI 排除 0；随机效应下不虚高；缺失键报错。

## 3. 缺失数据是否会被拒绝？

会。`paired_cells()` 比较键集合，不一致抛 `RuntimeError`；`check_models_aligned()` 另外校验 `(map, seed, task)` 实例一致。

## 4. 正式批准文件是否校验内容？

是。校验批准人、批准时间、配置/预注册/统计脚本/环境/源码哈希；缺字段或不一致均拒绝。

## 5. 环境变化是否会阻止正式运行？

会。`environment_manifest.json` 的 SHA-256 纳入批准文件比对；Python 版本或依赖可用性变化会导致哈希不匹配。

## 6. 运行中断是否能被记录？

能。运行记录初始 `status=started`；正常结束写 `completed`；异常写 `failed` 与错误信息。被强杀时停留在 `started`，可据此识别中断。

## 7. A1/A2 训练预算是否被完整审计？

是，`summary.json` 的 `train_budget` 记录每个模型的 episodes、env_steps、td_updates、unique_tasks、maps_touched、ε 起止。实测（修复后 smoke）：A1 200 eps / 11,407 步 / 12 任务 / 4 图；A2 200 eps / 9,498 步 / 3 任务 / 1 图。报告明确：这是训练方案的整体差异，不是地图数量的因果效应。

## 8. 测试是否仍依赖旧诊断成功率？

否。审计测试改用 `results/raw/smoke_postfix/`（TD 修复后生成）；旧诊断 CSV 只用于历史审计与统计重算，且不参与“修复后算法”的测试断言。

## 9. 是否创建正式批准文件？

**否。** `manifests/formal_approval.json` 不存在。

## 10. 是否运行正式实验？

**否。** 正式入口被拒绝；只运行了诊断、smoke 与测试。

## 附：测试汇总

- 环境与冻结机制：7/7
- 统计模拟：10/10
- 算法与数据审计：10/10
- **合计 27/27**

## 等待

研究负责人审阅四份报告并决定是否批准；批准后需用当前 `source_manifest.json` 的哈希生成批准文件。
