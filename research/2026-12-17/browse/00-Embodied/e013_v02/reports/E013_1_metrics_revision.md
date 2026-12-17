# E013.1 指标修订

日期：2026-11-01

## 1. 旧指标（保留但降级）

`State–Action Coupling = P(进入危险 | fear 高) − P(进入危险 | fear 低)`

- 保留为**描述性统计**；
- 不再称为因果证据；
- 旧 smoke 中 FULL +0.157、C1 +0.524，方向与期望相反，说明它被策略学习混杂。

## 2. 新增干预式指标

在固定环境、固定 Q、固定能量、固定随机数（确定性贪心）下，只干预状态：

1. **Slow Intervention Score**：干预 slow（候选下一格 0↔1）前后的动作分布差异；确定性策略记“动作是否改变”。
2. **Fast Intervention Score**：干预 fear（0↔1）前后的动作分布差异。
3. **Risk Preference Shift**：干预前后选择“高风险下一格”的概率变化。
4. **Argmax Switch Rate**：干预前后贪心动作改变的比例。

## 3. 本次测量（构造场景，16 项测试内）

| 指标 | 结果 |
|---|---|
| Slow intervention（高风险 vs 无风险） | 动作切换（down ↔ right） |
| Slow intervention（等值） | 不切换（恢复 Q 序） |
| Fast intervention | fear 1.0 使危险格评分 −1.5，动作切换 |
| Argmax Switch Rate（4 个构造情形） | 0.25（含两例平局） |
| Risk Preference Shift | slow=1.0 时高风险动作评分 −1.0 > Q 差 0.5 |

## 4. 使用规则

- 正式实验报告中，因果主张只引用干预式指标；
- 描述性 coupling 只作附录；
- 干预场景必须预先构造（本文件的 4 个场景在测试中固定）。

## 5. 未验证

- 随机策略下的完整动作分布；
- 自然训练分布下的干预（本轮自然 slow 量级不足）。
