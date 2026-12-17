# E013 指标定义（正式运行前冻结）

日期：2026-11-01

设某阶段回合数为 N，成功序列 x_1..x_N。

1. **Adaptation Speed**：首个使最近 10 回合成功率 ≥0.6 的回合索引 i（i≥9），得分 `1 − i/N`；从未达到则 0。越高越快。
2. **Retention**：P3 最后 20% 回合的成功率。
3. **Recovery**：P3 前 20% 回合的成功率（二次变化后立即恢复的能力）。
4. **Over-stabilization**：P2 前 20% 平均步数 ÷ P2 最后 20% 平均步数；>1 表示突变后仍按旧习惯绕路、慢。
5. **State–Action Coupling**：`P(进入危险 | fear>0.5) − P(进入危险 | fear<0.1)`；负值表示恐惧降低危险进入（期望方向）。无高/低 fear 样本时记 0。
6. **State–Experience Coupling**：`E[Δslow | shock] − E[Δslow | 无 shock]`；正值表示经验确实更新慢状态。
7. **Generalization**：P4 最后 20% 回合成功率。

## 统计

- smoke：3 seeds，只做健全性检查；
- 正式：20 seeds，配对差（同 seed 同任务），报告均值、标准差、效应量、95% CI；多重比较用 Holm 校正；
- episode 不作为独立样本，种子为聚类单位。

## 当前状态

指标定义已写出，但 smoke 显示：
- FULL 与 C3 动作完全相同 → Over-stabilization / H4 的对照无效；
- State–Action 在 FULL 为 +0.157（方向与期望相反），在 C1 为 +0.524 —— 观测性相关被策略学习混杂，需要改成**干预式**度量（固定状态、比较动作分布）或在正式前重定义。

正式运行前必须解决上述两点，否则指标不成立。
