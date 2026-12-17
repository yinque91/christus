# E013.1 代码审计

日期：2026-11-01
对象：`e013/`（v0.1），未改动

## 逐项核查（带行号）

| 检查项 | 位置 | 结论 |
|---|---|---|
| slow 是逐格字典 | `src/states.py:10` `self.slow = {}` | 正确 |
| shock 更新哪个格子 | `src/loop.py:49` `st.update(prev_shock, prev_cell, ...)` | 正确：上一格 |
| 决策用最终目标格还是候选下一格 | `src/loop.py:16 cell_of()`；`:26 c = cell_of(env, a)` | 正确：每个候选动作的下一格 |
| 候选 Q 如何计算 | `src/agent.py` `q(phi,a)=w_a·φ` | 线性 Q，标准 |
| slow bias 是否加入每个候选 | `src/loop.py:30` `b -= slow_mu * st.slow_at(c)` | 正确 |
| ε-greedy 与 bias 顺序 | `src/agent.py:act()` 先判 ε，再算 Q+bias | 行为正确（ε 分支不用 bias） |
| slow 是否跨回合保留 | `src/loop.py:39` `reset_episode(reset_slow=mods["reset_slow"])`；FULL=False | 正确 |
| C3 是否重置全部 slow | `src/states.py:12-15` | 正确 |
| Q 差距是否让 bias 永远无效 | 诊断运行（见下） | **是** |

## 根因证据

诊断运行（25 eps，FULL，slow_mu=1.0）：

- Q 差距（前二动作）p50 = 0.23，p90 = 0.49，max = 1.10；
- slow bias 幅度 p50 = 0.0，p90 = 0.35，max = 1.83；
- **slow > 0.05 的步数只有 21 步**（25 回合全部步数中）；
- 慢状态在危险格上的均值：FULL 0.033–0.060；C3 0–0.017。

解释：危险格很少被进入（这本身是学习的结果），而 slow 只在“进入过的格子”上更新，因此慢状态几乎不增长；bias 量级 ≈ 0.03–0.06，远小于典型 Q 差距 0.2–1.1，argmax 从不改变。

## 结论

**连接代码是正确的**（候选下一格、逐格、跨回合保留、C3 重置都对）；FULL≡C3 不是“没接上”，而是“慢状态数据太稀疏、量级太小”。按任务书要求，不重复修改这一段，继续在干预测试中验证因果路径（见 `E013_1_state_intervention_report.md`）。

## 未验证

- 更长训练下 slow 是否累积到可影响 argmax 的量级（smoke 只有 30 eps/阶段）；
- 环境改变后 slow 的修正速度（需要更细的逐回合轨迹）。
