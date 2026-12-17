# E012 v0.2 能量约束验证

日期：2026-11-01

## 1. 数学设计

- `energy0 = 1.0`
- `step_cost = 0.025`（每步固定消耗）
- `max_steps = 60`
- 无食物时耗尽步数：`1.0 / 0.025 = 40` 步 < 60 → **能量死亡一定发生在超时之前**
- 起点到目标曼哈顿距离 12 步，消耗 0.30；只要不绕路，1.0 能量足够到达
- `food_gain = 0.3`，吃一份食物可多走 12 步
- 食物 4 份随机放置（不与起点/目标重合）

## 2. 环境级测试（已通过）

| 测试 | 验证内容 | 结果 |
|---|---|---|
| `test_energy_can_deplete_without_food` | n_food=0 时等待 40 步能量归零，`result == "energy"` | PASS |
| `test_food_restores_energy` | 能量 0.5 时吃到食物 → 能量上升 | PASS |
| `test_energy_and_timeout_distinct` | 小 step_cost + 小 max_steps → `result == "timeout"` | PASS |
| `test_energy_in_features` | 能量 1.0 与 0.2 的特征不同 | PASS |

## 3. 实验级验证（smoke，2 seeds × 12 eps）

P1 阶段能量死亡比例：FULL 0.88、NO_FAST 0.29、NO_SLOW 0.92、NO_RECOVERY 0.50、NO_REL 0.58。

- 不再是“数学上不可能死亡”（v0.1 全 0）；
- 也没有“所有模型必死”（仍有 8%–71% 的成功）；
- 组间差异反映策略差异，而非参数必然性。

## 4. 仍未验证

- 食物可达性对生存时间的实际影响（未做食物放置的对照）；
- 能量约束对策略选择的因果影响（只验证了特征可区分，未做“无能量约束”对照）；
- 40 步耗尽与 60 步上限的比例是否合适（未扫参）。
