# E013 消融审计

日期：2026-11-01

## 定义与代码接线

| 组 | compute | use_state | update_fast | update_slow | reset_slow |
|---|---|---|---|---|---|
| FULL | ✓ | ✓ | ✓ | ✓ | ✗ |
| C0 | ✗ | ✗ | — | — | ✗ |
| C1 | ✓ | ✗ | ✓ | ✓ | ✗ |
| C2 | ✓ | ✓ | ✗ | ✗ | ✗ |
| C3 | ✓ | ✓ | ✓ | ✓ | ✓ |

## 自动测试证明（9/9 通过，相关项）

| 测试 | 证明 |
|---|---|
| `test_fast_state_decays` | 快状态受击=1、否则 ×0.85 |
| `test_slow_state_learns_and_decays` | 慢状态随电击上升、无电击下降 |
| `test_reset_slow_only_when_requested` | C3 的清空只在 reset_slow=True 时发生 |
| `test_c2_freezes_state_updates` | C2 的 update_fast/update_slow=False 确实不改状态 |
| `test_c0_ignores_state_in_bias` | C0/C1 的 use_state=False，决策不调用 bias |
| `test_full_reacts_to_fear` | FULL 的 bias 确实随 fear 变负 |

## 仍未验证（重要）

smoke 发现 **FULL 与 C3 的逐步动作 927/927 完全相同**，说明慢状态的偏置幅度从未改变 argmax。也就是说：

- 消融“开关”在代码层是接对的；
- 但慢状态对行动的**实际影响为零**；
- 因此 C3 与 FULL 的行为对照没有信息量，H4/H5 未被真正测试。

这是“内部状态没有有效改变行动”的具体实例，正式实验前必须先修（提高耦合或验证 argmax 改变），并重新跑 smoke。
