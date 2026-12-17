# E013.1 测试报告

日期：2026-11-01
命令：`python tests\run_all.py`
结果：**16/16 通过**

## 状态测试（10）

| 测试 | 内容 |
|---|---|
| test_fast_state_decays | 快状态受击=1、否则 ×0.85 |
| test_slow_state_learns_and_decays | 慢状态随电击上升、无电击下降 |
| test_reset_slow_only_when_requested | reset_slow 语义 |
| test_c2_freezes_state_updates | C2 不更新状态 |
| test_c0_ignores_state_in_bias | C0/C1 决策不读状态 |
| test_full_reacts_to_fear | FULL 对 fear 产生负偏置 |
| test_energy_depletes_without_food | 能量可耗尽 |
| test_adaptation_metric | 指标公式 |
| test_features_dim_and_manifest | 特征维度 |
| （含）C2/C3 开关断言 | 见文件 |

## 干预测试（6）

| 测试 | 内容 | 结果 |
|---|---|---|
| test_slow_intervention_A | 高风险 → 避让 | PASS |
| test_slow_intervention_B_swap | 交换 slow → 偏好交换 | PASS |
| test_slow_intervention_C_equal | 等值 → 恢复 Q 序 | PASS |
| test_slow_intervention_D_continuous | 中间值单调 | PASS |
| test_fast_intervention | fast 独立于 slow | PASS |
| test_slow_persists_full_but_resets_c3 | FULL 保留 / C3 重置 | PASS |
| test_full_vs_c3_on_constructed_state | 构造场景下 FULL≠C3 | PASS |

## 未覆盖

- 自然运行中 slow 量级不足（FULL 与 C3 自然行为仍相同，见 smoke 报告）；
- 随机策略干预；
- 正式 20 seeds。
