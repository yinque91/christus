# E013 测试报告

日期：2026-11-01
命令：`python tests\run_all.py`

## 结果：9/9 通过

| 测试 | 内容 | 结果 |
|---|---|---|
| test_fast_state_decays | 受击=1，否则 ×0.85 | PASS |
| test_slow_state_learns_and_decays | 慢状态随电击上升、无电击下降 | PASS |
| test_reset_slow_only_when_requested | C3 重置语义 | PASS |
| test_c2_freezes_state_updates | C2 冻结状态更新 | PASS |
| test_c0_ignores_state_in_bias | C0/C1 不读状态 | PASS |
| test_full_reacts_to_fear | FULL bias 随 fear 变负 | PASS |
| test_energy_depletes_without_food | 能量可耗尽 | PASS |
| test_adaptation_metric | 指标公式（全 0 / 全 1） | PASS |
| test_features_dim_and_manifest | 特征维度 11/17 | PASS |

## 未覆盖

- FULL 与 C3 的行为等价性（smoke 发现，非测试覆盖）；
- State–Action 的因果度量（当前为观测相关）；
- 正式预算下的确定性复现。
