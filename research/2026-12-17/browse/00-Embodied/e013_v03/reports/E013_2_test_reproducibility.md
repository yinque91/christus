# E013.2 测试与可复现性

日期：2026-11-01

## 测试：21/21 通过

- `tests/test_states.py`（10）：快/慢状态、C2/C3 开关、能量、指标公式；
- `tests/test_state_action_intervention.py`（7）：slow/fast 干预、FULL vs C3 构造对比；
- `tests/test_region.py`（4）：区域累积、衰减、C3 重置、**仅区域风险翻转动作**。

## 数据

- `results/raw/smoke_v03/episodes.csv`、`steps.csv`（含 region_after）、`config_snapshot.json`、`run_manifest.json`；
- `results/processed/{metrics,summary}_smoke_v03.*`。

## 运行清单

`run_manifest.json` 含：experiment、run_tag、起止时间、python、platform、seeds、config_sha256、source_sha256、metrics_sha256、episodes/steps 行数。

## 复现

```powershell
cd embodied-lab\e013_v03
python tests\run_all.py
python -m src.experiment --smoke --tag smoke_v03
python -m src.metrics --tag smoke_v03
```

## 限制

- 同 tag 覆盖；换 tag 保留；
- 未做二次复跑确定性验证；
- 正式 20 seeds 未运行。
