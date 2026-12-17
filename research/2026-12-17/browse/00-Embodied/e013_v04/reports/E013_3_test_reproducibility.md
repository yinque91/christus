# E013.3 测试与可复现性

日期：2026-11-01

## 测试：21/21 通过

- `tests/test_states.py`（10）：快/慢状态、C2/C3、能量、指标、特征；
- `tests/test_state_action_intervention.py`（7）：slow/fast 干预、FULL vs C3 构造对比；
- `tests/test_region.py`（4）：块区域累积/衰减/重置、仅区域风险翻转动作。

## 数据

- `results/raw/smoke_v04/{episodes.csv, steps.csv, config_snapshot.json, run_manifest.json}`；
- `results/processed/{metrics,summary}_smoke_v04.*`。

## 环境变更

- 危险区改为中央 3×3 块（(2..4)×(2..4)）；
- 四阶段：P1 高电击 0.8、P2 低电击 0.1、P3 高电击 0.8、P4 未见地图 0.7；
- 其余参数与 E013.2 一致（能量、食物、ε、α、慢状态更新）。

## 复现

```powershell
cd embodied-lab\e013_v04
python tests\run_all.py
python -m src.experiment --smoke --tag smoke_v04
python -m src.metrics --tag smoke_v04
```

## 限制

- 同 tag 覆盖；未做二次复跑确定性验证；
- 正式 20 seeds 未运行。
