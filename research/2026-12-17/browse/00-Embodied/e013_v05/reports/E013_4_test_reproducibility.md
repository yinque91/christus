# E013.4 测试与可复现性

日期：2026-11-01

## 测试：22/22 通过

在 E013.3 的 21 项基础上新增一条关键测试：

- `test_region_generalizes_to_unvisited_cell`：电击 (2,2) 后，`slow_at((3,3)) == 0` 但 `risk_at((3,3)) > 0`——区域风险覆盖未访问格，这是“状态提供 Q 之外泛化”的最小证据。

## 数据

- `results/raw/smoke_v05/{episodes.csv, steps.csv, config_snapshot.json, run_manifest.json}`；
- `results/processed/{metrics,summary}_smoke_v05.*`；
- 预注册：`reports/E013_4_pre_registration.md`（跑前写死）。

## 复现

```powershell
cd embodied-lab\e013_v05
python tests\run_all.py
python -m src.experiment --smoke --tag smoke_v05
python -m src.metrics --tag smoke_v05
```

## 限制

- smoke 仅 3 seeds × 40 eps/阶段；
- 同 tag 覆盖；未做二次复跑；
- 正式 20 seeds 未运行。
