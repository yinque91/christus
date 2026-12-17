# E014 测试与可复现性

日期：2026-11-01

## 测试：25/25 通过

- 状态/消融/能量/特征（10）；
- slow/fast 干预与 FULL vs C3 构造对比（7）；
- 块区域累积、衰减、重置、未访问格泛化（4）；
- 消退/复现指标计算（3）：`recovery_episode` 的立即、中途、永不三种情形；
- 新增 FAST_ONLY 组的开关断言在 `test_region` / `test_states` 中覆盖。

## 数据

- `results/raw/smoke_v06/{episodes.csv, steps.csv, config_snapshot.json, run_manifest.json}`；
- `results/processed/{metrics,summary}_smoke_v06.*`；
- 2,520 回合。

## 复现

```powershell
cd embodied-lab\e014
python tests\run_all.py
python -m src.experiment --seeds 3 --tag smoke_v06
python -m src.metrics --tag smoke_v06
```

## 限制

- 3 seeds smoke；
- 无独立预注册文件（指标在代码中先定）；
- 复现指标天花板；
- 正式 20 seeds 未运行。
