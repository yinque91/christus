# E013.1 可复现性

日期：2026-11-01

## 运行清单（`results/raw/smoke_v02/run_manifest.json`）

- experiment=E013、run_tag、started_utc/finished_utc、elapsed_s；
- python、platform；
- seeds=[0,1,2]；
- config_sha256 + `config_snapshot.json`；
- `source_sha256`（src/tests 全部 .py）；
- `metrics_sha256`；
- episodes/steps 行数。

## 数据

- `episodes.csv`：每回合成功、能量死亡、超时、步数、回报、受击数、慢状态均值；
- `steps.csv`：每步动作、奖励、受击、TD、fear/slow 前后、是否入危险、能量、q_gap、bias_span；
- 旧 `e013/` smoke 数据未改动。

## 复现

```powershell
cd embodied-lab\e013_v02
python tests\run_all.py
python -m src.experiment --smoke --tag smoke_v02
python -m src.metrics --tag smoke_v02
python -c "from src.diagnostics import slow_memory_trace; import json; json.dump(slow_memory_trace(), open('results/processed/slow_trace.json','w'))"
```

## 已知限制

- 同 tag 重跑会覆盖该 tag 产物；换 tag 保留；
- 随机性：环境 seed=seed*1000+ep，动作 rng=seed*7919+1；
- 未做二次复跑验证确定性；
- 正式 20 seeds 未运行。
