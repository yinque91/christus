# E013 可复现性

日期：2026-11-01

## 运行清单

`results/raw/smoke/run_manifest.json` 含：

- experiment（E013）、run_tag、started_utc / finished_utc、elapsed_s；
- python 版本、platform；
- seeds（0,1,2）；
- config_sha256 与 `config_snapshot.json`；
- `source_sha256`：src/tests 下全部 .py；
- `metrics_sha256`；
- episodes / steps 行数。

## 数据

- `episodes.csv`：每回合成功、能量死亡、超时、步数、回报、受击数；
- `steps.csv`：每步（组、种子、阶段、回合、步号、动作、奖励、受击、TD、fear_before/after、slow_before/after、entered_danger、energy）；
- 不覆盖：tag 冲突时请更换 tag；本轮仅 `smoke`。

## 复现命令

```powershell
cd embodied-lab\e013
python tests\run_all.py
python -m src.experiment --smoke --tag smoke
python -m src.metrics --tag smoke
```

## 已知不确定

- 随机性来自环境 seed（seed*1000+ep）与动作 rng（seed*7919+1）；相同 tag 重跑应得到相同结果（未做二次复跑验证）；
- Python 3.14 下测试；跨版本未验证；
- 正式 20 seeds 未运行。
