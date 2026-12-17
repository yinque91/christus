# E012 v0.2 可复现性记录

日期：2026-11-01

## 1. 每次运行自动保存（`src/versioning.py`）

写入 `results/raw/<tag>/run_manifest.json`：

| 字段 | 内容 |
|---|---|
| `experiment` | `E012_v02` |
| `run_tag` | 运行标签（本轮 `smoke_v02b`） |
| `started_utc` / `finished_utc` | UTC 起止时间 |
| `elapsed_s` | 总耗时 |
| `python` | 解释器版本（本机 32 位 3.14.6） |
| `platform` | 平台信息 |
| `seeds` | 实际使用的种子 |
| `config_sha256` | 配置哈希 |
| `config_snapshot` | 配置完整快照路径（`config_snapshot.json`） |
| `source_sha256` | `src/`、`tests/` 下每个 .py 的 SHA-256 |
| `metrics_sha256` | 指标脚本哈希 |
| `alpha_scale` | 每个 (组, seed) 的校准尺度 |
| `rows` | 数据行数 |

## 2. 数据隔离

- v0.1：`embodied-lab/e012/results/`（只读，未改动）；
- v0.2：`embodied-lab/e012_v02/results/raw/smoke_v02b/`；
- 两套结果不共用汇总报告，各自带 manifest。

## 3. 复现命令

```powershell
cd embodied-lab\e012_v02
python tests\run_all.py
python -m src.experiment --smoke --tag smoke_v02b
python -m src.metrics --tag smoke_v02b
```

- 同一 tag 重跑会覆盖该 tag 下的产物；如需保留，换 tag；
- 种子由 `configs/e012_v02.json` 的 `seeds` 字段控制，smoke 取前 2 个。

## 4. 本轮实际产物

- `results/raw/smoke_v02b/{episodes.csv, config_snapshot.json, run_manifest.json}`
- `results/processed/{metrics_smoke_v02b.csv, summary_smoke_v02b.json}`
- 测试输出：11/11 通过（见 `reports/E012_v02_repair_report.md`）

## 5. 未验证

- 跨机器复现（未在第二台机器重跑）；
- 数值确定性（随机种子控制环境与动作采样，但 JSON 浮点格式可能随版本变化）；
- 旧版 Python（3.12/64 位）下的复现（本包只用标准库，预期可跑但未实测）。
