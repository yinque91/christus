# E013 架构

日期：2026-11-01

## 数据流（每步严格顺序）

```
环境 obs
  → [若 compute] 用上一步结果更新 fast/slow（shock, prev_cell）
  → 构造 φ（含状态，若 use_state）
  → 计算偏置 bias(a)（fear/slow/energy，若 use_state）
  → ε-greedy 选动作（Q + bias）
  → env.step 得到 reward/shock
  → Q 更新（TD）
  → 记录：obs、fear_before/after、slow_before/after、action、reward、shock、TD、entered_danger、energy
  → 下一步
```

状态更新只使用**上一步**反馈，不使用未来信息。

## 模块

| 文件 | 职责 |
|---|---|
| `src/environment.py` | 网格、能量、食物、危险侧、电击 |
| `src/states.py` | Fast/Slow 状态与更新 |
| `src/agent.py` | 线性 Q、特征、动作选择（bias 由 loop 传入） |
| `src/loop.py` | 闭环顺序、五组开关、逐状态记录 |
| `src/experiment.py` | 组 × seeds × 阶段、episodes/steps CSV、manifest |
| `src/metrics.py` | 7 项指标 |
| `src/versioning.py` | 配置快照、源码/指标哈希 |

## 消融开关（代码层）

- C0：`compute=False, use_state=False`（不更新、不读入）；
- C1：`compute=True, use_state=False`（更新与记录，但决策不读）；
- C2：`compute=True, use_state=True, update_fast=False, update_slow=False`（读入但经验不更新状态）；
- C3：`reset_slow=True`（每回合清空慢状态）。

## 时间尺度

- 快状态：单回合内衰减，每回合开始归零；
- 慢状态：跨回合累积（C3 例外），每回合开始不清空；
- 能量：单回合内，回合开始重置。

## 日志

`steps.csv` 每步一行（含状态前后值、动作、奖励、TD、是否入危险），`episodes.csv` 每回合汇总；`run_manifest.json` 记录配置/源码/指标哈希与起止时间。
