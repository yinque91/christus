# E015 架构与测试

日期：2026-11-01

## 数据流（每步严格顺序）

```
环境 obs
  → 选择动作 a（Q 表 + ε）
  → env.step(a) 得到 r、d、done、下一格
  → 风险塑形 r_shaped = r − θ·H(下一格)
  → Q 更新（TD）
  → e 更新（快变量）
  → θ 更新（慢变量，仅 C 组）
  → 记录
```

状态更新只使用当前步反馈，不使用未来信息。

## 文件

| 文件 | 职责 |
|---|---|
| `src/environment.py` | 7×7 网格、危险格 H、BFS 距离、电击 |
| `src/agent.py` | FSD-1：e/θ 公式、Q 表、风险塑形奖励 |
| `src/loop.py` | 单回合顺序与记录 |
| `src/experiment.py` | A/B/C × seeds × 四阶段、manifest |
| `src/metrics.py` | 危险进入、成功、θ 峰值/半程 |
| `tests/test_fsd.py` | 公式、重置、组开关、风险塑形 |

## 测试：6/6 通过

- `test_fast_update_formula`：e 的 α/β 公式逐位符合；
- `test_theta_rises_with_events_decays_without`：θ 随事件上升、无事件回落；
- `test_A_has_no_slow_parameter`：A 组 e=θ=0；
- `test_B_theta_is_fixed`：B 组 θ 不随事件变；
- `test_reset_episode_keeps_theta_reset_agent_clears`：两种重置分离（总纲 8.5 要求）；
- `test_risk_shaped_reward`：θ=1 时进入危险格的奖励恰好低 1.0。

## 复现

```powershell
cd embodied-lab\e015
python tests\run_all.py
python -m src.experiment --seeds 3 --tag smoke_e015h
python -m src.metrics --tag smoke_e015h
```

## 数据

- `results/raw/smoke_e015h/{episodes.csv, run_manifest.json}`（1,440 回合）；
- `results/processed/{metrics,summary}_smoke_e015h.*`；
- manifest 含 config/source 哈希、种子、Python 版本、起止时间。

## 限制

- 3 seeds；未做 20 seeds；
- 规则策略版本被 Q-learning 替换（总纲允许，但需在论文中说明）；
- θ 参数未做敏感性扫描。
