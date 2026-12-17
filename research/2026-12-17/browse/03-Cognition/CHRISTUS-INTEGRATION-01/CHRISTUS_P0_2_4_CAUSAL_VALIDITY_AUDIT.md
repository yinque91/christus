# CHRISTUS_P0_2_4_CAUSAL_VALIDITY_AUDIT

阶段：P0.2.4 历史因果性与真实学习验证
时间：2026-11-30（Asia/Shanghai）
模式：独立审计与实验；未修改生产代码、配置、数据或模型

原始材料：
- `experiments/p0_2_3_long_term_plasticity/agents.py`
- `experiments/p0_2_3_long_term_plasticity/run_long.py`
- `experiments/p0_2_3_long_term_plasticity/results.json`

新实验：
- `experiments/p0_2_4_history_causality/run_causality.py`
- `experiments/p0_2_4_history_causality/results.json`

---

## 1. P0.2.3 源代码审计

### 1.1 时间顺序

`run_long.py:52-64`：

```python
ev = make_gradual_event(...) if gradual else make_event(rng, regime)
act, probs = agent.act(ev)
rew = reward_for(act, ev, regime)
agent.observe(rew)
agent.update_state(ev, rew, act)
```

顺序正确：

```
观察事件 → 选择行动 → 计算奖励 → 更新策略 → 更新状态
```

奖励在行动之后产生，没有把结果提前给决策函数。

### 1.2 Agent 能看到什么

`agents.py:66-74` 的 `features`：

```
[1]
+ state[0..3] * onehot(action)
+ event[reward,harm,novelty,control] * onehot(action)
+ onehot(action)
```

Agent 看到：

- 当前事件 `reward/harm/novelty/control`；
- 自己的快速状态 `a`；
- 自己的长期权重 `w`。

Agent 看不到：

- `regime` 标签；
- 未来奖励；
- 行动之后的 outcome。

### 1.3 间接泄漏

`make_event(rng, regime)`（`agents.py:155`）根据 regime 生成事件分布。  
Agent 虽然看不到 `regime`，但事件特征与 regime 相关。

因此：

```
没有直接标签泄漏
存在经事件分布的间接线索
```

不能把“没有 regime 字段”等同于“regime 完全不可推断”。

### 1.4 随机数

`run_episode` 使用独立：

```
agent.rng  = Random(seed)
env rng    = Random(seed+12345)
```

事件在行动前生成，各算法共享同一事件序列。  
没有发现 RNG 相互干扰。

### 1.5 当前输入中的 reward

`event.reward` 是行动前的环境线索，不是行动后的实际奖励。  
`reward_for` 才产生 outcome。  
所以不是“未来奖励泄漏”，但它是 regime 相关线索。

### 1.6 行动是否使用历史

使用：

```
π(a|s) = softmax(w·φ(a,event,state))
```

`w` 是长期参数，`state` 是快速状态。  
不是只看当前输入。

### 1.7 结论

| 检查 | 结论 |
|---|---|
| 时间顺序 | 正确 |
| 奖励泄漏 | 未发现 |
| regime 直接标签 | 未发现 |
| regime 间接线索 | 存在 |
| RNG 干扰 | 未发现 |
| 历史使用 | 是（w 与 a） |

---

## 2. E01 相同输入、不同历史

训练：

- History A：regime 0，900 步；
- History B：regime 1，900 步；
- 相同初始权重、相同 seed；
- probe：`Event(0.5,0.5,0.5,0.5)`，逐位相同。

30 seeds 结果：

```
state distance    = 0.5015
weight distance   = 3.3088
action L1         = 1.9648
action L1 > 0.05  = 30/30
```

结论：

**已证实**：不同历史在完全相同的当前输入下产生显著不同的行动分布。

但必须限定：

```
这证明长期策略参数被历史改变，
不等于证明情节记忆被回忆。
```

---

## 3. E02 即时反应 vs 历史学习

同一历史训练后比较：

| 条件 | 与 normal 的 action L1 |
|---|---:|
| 冻结长期参数（B） | 1.3010 |
| 重置快速状态（C） | 0.0240 |
| 完全重置（D） | 1.3093 |

解释：

- 冻结长期参数：行动大变 → 长期参数是主因；
- 只重置快速状态：几乎不变 → 快速状态贡献很小；
- 完全重置：大变 → 历史影响主要保存在 `w`。

结论：

```
历史依赖 = 已证实
主要载体 = 长期策略权重
快速状态 = 贡献很小（本实验）
```

这是对 P0.2.3 的重要修正：  
之前把 `a` 当作主要内部状态，但本实验中它几乎不影响行动。

---

## 4. E03 A → B → A

30 seeds：

```
initial A reward = 0.6376
B reward         = 0.7053
final A reward   = 0.6314
retention        = 0.9902
positive (>.9)   = 30/30
```

结论：

**部分证实**：返回 A 后保留了约 99% 的初始表现。

但：

- 没有测量“恢复到 A 需要多少步”；
- 500 步的重新训练可能掩盖了保留程度；
- 不能仅凭最终奖励断言“旧经验完整保留”。

---

## 5. E04 A → B → C → A

30 seeds：

```
initial A = 0.6376
B         = 0.7053
final A   = 0.6315
retention = 0.9905
positive  = 30/30
```

多阶段干扰下仍保持约 99%。

结论：**部分证实**。  
但不能区分：

```
真正的旧策略保留
vs
快速重新学习
```

---

## 6. E05 跨情境泛化

用 8 个未参与训练的 probe 事件，比较 History A/B：

```
mean action L1 = 1.9625
max action L1  = 1.9874
```

结论：

**部分证实**：两种历史在未见事件组合上仍产生不同行动分布。

但这只证明参数差异泛化到 probe，不证明真实世界迁移。

---

## 7. 学习算法数学审计

### 7.1 Policy Gradient

`agents.py:101-127`：

```
grad = (φ_a - Σπφ)/τ
w += lr * adv * grad
```

这是正确的 softmax 策略梯度形式。

有限差分：

```
max_abs_error = 4.665e-10
```

结论：**已证实**。

### 7.2 Entropy

`agents.py:113-119`：

```
eg = -Σ_b π_b(log π_b + H) φ_b
grad += α * eg
```

符号正确：最大化熵时向均匀策略方向更新。

但 P0.2.3 结果：

```
A2 final entropy ≈ 0.010
A1 final entropy ≈ 0.010
```

结论：

```
梯度实现正确
实际无效（α 太小）
```

### 7.3 KL trust region

`agents.py:129-145`：

```
D_KL(old||new) <= 0.02
```

P0.2.3 中 A3 与 A1 数值完全相同，A4 与 A2 完全相同：

```
A3_vs_A1 = 0.0000
```

结论：

```
KL 约束从未触发
代码存在，机制未生效
```

### 7.4 权重裁剪

`clip(...,-5,5)`。P0.2.3 10000 步 `max|w|≈1.9`，没有触及 5。  
但早期 P0.2.1 使用 ±2 时曾触及边界。  
裁剪可能掩盖异常，必须同时记录未裁剪范数。

---

## 8. 最关键的因果结论

```
相同当前输入
+ 不同长期权重
→ 不同行动
```

E02：

```
normal vs reset_all = 1.309
normal vs reset_short = 0.024
```

说明：

```
历史影响主要在长期参数，
不是快速状态。
```

这比 P0.2.3 的结论更精确，也更有限：

- 它证明“策略被经历改变”；
- 没有证明“主体记得具体经历”；
- 没有证明“延迟奖励/序列决策”；
- 没有证明“跨真实环境迁移”。

---

## 9. 当前环境是 contextual bandit，不是完整序列决策

P0.2.3 中：

- 奖励即时；
- 行动不改变下一事件分布；
- 没有延迟奖励；
- 没有跨时间信用分配。

因此当前算法最多是：

```
contextual bandit with changing context
```

不是完整长期策略学习。

这是对 P0.2.3 结论的根本限制。

---

## 10. 失败与限制

1. **快速状态贡献很小**  
   E02 `normal vs reset_short = 0.024`，几乎无差异。

2. **KL 约束未触发**  
   A3=A1，A4=A2。

3. **熵正则无效**  
   A2=A1，final entropy 0.010。

4. **A-B-A 不能区分保留与重学**  
   500 步再训练可能已足够恢复。

5. **没有延迟奖励**  
   不能声称解决长期策略学习。

6. **事件分布间接泄漏 regime**  
   当前输入本身含 regime 相关线索。

---

## 11. 对原始总纲的符合程度

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 合成环境，非真实 |
| 情绪由机制产生 | 未涉及 |
| 自主认识 | 未涉及 |
| 经历改变主体 | 长期策略参数改变，部分证实 |
| 语言共同演化 | 未涉及 |
| 社会化 | 未涉及 |
| LLM 定位 | 未使用 |

---

## 12. 是否值得保留当前机制

**保留，但降级。**

保留：

- 正确 PG + baseline；
- 长期权重；
- 事件驱动策略适应。

降级/移除：

- 当前熵系数（无效）；
- 当前 KL δ（未触发）；
- A5 启发式自适应（更差）；
- “快速状态是主要历史载体”的说法（被本实验反驳）。

---

## 13. 最终回答

1. 不同历史是否真正改变主体？  
   **已证实**：action L1 1.96，30/30。

2. 是否超越当前输入直接影响？  
   **已证实（在合成环境内）**：相同 probe，长期权重不同。

3. 长期参数是否保存过去经历？  
   **部分证实**：w 改变，但可能只是当前事件分布的映射。

4. 能否修正已形成的行为倾向？  
   **部分证实**：A→B 后 B 表现 0.705；但恢复机制不明确。

5. 返回旧环境能否利用旧经验？  
   **部分证实**：retention 0.990；无法区分保留与重学。

6. 能否迁移到未见情境？  
   **部分证实**：probe action L1 1.96；仍是合成 probe。

7. 当前机制是否有长期学习价值？  
   **有基础价值，但不足以进入主体**。

---

## 14. 下一阶段唯一优先任务

**把“即时奖励 contextual bandit”升级为真正的延迟奖励/序列决策测试，并分离保留与重学。**

具体：

1. 引入行动影响下一事件/延迟奖励；
2. 用 A→B→A 测量恢复曲线，而不是只测最终值；
3. 冻结长期参数 / 重置状态做 2×2 因果；
4. 先校准熵与 KL，使它们实际触发；
5. 30 seeds，预先规定成功标准；
6. 通过后才考虑 SubjectRuntime。

---

## 15. 产物

- `experiments/p0_2_4_history_causality/run_causality.py`
- `experiments/p0_2_4_history_causality/results.json`
- 本报告

生产代码、配置、数据、模型均未修改。
