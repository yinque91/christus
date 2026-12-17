# CHRISTUS_P0_2_2_INDEPENDENT_AUDIT

独立审计：P0.2.1 的内部动力学与学习机制
审计时间：2026-11-30（Asia/Shanghai）
模式：只读审计 + 独立实验；未修改生产代码、配置、数据或模型

原始材料：
- `experiments/p0_2_1_internal_dynamics/prototype.py`
- `experiments/p0_2_1_internal_dynamics/run_experiments.py`
- `experiments/p0_2_1_internal_dynamics/results.json`
- `CHRISTUS_P0_2_1_MECHANISM_VALIDATION.md`

新实验：
- `experiments/p0_2_2_gradient_correction/run_audit.py`
- `experiments/p0_2_2_gradient_correction/results.json`

---

## 1. Policy Gradient 数学审计

P0.2.1 的更新：

```python
# prototype.py:149-159
adv = outcome.reward - baseline
baseline = 0.95 * baseline + 0.05 * outcome.reward
if self.learn:
    for i in range(len(self.w)):
        self.w[i] = clip(self.w[i] + lr * adv * feats[i], -2.0, 2.0)
```

即：

```
w ← w + lr * adv * φ(s,a)
```

策略：

```
π(a|s) = softmax(w·φ(s,a) / τ)
```

正确的对数策略梯度是：

```
∇w log π(a|s)
= (φ(s,a) - Σ_b π(b|s) φ(s,b)) / τ
```

P0.2.1 的更新**遗漏了**：

```
Σ_b π(b|s) φ(s,b)
```

因此它不是标准 REINFORCE，而是：

```
w ← w + lr * adv * φ(s,a)
```

这个方向的期望包含一个与 advantage 无关的偏置项，不能保证是策略梯度的上升方向。

结论：

```
P0.2.1 的更新 = 被截断/偏置的策略梯度
数学上不精确
```

---

## 2. 梯度数值验证

新实验对 `log π(a=0)` 做有限差分：

```
max |analytic - numeric| = 5.85e-10
```

说明修正后的解析梯度实现正确。

原始更新方向与正确梯度的余弦：

```
cosine(original, correct) = 0.726
norm(original) = 2.207
norm(correct)  = 2.939
```

结论：

- 原始更新方向并非完全错误；
- 但方向偏差明显，不是精确策略梯度；
- 不能把 P0.2.1 的结果解释为“标准策略梯度学习”。

---

## 3. results.json 独立复算

从原始 `results.json` 重新配对计算：

| 比较 | 均值差 | 95% CI | 胜场 | Cohen dz |
|---|---:|---:|---:|---:|
| A3 vs A0 | +0.2319 | [0.165, 0.299] | 20/20 | 1.52 |
| A3 vs A2 | +0.2728 | [0.194, 0.352] | 20/20 | 1.52 |
| A3 vs A4 | +0.0567 | [0.0245, 0.0889] | 13/20 | 0.77 |
| A3 vs A5 | +0.3445 | [0.292, 0.397] | 20/20 | 2.87 |
| A4 vs A0 | +0.1753 | [0.103, 0.248] | 17/20 | 1.06 |

关键判断：

- A3 相对 A0/A2/A5 的增量较大且方向一致；
- **A3 相对 A4 只有 +0.057，13/20 胜，dz≈0.77**；
- 不能因为 A3 20/20 胜过 A0，就声称它优于所有机制；
- A4 是强负向对照，不是弱基线。

多重比较：未对 4 个比较做 Holm/Bonferroni 校正；A3 vs A4 是预先重点比较，但仍应视为探索性。

---

## 4. 修正后的独立实验

新实现：

```python
class CorrectedAgent(Dynamics):
    def observe_outcome(...):
        probs = self.last_prob
        feats = [self.features(event, a) for a in range(3)]
        expected = sum_b probs[b] * feats[b]
        grad = (feats[action] - expected) / temperature
        w += lr * adv * grad
```

### 4.1 E02 状态因果性

```
mean action L1 = 0.432
min = 0.101
max = 0.890
```

结论：**已证实**（在 action-specific φ 下）。

### 4.2 E03/E07 长期学习与决策增量

原始 A0–A5 与修正 A3：

| 组 | 均值 | sd |
|---|---:|---:|
| A0 | 0.466 | 0.141 |
| A1 | 0.466 | 0.139 |
| A2 | 0.425 | 0.173 |
| A3 original | 0.6977 | 0.0710 |
| **A3 corrected** | **0.6981** | **0.0715** |
| A4 | 0.6410 | 0.0518 |
| A5 | 0.3532 | 0.0494 |

修正 vs 原始：

```
mean diff = +0.00043
95% CI = [-0.00167, +0.00252]
wins = 10/20
```

结论：

- 修正梯度与原始偏置更新在这套合成环境、这套特征下几乎同样好；
- 这**不能**证明原始更新数学正确；
- 只能说明该任务上偏差没有造成明显性能损失。

修正 A3 vs A4：

```
mean diff = +0.0571
95% CI = [0.0241, 0.0901]
wins = 13/20
dz = 0.759
```

结论：**有增量，但不大**。

### 4.3 E04 反向修正

修正 A3：先 regime 0，再 regime 1：

```
mean before = 0.4983
mean after  = 0.4996
mean delta  = +0.0013
positive     = 8/20
```

结论：**被反证**。  
当前学习机制不能稳定地反向修正既有行为倾向；多数种子没有改善。

### 4.4 E05 状态缓解

```
|a| before = 0.6744
|a| after  = 0.2493
w change during rest = 0.0000
```

结论：**已证实**。  
快速状态自然回落，慢权重在休息期不变。

### 4.5 E09 长期稳定性

5000 步，8 seeds，修正 A3：

```
max unclipped |w| = 1.903
mean entropy = 0.279
final entropy = 0.280 (mean)
mean test reward = 0.613
```

但单个 seed 的 final entropy 可低至 0.036，说明存在**策略塌缩**。  
最大权重未触及 5.0 裁剪界，但这不等于学习稳定。

结论：

```
数值稳定 = 部分证实
学习稳定/探索保持 = 未证实
```

---

## 5. E01 / E06 / E08 的复核状态

### E01 历史依赖

P0.2.1 原始：

```
state distance = 0.491
action L1 = 0.127
```

修正算法未重新跑完整 E01；由于动作分布只在训练后改变，E01 的结论应标记为：

```
部分证实（原始实现）
待修正版复核
```

### E06 潜在簇

原始：

```
held-out cluster accuracy = 1.000
```

但：

- k-means 中心只用训练点；
- 隐藏 regime 只用于评价；
- 两个 regime 的 state 分布本来就分离；
- 没有跨情境/语言标签验证。

结论：

```
可聚类 = 已证实
情绪概念形成 = 未证实
```

### E08 主体分化

原始：

```
weight distance = 1.572
action L1 = 1.722
```

只证明两个训练过程产生不同参数/动作；  
没有在未见情境中验证持续差异。

结论：**部分证实**。

---

## 6. 算法比较

| 方案 | 数学正确性 | 稳定性 | 反向修正 | 结论 |
|---|---|---|---|---|
| 原始更新 `adv*φ` | **不正确** | 依赖 clip | 失败 | 不可作为理论依据 |
| REINFORCE（正确） | 正确 | 高方差 | 仍失败 | 需 baseline/trust region |
| 带 baseline 正确 PG | 正确 | 中 | 8/20 | 仍不稳定 |
| 带熵/信任域 PG | 正确 | 较高 | 待测 | 推荐下一版 |
| 非 PG（如交叉熵/行为克隆） | 不适用 | 稳定 | 无探索 | 不能替代 |

推荐下一版：

```
correct PG
+ baseline
+ entropy bonus
+ gradient/weight trust region
+ learning-rate decay
```

但本阶段没有实现推荐版；不能声称已解决。

---

## 7. 对照 A3 vs A4 公平性

同一事件序列、同一 seeds、同一训练预算、同一测试集：

```
A3 corrected = 0.6981
A4 fixed mapping = 0.6410
diff = +0.0571
13/20 wins
```

A4 的固定映射是强基线。  
A3 的增量真实存在，但**不是压倒性**；  
不能把 A3 的 0.698 当作“学习机制已经稳定优于预设机制”。

---

## 8. 对原始总纲的符合程度

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 合成事件，非真实世界；**未证实** |
| 情绪由机制产生 | 使用未命名 a，但未验证情绪概念；**部分** |
| 自主认识 | 未涉及；**未证实** |
| 经历改变主体 | 快状态/慢策略有变化；**部分** |
| 语言共同演化 | 未涉及；**未证实** |
| 社会化 | 未涉及；**未证实** |
| LLM 定位 | 本实验不用 LLM；**未涉及** |

---

## 9. 是否值得进入真实主体架构

**不建议直接进入。**

理由：

1. 原始 PG 数学错误；
2. 修正 PG 在合成任务上只比 A4 高 0.057；
3. E04 反向修正失败（8/20 positive）；
4. E09 出现策略熵塌缩；
5. 没有真实感知、语言、社会闭环；
6. A2 递归无学习仍低于 A0，说明状态本身不自动有价值。

可以进入的是：

```
独立修正版 + 信任域 + 真实经历小规模验证
```

不是生产 SubjectRuntime。

---

## 10. 下一阶段唯一优先任务

**修正学习算法并重做反向修正与长期稳定性实验，不接生产。**

具体：

1. 正确 PG（已实现）；
2. 加 entropy bonus（防止塌缩）；
3. 加 trust region / 权重衰减（避免饱和）；
4. E04 要求 20 seeds 中至少 16 个方向一致且均值 CI 排除 0；
5. E09 5000 步要求 entropy 不低于 0.15、无持续饱和；
6. 通过后再做真实经历小规模验证。

在这之前，不进入 SubjectRuntime，不做情绪概念，不做社会化。

---

## 11. 最终回答

1. **P0.2.1 学习机制数学上正确吗？**  
   **不正确**。遗漏 `Σπφ`，是被偏置的更新。

2. **之前的学习增量可靠吗？**  
   **部分可靠**：A3 > A0/A2/A5 稳健；A3 > A4 仅 +0.057，13/20，效应中等。

3. **主体能否根据经历改变未来决策？**  
   合成原型中**部分可以**；真实主体**未验证**。

4. **反向经历能否修正行为倾向？**  
   **未证实/被反证**：8/20 positive，均值不变。

5. **是否有稳定长期学习机制？**  
   **未证实**：E09 有熵塌缩风险。

6. **是否值得进入真实主体架构？**  
   **暂不**。先修正算法并重做稳定性/反向实验。

---

## 12. 产物

- `experiments/p0_2_2_gradient_correction/run_audit.py`
- `experiments/p0_2_2_gradient_correction/results.json`
- `CHRISTUS_P0_2_2_INDEPENDENT_AUDIT.md`

生产代码、配置、数据、模型均未修改。
