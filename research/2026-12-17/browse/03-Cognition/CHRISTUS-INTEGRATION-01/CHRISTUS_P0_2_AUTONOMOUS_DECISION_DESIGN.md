# CHRISTUS_P0_2_AUTONOMOUS_DECISION_DESIGN

设计阶段：P0.2 自主决策与内部状态演化
设计时间：2026-11-30（Asia/Shanghai）
模式：只读分析 + 理论设计 + 可证伪实验设计
未修改源代码、配置、数据或模型

前置：
- `CHRISTUS_ROOT_ARCHITECTURE_AUDIT_REPORT.md`
- `CHRISTUS_P0_UNIFIED_SUBJECT_DESIGN.md`

---

## 0. 当前事实基线

- Git HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
- 工作区：脏（未提交修改、删除文件、未跟踪目录）
- 生产 PID：12252
- 模型：Qwen3.5-9B-Q4_K_M
- 当前传感器：mic=false, camera=false

已确认的架构事实：

1. `PlatformRuntime.chat()` 在同一轮中调用 `DataAdapter.step_turn()`（DataSubject/SM-CTRN），随后 `Session` 又使用自己的 `UnifiedSubjectState`。
2. `DataSubject.current_action` 由 `INTENT_TO_ACTION` 固定决定（`CHRISTUS-DATA-01/cognition_adapter/adapter.py:31,188`）。
3. `CoreActionReadout` 只对球气味左右偏移做线性读出，输出 `move_east/move_west` 偏置，不是通用行动系统（`christus/core_readout.py`）。
4. `AffectState` 有连续动态，但上游 `emotion_from_text` 与 `VALENCE` 使用预设标签/数值（`appraisal.py:97`、`autonomous.py:68`）。
5. 科研证据门控仍会把主体暂定观点降为 `theory_only`（`memory.py:2103,2179`）。

---

## 1. 推荐决策机制：C 的受约束版本

### 1.1 三个候选

| 方案 | 理论基础 | 优点 | 局限 |
|---|---|---|---|
| A. 内部动态状态直接决策 | 具身/动力系统 | 快、内生、可连续 | 当前 SM-CTRN 无对话/认知动作语义；易退化为规则 |
| B. 预测/代价/预期结果 | 模型基规划 | 可解释、可算 | 依赖世界模型准确性；冷启动差 |
| C. 核心 + LLM + 历史经验混合 | 双过程/工具认知 | 兼顾内生状态与语言推理 | 需防止 LLM 支配；需要学习权重 |

### 1.2 最终推荐

**C，但不是“LLM 提议、主体照做”的 C。**

推荐统一动作评分：

```
score(a | s) =
    w_θ · φ(s, a)                 # 主体状态/历史/结果学习
  + λ · LLM(a | s)                # 语言模型候选与解释
  + β · uncertainty(a)            # 认知价值
  - γ · cost(a)                   # 资源/风险/疲劳
  + ε                            # 探索噪声
```

- `φ(s,a)`：核心 `h/c` 特征、需求、内部状态、记忆检索、世界模型、行动历史；
- `w_θ`：**可学习权重**，不是固定 if/else；
- `LLM(a|s)`：只提供候选、解释、语义可行性，不拥有最终价值；
- `uncertainty`：信息增益/预测误差；
- `cost`：时间、能耗、风险、社会代价；
- `ε`：softmax 探索；
- 最终由 `ActionSelector` 在对话/认知/外部三类动作中选一个。

冷启动没有 `w_θ` 时，用 B 的模型基评分和 LLM 候选，**不把规则写成永久主体**。

### 1.3 为什么不是 A

当前 SM-CTRN：

- 是连续动力系统；
- 但 `CoreActionReadout` 只在球任务训练；
- 无法输出对话/认知动作；
- 直接接 `h/c → action` 会把整个主体压缩成左右移动实验。

因此 SM-CTRN 只能作为 `φ` 的一部分，不能单独拥有行动权。

### 1.4 为什么不是纯 B

纯模型基需要可靠的世界模型；当前世界模型仍有：

- 身份未确认；
- 空间关系不完整；
- 事件因果未建立；
- 记忆检索不稳定。

纯 B 会退化为“用不完整模型规划”。

### 1.5 可证伪条件

如果 E02/E06 显示：

- 改变 `h/c` 不影响动作候选；
- 或加入 SM-CTRN 特征后动作预测不比 LLM-only 好；
- 或学习权重长期不收敛；

则 C 中的核心项应降级为辅助特征，而不是保留装饰性 SM-CTRN。

---

## 2. 情绪生成机制

### 2.1 不应做的事

不能：

```
emotion_from_text -> sad -> AffectState.sad = 0.8
```

然后把 `sad` 当作主体情绪。

现有代码仍有：

- `emotion_from_text` 预设标签；
- `VALENCE` 固定映射；
- `AFFECT_GAIN` 固定“目标类型 → 情绪权重”。

这些只能作为**实验对照**，不能作为情绪生成模型。

### 2.2 推荐模型：低层调节变量 + 学习到的情绪概念

#### 第一层：调节变量 `z_t`

`z_t ∈ R^d`（建议 d=6，不是情绪标签）：

```
energy            资源/疲劳
integrity         身体/任务完整性
prediction_error  预测误差
competence        可控性/能力感
social_safety     社会安全/接纳
novelty           新异性/探索驱动
```

这些是**调节变量**，不是“快乐/悲伤/愤怒”。

#### 第二层：快速内部状态 `a_t`

```
a_t = tanh(W_a z_t + b_a + η_t)
```

`a_t` 是连续向量，没有固定语义标签。

#### 第三层：慢速评价参数 `θ_t`

```
θ_{t+1} = θ_t - η ∇_θ L(outcome_t, prediction_t)
```

`θ` 决定哪些事件会改变 `z`/`a`，并因个体经历不同而不同。

#### 第四层：情绪概念

初始时**没有**“快乐/悲伤/恐惧”概念。

主体在多次经历后，对 `(z_t, a_t, context)` 轨迹做在线聚类：

```
C_k = prototype_k, member_count_k, context_distribution_k
```

只有当主体在语言互动中把某个聚类与词联系起来，才形成情绪概念：

```
concept_k.name = 主体学到的词，不是预置标签
```

这样：

- 同一事件因不同历史 `θ` 产生不同 `a_t`；
- 不同主体可形成不同情绪结构；
- 情绪概念可以后来修正；
- 不需要固定七维分类。

### 2.3 需求与内部状态

`NeedState` 应是**homeostatic setpoint + deficit**，不是情绪：

```
n_i,t+1 = n_i,t + α (setpoint_i - satisfaction_i,t) - decay_i
```

`a_t` 由 `n_t` 的一阶变化和预测误差共同决定，而不是 `n_i` 直接映射为情绪标签。

### 2.4 情绪影响行为

`a_t` 不直接触发 `if frustration > threshold: change_goal()`。  
它进入动作评分的 `φ`：

```
φ = [z_t, a_t, Δn_t, h_t, c_t, memory_features, ...]
```

由学习到的 `w_θ` 决定它如何影响选择。  
固定阈值规则只作为 A/B 对照，不作为主机制。

### 2.5 可证伪条件

- E01：不同历史是否产生不同 `a` 轨迹；
- E03：改变 `a` 是否改变目标排序；
- E04：改变 `a` 是否改变记忆检索/后续判断。

如果 `a` 对行为没有可测影响，则情绪层只是记录器。

---

## 3. 经历如何改变主体

一次经历 `e_t` 后，区分五种变化：

| 变化 | 机制 | 时间尺度 |
|---|---|---|
| A 记忆文本 | `Memory.add` | 立即 |
| B 世界模型 | `WorldModel` 实体/事件/关系 | 立即 |
| C 内部状态 | `z,a` 更新 | 秒–分钟 |
| D 价值/行为倾向 | `w_θ` 更新 | 小时–天 |
| E 自我认识 | `SelfModel` 修订 | 小时–天 |

### 3.1 因果链

```
event
→ prediction error
→ z/a update
→ memory/world update
→ action outcome
→ θ update
→ future score
```

### 3.2 防止错误自我强化

- 预测误差驱动，不用“重复次数”当正确性；
- `w_θ` 更新有信任域/学习率衰减；
- 反例记忆保留；
- 不确定时保持多假设；
- 旧结论可被 `revision` 降级，不删除。

### 3.3 验证

E04/E05/E08/E09 必须显示：

```
相同输入 + 不同历史 → 不同判断/行动
```

而不是只显示记忆条数增加。

---

## 4. SM-CTRN 的定位

### 4.1 当前能力

SM-CTRN 提供：

- 连续 `h/c`；
- 预测误差；
- 状态动力学；
- 可用于 `φ` 的特征。

但当前：

- `CoreActionReadout` 只对球左右偏移有效；
- 没有对话/认知动作训练；
- DataSubject 的行动由 intent 固定。

### 4.2 推荐定位

```
SM-CTRN = CoreDynamics（核心动力学子模块）
```

不是第二个 Subject，不是最终行动策略。

### 4.3 必要性验证 E06

对照：

```
A. full SM-CTRN + hybrid
B. no SM-CTRN (LLM + needs + memory)
C. fixed state vector
D. shuffled/replaced h/c
E. LLM only
F. hybrid
```

指标：

- 动作选择是否不同；
- 结果预测误差；
- 样本效率；
- 状态稳定性；
- 历史依赖性。

如果 A 不优于 B/C/D，SM-CTRN 降级为辅助特征；不因投入成本保留。

---

## 5. LLM 与主体

```
主体发现问题
→ 判断是否需要 LLM
→ 构造上下文（当前状态 + 记忆 + 问题）
→ LLM 返回候选解释/候选行动
→ 主体评估：一致性、不确定性、与旧观点关系
→ 吸收 / 质疑 / 搁置
→ 更新记忆/状态
```

规则：

- LLM 输出标记 `model_inferred`；
- 不直接把 LLM 回答当经历；
- 主体可在没有独立证据时保存暂定信念；
- 科研证据审查在 `ResearchObserver`，不在主体信念写入路径；
- LLM 不直接执行外部动作。

现有 `_open_reasoning()` 已证明可以产生实质回答；下一步是让其输出进入 `BeliefEvaluator`，而不是只写一条 memory。

---

## 6. 统一状态与持久化

沿用 P0.1：

```
SubjectRuntime
  └── SubjectState（唯一权威）
```

每轮：

```
revision += 1
event_log.append(event)
state_snapshot = ...
```

规则：

- 只有 `SubjectRuntime` 写权威状态；
- `platform.db` 只做对话日志；
- `unified_memory.db` 做经历/概念/世界；
- `core.ckpt` 做 SM-CTRN 参数；
- 所有写入带 `subject_id + revision + provenance`；
- 重启先加载 `SubjectState`，再挂载 core checkpoint。

---

## 7. 自主问题与目标

问题来源：

```
预测误差
身份冲突
未满足需求
记忆矛盾
LLM 回答中的新未知
社会互动中的不理解
```

问题结构：

```
question_id
origin_event
current_belief
competing_hypotheses
evidence_needed
priority (learned)
status
followups
```

优先级不写死：

```
priority = w_q · [uncertainty, expected_info_gain, need_relevance, cost]
```

`w_q` 由结果学习；允许放弃、合并、重开。

目标不是固定问题队列；`ActionSelector` 可从问题/需求/预测误差生成“思考/观察/询问/等待”。

---

## 8. E01–E09

| 编号 | 假设 | 实验组 | 对照组 | 指标 | 失败条件 |
|---|---|---|---|---|---|
| E01 | 不同历史产生不同内部状态 | 经历序列 A | 序列 B | `z/a` 距离、选择 | A/B 无差异 |
| E02 | 内部状态改变行动 | 状态干预 | 固定状态 | 动作分布 | 动作只由输入固定 |
| E03 | 情绪改变目标优先级 | 高/低 `a` | 同一输入 | 目标排序 | 排序不变 |
| E04 | 情绪改变记忆/认识 | 状态干预 | 中性 | 检索/判断 | 无差异 |
| E05 | 同初始结构可分叉 | 不同经历 | 同经历 | 轨迹聚类 | 完全同轨 |
| E06 | SM-CTRN 有增量 | full | no-core/fixed/shuffled/LLM | 预测/选择 | 无增量 |
| E07 | 无指令产生问题 | idle loop | no loop | 新问题/行动 | 只重复固定问题 |
| E08 | 无新证据可暂定认识 | 证据不足 | 强制等待 | 信念/后续修正 | 永远 blocked |
| E09 | LLM 改变主体状态 | 允许 LLM | 禁止 | 记忆/概念/下一动作 | 只改一次回答 |

每个实验必须有：

- 预注册指标；
- 控制变量；
- 随机种子；
- 失败标准；
- 可复现日志。

---

## 9. 与原始总纲对应

| 总纲 | 本设计 |
|---|---|
| 世界先于抽象 | 视觉/经历进入 `z`、world、memory；LLM 不是世界 |
| 情绪由机制产生 | 低层 `z` + 学习 `θ` + 聚类概念，不预设标签 |
| 自主认识 | 主体信念与 ResearchObserver 分离 |
| 经历改变主体 | 快 `z/a`，慢 `θ`，self/world revision |
| 语言共同演化 | LLM 是工具；概念由经历与语言共同标注 |
| 社会化 | 未来独立阶段，不伪造 |
| LLM 定位 | 候选/解释，不拥有价值与行动权 |

---

## 10. 保留 / 重写 / 废弃

### 保留

- `UnifiedSubjectState`、`Memory`、`WorldModel`
- `CameraStream`、`VisionSensor`、Qwen3-VL
- 开放推理 `_open_reasoning`
- 问题队列、实体状态历史

### 重写

- `DataSubject` → `CoreAdapter`（不再拥有行动）
- `PlatformRuntime.chat` → `SubjectRuntime`
- `AffectState` → 低层 `z` + 学习 `a` + 概念聚类
- `AFFECT_GAIN` → 学习权重，不是固定表
- `evaluate_inference` → ResearchObserver，不阻断主体信念
- `INTENT_TO_ACTION` → 对话先验，不是最终行动

### 废弃/不进入生产

- 固定 `INTENT_TO_ACTION` 作为最终行动
- `CoreActionReadout` 作为对话/认知行动策略
- 三套并列权威持久化

### 待验证

- 社会化
- 持续视觉闭环
- 跨天身份

---

## 11. 未来代码级实施计划

1. `subject_runtime.py`：`SubjectState`、`SubjectRuntime`、`Event`、`revision`。
2. `core_adapter.py`：包装 `wphr.Subject`，只输出 `h/c`、prediction、features。
3. `action_selector.py`：三类动作候选；`score = w·φ + λ·LLM + β·uncertainty - cost`。
4. `affect_model.py`：`z` 调节变量、`a` 快速状态、`θ` 慢学习；不预设标签。
5. `belief.py`：主体暂定信念与 ResearchObserver 分离。
6. `memory_writer.py`：唯一写入 API，revision/provenance。
7. `runtime.py`：只调用 SubjectRuntime；PlatformStore 变日志。
8. `server.py`：`/api/chat` 单入口。
9. 测试 E01–E09。

---

## 12. 三个最重要的理论风险

1. **SM-CTRN 无语义增量**  
   如果 h/c 对对话/认知动作没有可学习信号，保留它只是装饰。E06 必须能证伪。

2. **情绪模型重新变成固定维度**  
   如果 `z` 被直接命名为情绪，或 `AFFECT_GAIN` 继续固定映射，就违背总纲。必须用学习 `θ` 和概念聚类。

3. **LLM 支配与自我确认**  
   如果 LLM 输出直接变成主体信念，主体只是语言模型外壳；如果只用 LLM 评估 LLM，会自我确认。需要主体状态/结果学习与外部 ResearchObserver 分离。

---

## 13. 下一阶段唯一优先任务

**先完成 `SubjectRuntime` 的唯一状态与统一 ActionSelector，再做情绪模型。**

具体：

```
一次输入
→ 一个 SubjectState
→ 一个 ActionSelector
→ 一个动作
→ 结果回写同一 SubjectState
```

以 E01–E03 为闸门：

- E01 通过：无第二主体；
- E02 通过：行动不再由 intent 固定；
- E03 通过：内部状态能改变选择。

在这三项通过前，不实现情绪聚类、社会化或新能力。

---

## 14. 最终回答

要从“被编程的系统”走向“通过经历形成认识、情绪、目标和行为倾向的主体”，需要：

1. **一个权威状态所有者**，不是多个 Subject；
2. **一个学习到的行动评分器**，不是固定 if/else；
3. **快状态 + 慢可塑性**，让经历改变未来；
4. **低层调节变量 + 学习到的情绪概念**，不预设标签；
5. **LLM 作为工具**，不是主体；
6. **主体信念与科研审查分离**；
7. **可证伪的对照实验**，而不是报告和单次成功。

本设计等待审阅；未修改生产代码，不自动实施迁移。
