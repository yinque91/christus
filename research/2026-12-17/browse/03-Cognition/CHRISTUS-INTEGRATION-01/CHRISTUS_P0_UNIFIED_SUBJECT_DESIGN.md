# CHRISTUS_P0_UNIFIED_SUBJECT_DESIGN

设计阶段：P0.1 统一主体架构
设计时间：2026-11-30（Asia/Shanghai）
约束：只读分析与设计；未修改源代码、配置、数据或模型
前置审计：`CHRISTUS_ROOT_ARCHITECTURE_AUDIT_REPORT.md`

---

## 1. 当前架构问题

### 1.1 一次 `/api/chat` 内存在两个主体

```text
/api/chat
→ Session.turn()                         christus_hybrid_local/session.py:6619
→ PlatformRuntime.chat()                 christus_platform/runtime.py:144
   → DataAdapter.step_turn()             runtime.py:171
      → DataSubject / SM-CTRN            CHRISTUS-DATA-01/cognition_adapter/adapter.py
   → decision_hook → 混合语言层
→ Session 的 UnifiedSubject              session.py:6637
```

`DataSubject` 有：

- SM-CTRN 的 `core.h` / `core.c`
- `current_action`
- 自己的 `Store`（`CHRISTUS-DATA-01`）

`UnifiedSubjectState` 有：

- `world_state`
- `Memory`
- `AffectState`
- `NeedState`
- `SelfModel`
- `autonomous_questions`
- `unified_subject.json`

两者在同一次交互中被执行，但没有共享同一个权威状态。

### 1.2 三套持久化

| 存储 | 位置 | 所有者 |
|---|---|---|
| Data Store | `CHRISTUS-DATA-01` | DataSubject |
| PlatformStore | `christus_platform/state/platform.db` | PlatformRuntime |
| Unified Memory | `christus_platform/state/unified_memory.db` | UnifiedSubject |

三套都可以写，互为旁路。

### 1.3 行动不由主体核心决定

```python
# CHRISTUS-DATA-01/cognition_adapter/adapter.py:31
INTENT_TO_ACTION = {
    "question": "ask", "directive": "request",
    "commissive": "promise", "inform": "inform", "none": "wait",
}

# adapter.py:188
self.subject.current_action = INTENT_TO_ACTION.get(
    str(turn.get("intent", "none")), "wait")
```

行动由用户 intent 决定，不是由 `core.h/c`、情绪、记忆或目标决定。

---

## 2. 唯一主体的定义

推荐：

> **唯一主体 = 一个 `SubjectRuntime` + 一个 `SubjectState` + 一个权威写入者。**

`SubjectState` 是唯一权威状态，至少包含：

```
identity
core                 # SM-CTRN: h, c, 参数引用, 版本
affect               # AffectState
needs                # NeedState
self_model           # SelfModel
working_memory       # 当前对话/任务工作集
episodic_memory      # 经历
semantic_memory      # 概念/知识
world_model          # 实体/事件/空间/时间
prediction           # 预测与结算
questions            # 自主问题
goals                # 当前目标
action_history       # 行动与结果
provenance           # 每个状态的来源
```

核心原则：

1. 所有子模块只接收 `SubjectState` 的只读快照或受控句柄；
2. 所有写操作通过 `SubjectRuntime.apply(event)` 进行；
3. 其他存储只能是 **适配器/日志**，不能成为第二权威；
4. 每轮结束只有一个 `state_revision` 增加。

---

## 3. 各子模块职责

| 模块 | 职责 | 不能做什么 |
|---|---|---|
| `SubjectRuntime` | 唯一生命周期、事件路由、状态提交、快照 | 不实现具体认知算法 |
| `CoreAdapter`（原 DataSubject） | 运行 SM-CTRN，提供 `h/c` 和核心更新 | **不能决定最终行动**；不能拥有独立主体身份 |
| `Memory` | 经历/语义/概念持久化 | 不能自行写冲突状态 |
| `WorldModel` | 实体、事件、时间、空间、身份假设 | 不能直接发行动 |
| `AffectState` | 连续内部状态 | 不能把固定标签当情绪概念 |
| `NeedState` | 需求张力 | 不能直接产生行动 |
| `SelfModel` | 自我能力/局限/历史 | 不能替代主体判断 |
| `ActionSelector` | 统一候选生成与选择 | 不能绕过状态与权限 |
| `LLMAdapter` | 语言理解/推理工具 | 不能写权威事实；不能直接执行外部动作 |
| `PlatformStore` | 对话日志/审计 | 不能作为主体记忆权威 |

---

## 4. SM-CTRN 的准确定位

SM-CTRN 应保留为 **核心动力学子模块**，不是第二个 Subject。

它负责：

- 连续内部状态 `h/c`；
- 预测/误差驱动的状态更新；
- 为注意、情绪、目标提供状态特征；
- 在训练充分的域中提供行动 **先验**。

它不负责：

- 对话语义；
- 长期记忆；
- 世界模型；
- 最终行动授权；
- 用户意图分类。

`DataSubject` 应改为 `CoreAdapter`：

```
CoreAdapter.step(percept) -> core_state, prediction, features
```

不再设置 `current_action`。

---

## 5. CoreActionReadout 可行性结论

### 5.1 真实输入输出

`christus/core_readout.py`：

- 输入：`[core.h; core.c]`，维度 `core.total_units + core.concept_dim`（264）；
- 输出：一个标量 `pred`；
- 训练：在线 normalized LMS，目标 `scent_x`（球左右偏移）；
- 行动：只在 `Practice` 的 action scores 上给 `move_east/move_west` 加 bias；
- 输出动作只有左右移动，不是通用行动。

### 5.2 结论

```
CoreActionReadout 不是通用行动读出。
它是“球气味左右偏移 → 左右运动偏置”的线性实验读出。
```

因此：

- **不能直接接入生产对话**；
- 不能输出“回答/询问/观察/回忆/等待”等行动；
- 没有在对话/认知动作上训练；
- 其权重是任务特定的，不是主体价值系统。

`affect02/experiment.py:146-148` 也明确记录：

```json
"readout_action_used": false,
"readout_action_api": "CoreActionReadout.action exists but is not called"
```

### 5.3 设计选择比较

| 方案 | 优点 | 问题 | 结论 |
|---|---|---|---|
| A. 核心 h/c 直接产生行动 | 最“内生” | 当前 core readout 只对球偏移有效，无对话/认知动作训练 | 不可直接用于生产 |
| B. 内部状态生成认知目标，再调用 LLM | 稳定、可解释 | 可能退化为“目标状态机 + LLM” | 作为过渡可接受 |
| C. 核心 + LLM 共同产生候选，由统一主体选择 | 保留核心影响，又利用语言能力 | 需要统一候选/权限/评估 | **推荐主架构** |
| D. 其他 | 可能更优 | 当前无证据 | 待验证 |

推荐 **C**，但加一条硬约束：

```
CoreActionReadout 不进入生产行动选择；
SM-CTRN 以 h/c 特征、预测误差和内部状态影响候选评分；
对话/认知/外部行动由统一 ActionSelector 生成和裁决。
```

---

## 6. 三类行动

### 6.1 对话行为

```
answer / ask / explain / express_uncertainty /
disagree / request_help / refuse
```

由语言层生成候选，但由主体状态、目标、权限选择。

### 6.2 内部认知行为

```
recall / inspect_memory / reason / form_question /
review_belief / learn / wait / re_evaluate
```

由 `NeedState`、`AffectState`、问题队列、预测误差产生候选。

### 6.3 外部世界行动

```
capture_frame / listen_audio / call_tool /
act_in_simulation / robot_action
```

必须经过权限/安全层，不能由语言模型直接执行。

`INTENT_TO_ACTION` 只能作为 **对话行为先验**，不能作为最终行动。

---

## 7. 统一认知闭环

```text
外部世界 / 用户输入
→ PerceptionEvent
→ SubjectRuntime.observe()
→ SubjectState 更新（core, affect, needs）
→ 注意/显著性
→ 目标与问题候选
→ 需要时调用 LLM
→ LLM 结果作为 CandidateBelief
→ 主体评价/吸收/拒绝
→ 记忆/世界模型/自我模型更新
→ ActionSelector 选择对话/认知/外部行动
→ 执行
→ OutcomeEvent
→ 同一 SubjectState 更新
```

关键：

- 每轮只增加一个 `state_revision`；
- 每个候选行动带来源（core/affect/memory/LLM）；
- LLM 输出标记 `source=model, status=model_inferred`；
- 科研证据审查在 `ResearchObserver`，不在 `SubjectState` 写入路径上；
- 行动结果回到同一个 `SubjectState`。

---

## 8. 统一记忆

推荐分层，但一个权威写入者：

```
SubjectState (authoritative, in memory)
  ├─ working_memory
  ├─ episodic
  ├─ semantic/concept
  ├─ world_model
  ├─ self_model
  └─ prediction/questions

Persistent adapters (one writer: SubjectRuntime)
  ├─ unified_memory.db       # episodic/semantic/concept/world
  ├─ subject_core.ckpt       # SM-CTRN weights/state
  └─ platform.db             # dialogue audit log, read-only from Subject
```

规则：

1. `unified_memory.db` 是主体记忆权威；
2. `platform.db` 是平台对话日志，不再被当作主体记忆；
3. `CHRISTUS-DATA-01 Store` 只保存 core checkpoint，不保存第二套经历；
4. 所有写入带 `subject_id + revision + provenance`；
5. 重启时先加载 `SubjectState`，再挂载 core checkpoint；不反向用平台历史重建主体。

迁移：

```
阶段 1：只读并行
阶段 2：SubjectRuntime 统一写
阶段 3：旧 Store 标记 archived/read-only
```

不删除现有数据库；先快照。

---

## 9. LLM 与主体

LLM 是工具，不是主体。

- 主体决定是否调用；
- 主体构造问题；
- LLM 输出是 `model_inferred`；
- 主体可吸收、质疑、搁置；
- LLM 不能写权威事实；
- LLM 不能直接执行外部动作；
- 主体信念不需要独立证据才允许保存。

---

## 10. 数据安全与兼容

- 不 `git reset/checkout/clean/stash`；
- 不删除数据；
- 不覆盖历史报告；
- 不重启生产；
- 不启动摄像头；
- 迁移前做 SQLite 在线备份和源码快照；
- 旧数据保留只读；
- 同一 `subject_id` 不变；
- 状态迁移先影子写入，再切换读取。

---

## 11. E01–E06 验收实验

### E01 主体唯一性

同一输入前后：

```
state_revision +1
subject_id 不变
只有一个 state root 被写
```

失败：两个不同 `subject_id`/state 同时变化。

### E02 核心状态与行动因果

固定输入，改变 `core.h` 的安全模拟状态，比较候选行动和最终选择。  
必须排除 `INTENT_TO_ACTION` 固定映射。  
失败：行动完全由 intent 决定。

### E03 行动反馈

执行安全对话/认知行动 A/B，检查结果是否进入同一 `SubjectState` 的 `action_history` 和 `episodic_memory`。  
失败：结果只进平台日志。

### E04 记忆影响

相同输入，两个隔离副本：

- A 有相关历史；
- B 无相关历史。

比较回答、后续问题、目标。  
不得人工把答案注入上下文。

### E05 重启连续性

重启后检查：

- subject_id；
- core checkpoint；
- memory retrieval；
- 未解决问题；
- 自模型；
- 能引用旧经历。

### E06 LLM 工具关系

同一问题：

- A 允许调用 LLM；
- B 禁止调用。

比较行动/回答/是否记录 `llm_called`。  
主体应能选择，而不是固定路由。

---

## 12. 可能失败的情况

1. SM-CTRN 的 `h/c` 与对话/认知动作没有可学习关系；E02 会失败。
2. 现有 `CoreActionReadout` 只适用于球任务；不能外推。
3. 统一迁移导致旧快照不兼容。
4. LLM 仍主导所有回答，主体只做路由。
5. 记忆检索仍不能因果影响推理。
6. 情绪维度仍是固定输入映射。
7. 传感器/权限不可用，视觉闭环无法验证。

---

## 13. 文件级修改计划（未来实施，不在本阶段执行）

| 文件 | 计划 |
|---|---|
| 新建 `christus_platform/subject_runtime.py` | 唯一 `SubjectRuntime` / `SubjectState` / 事件提交 |
| `CHRISTUS-DATA-01/cognition_adapter/adapter.py` | `DataSubject` → `CoreAdapter`；删除 `current_action`/`INTENT_TO_ACTION` 作为最终行动 |
| `christus_platform/runtime.py` | `PlatformRuntime.chat` 只调用 `SubjectRuntime`；`PlatformStore` 变日志 |
| `christus_hybrid_local/session.py` | `turn` 不再创建第二 UnifiedSubject；合并到 SubjectRuntime |
| `christus_platform/server.py` | `/api/chat` 只走 SubjectRuntime |
| `christus_hybrid_local/memory.py` | 唯一写入 API；`evaluate_inference` 降为 ResearchObserver，不阻断主体信念 |
| `christus_hybrid_local/autonomous.py` | 行动候选分层；affect/need 作为候选来源，不直接固定 |
| `christus/core_readout.py` | 保留为球任务实验；不导入生产 |

---

## 14. 下一阶段唯一优先任务

**建立唯一 `SubjectRuntime`，让一次输入只更新一个 `SubjectState`，并由统一 `ActionSelector` 产生一个实际动作。**

具体第一步：

```
删除/旁路 DataSubject 的固定 intent→action
→ CoreAdapter 只输出 core features
→ SubjectRuntime 生成对话/认知/外部行动候选
→ 一个 ActionSelector 选择一个动作
→ 结果写回同一 SubjectState
```

不直接把 `CoreActionReadout` 接入生产；它只在 E02 中作为受控特征来源测试。

为什么优先：

- 没有唯一主体，情绪、记忆、问题、行动都不属于同一个存在；
- 没有统一行动，任何“自主性”都只是语言层行为；
- 其他整改（情绪、记忆、社会化）都会再次分裂。

验证：

```
E01 通过
E02 通过（行动不再由 intent 固定）
E03 通过（结果回同一主体）
```

在这三项通过前，不进入 P1。

---

## 15. 结论

当前系统拥有真实视觉、语言、记忆和问题能力，但生产架构是：

```
两个 Subject
三套持久化
固定 intent→action
CoreActionReadout 未接入且不适配对话
科研门控侵入主体信念
```

P0.1 不应先加新功能，而应先建立唯一主体与统一行动选择。  
SM-CTRN 保留为核心子模块；LLM 保留为工具；CoreActionReadout 不直接进入生产。

本设计等待用户与研究负责人审阅，不自动开始迁移。
