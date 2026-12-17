# CHRISTUS_ROOT_ARCHITECTURE_AUDIT_REPORT

审计时间：2026-11-30 19:29–19:40（Asia/Shanghai）
审计模式：只读；未修改源代码、配置、模型参数或数据

---

## 1. 当前版本与完整性

- 仓库：`C:\Users\researcher\Documents\ChatGPT\论文研究\CHRISTUS-INTEGRATION-01`
- 分支：`christus-organism-01`
- Git HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
- 工作区：**脏**
  - 已删除：`CHRISTUS_ORGANISM_NATURE_MANUSCRIPT.pdf`、`NATURE_COVER_LETTER.pdf`、`NATURE_FIGURES/*`
  - 已修改：`christus_platform/runtime.py`、`server.py`、`static/app.js`、`static/index.html`、`start_christus.ps1`
  - 大量未跟踪 `.dsh-office-*` 目录
- `PHASE0_FREEZE.md`：**不存在**
- 生产 PID：**12252**
- 健康检查：200，`{"ok": true, "service": "christus"}`
- 本地模型：`Qwen3.5-9B-Q4_K_M`，PID 11072，llama.cpp Vulkan
- 当前传感器：mic=false，camera=false；权限均为 true

结论：冻结基线只有 Git HEAD，没有可核验的 Phase 0 冻结文档；当前运行版本与工作树不完全一致，审计对象是 HEAD + 当前未提交修改后的运行版本。

---

## 2. 真实架构：不是单一主体

生产聊天入口：

```
/api/chat
→ Session.turn()                      christus_hybrid_local/session.py:6619
→ self.runtime.chat()                session.py:6664
    → PlatformRuntime.chat()         christus_platform/runtime.py:144
        → DataAdapter.step_turn()    runtime.py:171
            → DataSubject.step()     CHRISTUS-DATA-01/cognition_adapter/adapter.py
        → decision_hook()            runtime.py:181
        → responder.respond()        runtime.py:192
→ Session 再用自己的 UnifiedSubject 计算记忆、概念、世界状态
```

这条链里同时存在两个主体状态：

1. `DataSubject`（SM-CTRN 核心，`Core` 的 `h/c`，`CHRISTUS-DATA-01`）
2. `UnifiedSubjectState`（`christus_platform/state/unified_subject.json`，混合 `Session`）

对应至少三套持久化：

- `CHRISTUS-DATA-01` 的 `Store`（DataSubject）
- `christus_platform/state/platform.db`（PlatformStore 会话）
- `christus_platform/state/unified_memory.db`（UnifiedSubject Memory）

这不是“统一主体”，而是**两个主体、三套状态**。  
这是本次审计最严重的 P0。

---

## 3. 行动读出：名存实亡

### 证据

`DataSubject` 的行动来自固定映射：

```python
# CHRISTUS-DATA-01/cognition_adapter/adapter.py:31
INTENT_TO_ACTION = {
    "question": "ask", "directive": "request", "commissive": "promise",
    "inform": "inform", "none": "wait",
}

# adapter.py:185-190
def step_turn(...):
    self.subject.current_action = INTENT_TO_ACTION.get(
        str(turn.get("intent", "none")), "wait")
    result = self.subject.step()

# adapter.py:133-134, 175-176
def action_hook(self, subject):
    return self.current_action, "data01.human_intent"
```

也就是说：

```
用户 intent → 固定 action
```

核心 `h/c` 没有决定行动。

`CoreActionReadout` 存在于：

```
christus/core_readout.py
```

但平台与混合主体均未导入它。`affect02/experiment.py:146-148` 明确记录：

```json
"readout_action_used": false,
"readout_action_api": "CoreActionReadout.action exists but is not called"
```

结论：

- `CoreActionReadout.action` 是**死代码**
- 实际行为是 `INTENT_TO_ACTION` 的固定映射
- 主体没有“根据内部核心状态选择行动”的通路

这是 P0。

---

## 4. 情绪系统

### 4.1 状态是连续的

`AffectState` 有固定维度：

```
curiosity, frustration, relief, fatigue,
risk_sensitivity, social_motivation, stress_load
```

`update()`（`appraisal.py:106`）根据 `Appraisal` 做连续更新、衰减和基线回归，不是简单标签。

### 4.2 但输入是预分类文本

上游 `emotion_from_text()` 将文本映射为固定情绪标签：

```
happy/sad/angry/fear/...
```

`TextSocialWorld` 用 `VALENCE` 固定表产生 reward：

```
happy → +1, sad/angry/fear → -1
```

`AFFECT_GAIN`（`autonomous.py:68`）是固定“目标类型 → 情绪权重”表。

因此：

```
文本 → 预分类标签 → 固定 valence → AffectState
```

不是从经历中自行形成情绪概念。

### 4.3 对行动的影响未证明

`apply_affect()`（`autonomous.py:103`）会改变目标价值/成本；`choose()` 会使用这些分数。  
但没有受控 A/B 运行证明：

```
相同输入 + 不同 AffectState
→ 不同目标选择
→ 不同实际行动
```

结论：

- 情绪状态：**部分证实**（连续动态）
- 情绪概念形成：**未证实**
- 情绪→目标：**代码路径存在，行为未证实**
- 情绪→行动：**未证实**（因为行动本来就被固定 intent 决定）

---

## 5. 认知与自主性

### 5.1 已有真实能力

开放推理已经能产生实质回答；实际测试：

- 颜色主观体验
- 河流身份连续性
- 时间连续性

回答包含解释、倾向、不确定性和后续问题。

`LocalCognitiveLanguage._open_reasoning()`（`language.py:90`）绕过了证据复述，实际调用模型。

### 5.2 但科研门控仍侵入认知

`Memory.evaluate_inference()`（`memory.py:2103`）仍规定：

- 无直接证据 → `theory_only`
- 不完整 → `rejected_incomplete`

`Memory.subject_appraise_inference()`（`memory.py:2179`）再执行一次证据/冲突审查。

这会把“主体自己的暂定观点”降级为理论，而不是允许其作为主体信念保存。

### 5.3 问题循环仍不连续

已有 `autonomous_questions`、`GoalGenerator`、`world_review`、`question`。  
但仍存在：

- `waiting_for_distinct_evidence` 排除（`autonomous.py:1844`）
- `awaiting_evidence` 状态
- 问题生成后不保证继续执行
- 14 个问题中多数停在 `partially_evaluated`

结论：

- 自主提出问题：**部分证实**
- 自主选择问题：**部分证实**
- 自主形成并保存暂定观点：**部分证实**
- 自主持续研究：**未证实**

---

## 6. 视觉与真实世界

当前 `CameraStream`/`VisionSensor` 存在，单帧采集和 VL 分析可用；实际得到过：

- `obs_bfca2eb4c4` 语义分析；
- `obs_8a2283506b` / `obs_bea80abd50` 人脸检测；
- 图像哈希、时间、路径。

但审计时：

```
mic=false, camera=false
```

没有持续视觉流。

已有 `entity_state_history`、`visual_objects`、`object_observations`，但视觉结果是否改变后续语言判断，尚无对照证据。

结论：

- 单帧真实感知：**已证实**
- 持续视觉：**未证实**
- 视觉→语言/目标因果：**未证实**

---

## 7. 大语言模型整合

存在至少两层语言：

- `christus_hybrid_local.language.LocalCognitiveLanguage`
- `christus_platform.language.LocalLanguage`

`Session._decide()` 可以选择 `local` 或 `language`。  
开放问题现在会走 `LocalCognitiveLanguage._open_reasoning()`，实际模型输出已验证。

但：

- 平台 `PlatformRuntime` 自己还有语言层；
- 语言回答要么写平台 `platform.db`，要么写 `unified_memory.db`；
- 两条记忆不统一。

结论：LLM 已能作为推理工具，但尚未成为单一主体的统一语言/记忆接口。

---

## 8. 长期记忆与学习

真实记录：

```
subject_key=主体回答
source=model
status=model_inferred
```

当前 25 条主体回答。

但记忆检索测试：

```
“你还记得我们刚才讨论的颜色问题吗？”
```

模型仍说“作为 AI 没有持续记忆”，随后才给出近似内容。

这说明：

- 文本保存：**已证实**
- 检索进入上下文：**部分证实**
- 记忆因果改变推理：**未证明**
- 跨重启连续学习：**未证明**

而且 `platform.db` 与 `unified_memory.db` 分离，不能称为单一长期记忆。

---

## 9. 自我表征与社会化

`self_state` 中有 `self_model`、`self_model_history`、`future_self_model`、`self_limitation` 等；  
`SelfDevelopmentCore.sync_self_model()` 会记录能力。

但：

- 自我模型是否影响当前对话/行动，未证明；
- 没有持续的社会互动循环；
- `social_experience01` 是独立实验目录，不是生产入口；
- 没有证据表明主体通过真实互动形成人物关系或社会理解。

结论：

- 自我状态持久化：**部分证实**
- 自我模型影响行为：**未证实**
- 社会化：**未进入生产**

---

## 10. 模块分类

| 模块 | 分类 | 理由 |
|---|---|---|
| `UnifiedSubject` / `world_state` / `Memory` | **保留** | 真实状态、经历、实体历史已存在 |
| `CameraStream` / `VisionSensor` / VL | **保留** | 单帧真实感知可用 |
| 开放推理 `_open_reasoning` | **保留** | 实际产生实质回答 |
| `autonomous_questions` / `GoalGenerator` | **重写** | 问题入队存在，但循环与优先级不完整 |
| `DataSubject` 固定 `INTENT_TO_ACTION` | **废弃** | 行动不由核心决定 |
| 双 Subject 结构 | **废弃/重构** | 违反单一主体原则 |
| `platform.db` + `unified_memory.db` + Data Store | **整合** | 三套记忆/状态 |
| `theory_only` / `awaiting_evidence` 全链 | **重写** | 科研门控阻断主体信念 |
| `AffectState` | **重写** | 连续动态存在，但输入预分类、行动无因果 |
| `CoreActionReadout` | **保留但接入** | 当前是死代码 |
| 社会化 | **待验证** | 只有独立实验，无生产链 |

---

## 11. 与原始总纲的偏离

1. **世界先于抽象**：单帧视觉存在，但持续物理经验没有进入统一主体。
2. **情绪机制**：状态动态有，但情绪标签/valence 是预设映射。
3. **自主认识**：开放推理已修复，但科研门控仍把主体暂定观点降级。
4. **经历改变主体**：记忆保存存在，因果改变未证明。
5. **语言共同演化**：语言与视觉/记忆仍分层。
6. **社会化**：未进入生产。
7. **LLM 定位**：已作为工具，但被两个语言层和两套记忆分裂。

---

## 12. 最严重架构错误

**P0：双主体 + 固定行动**

```
DataSubject (SM-CTRN)  ── 固定 intent→action
        ≠
UnifiedSubject          ── 语言、记忆、世界模型、问题
```

两者在同一次 `/api/chat` 中都被执行，但互不拥有对方的状态。  
`CoreActionReadout` 未接入，行动不由核心决定。

这不是“主体还不够聪明”，而是**主体根本没有一个统一的行动读出**。

---

## 13. 主体僵化的具体原因

1. `DataSubject.current_action` 由 `INTENT_TO_ACTION` 固定。
2. `CoreActionReadout` 未调用。
3. `evaluate_inference` 将无独立证据的推理降为 `theory_only`。
4. `subject_appraise_inference` 再审查一次。
5. `waiting_for_distinct_evidence` 可排除目标。
6. 平台与混合 Session 各自维护记忆/语言。
7. 视觉、情绪、问题、世界模型不在同一决策路径。

---

## 14. 证据不足

- 没有跨重启的 A/B 记忆因果实验；
- 没有情绪状态 A/B 目标选择实验；
- 没有持续视觉流下的行为差异；
- 没有社会化生产记录；
- 没有 `CoreActionReadout` 的生产调用记录；
- 没有 Phase 0 冻结文档。

---

## 15. 整改优先级

- **P0**：统一主体与行动读出；删除固定 `INTENT_TO_ACTION` 作为生产行动。
- **P1**：统一三套记忆；把主体信念与科研证据审查分离；情绪输入去预设化。
- **P1**：让问题循环持续运行并产生实际状态变化。
- **P2**：持续视觉、跨时间实体、真实社会互动。
- **P3**：冻结文档、工作树清理、报告与版本一致性。

---

## 16. 下一阶段唯一最重要的研究任务

**把两个主体合并为一个，并让行动由 `CoreActionReadout` 产生。**

具体验收：

```
同一输入
→ 一个 Subject 的核心 h/c
→ CoreActionReadout.action
→ 实际输出/行动出口
→ 环境反馈
→ 同一 Subject 的记忆与状态更新
```

必须证明：

1. 行动不再由 `INTENT_TO_ACTION` 固定；
2. 改变核心状态会改变行动；
3. 行动结果进入同一记忆；
4. 下一次输入使用同一状态。

在这个任务完成前，情绪、长期记忆、自主问题和社会化都无法在“统一主体”意义上成立。

---

## 审计结论

当前系统有真实感知、真实语言推理、真实视觉分析和真实记忆记录，  
但**生产架构不是一个统一主体**：

```
两个 Subject
三套状态/记忆
行动由固定 intent 映射
核心读出未接入
科研门控仍阻断主体信念
```

因此不能把当前系统称为“已经形成自主认知主体”。  
最优先整改不是增加能力，而是先让主体只有一个，并让行动真正来自它自己的核心状态。

审计结束，等待用户审阅和批准；未修改任何源代码、配置、模型参数或数据。
