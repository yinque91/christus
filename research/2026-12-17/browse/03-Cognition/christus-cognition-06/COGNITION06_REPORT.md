# CHRISTUS-COGNITION-06 — 首次自主知识获取

日期：2026-11-27
服务：`http://127.0.0.1:8765`
PID：20528
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. 原来为什么没有调用 Qwen

逐段排查 `Subject → GoalGenerator → choose → use_llm → Qwen` 后，
发现不是一个原因，而是连续四个真实故障：

1. **AutonomousLoop 属性错误**
   `_propose_questions()` 使用了 `self.memory`，但 `memory` 属于
   `GoalGenerator`，`AutonomousLoop` 没有该属性。  
   结果：`AttributeError: 'AutonomousLoop' object has no attribute 'memory'`，
   自主探索在候选问题阶段就终止。

2. **候选问题 JSON 被截断**
   修复属性后，Qwen 被实际调用，但要求模型输出 JSON，256/384 tokens
   内 JSON 不完整：
   `EngineError: invalid JSON from model`。  
   调用没有形成候选目标。

3. **解析器缺少 `re` 导入**
   改成纯文本“主题/问题”解析后，出现
   `NameError: name 're' is not defined`。  
   Qwen 调用发生了，但解析阶段崩溃，候选依旧为空。

4. **旧 llama-server 占用 GPU**
   多次重启后残留 llama-server 占用显存，16 层也出现
   `unable to allocate Vulkan0 buffer`。  
   清理残留进程后 Qwen 才重新附着。

另外，旧的“最近一条记忆”回退会把“谢谢，刚才的回答有帮助”这类社会
客套话当作学习主题，产生无意义目标；已移除该回退。

## 2. 实际修复

`christus_hybrid_local/autonomous.py`：

- `_propose_questions` 改用 `self.session.memory`；
- 不再要求 Qwen 输出 JSON，改为纯文本：
  `主题：...` / `问题：...`；
- 增加 `import re`；
- 移除“从任意 recent memory 生成 epistemic 目标”的回退；
- 无 concept/knowledge target 时，先让 Qwen 提出候选问题；
- 候选仍由 Subject 的 `LearningGoal` 评分/选择；
- Qwen 调用才计入 `qwen_calls`；
- 提案失败不永久阻塞，可在下一次循环重试；
- 提案与学习共用时间窗预算，默认 2 次/小时。

服务仍在同一 `HybridSession`、同一 UnifiedState、同一 memory DB 中运行；
没有创建第二个 Subject。

## 3. 是否发生真实 Qwen 调用

**是。**

本轮实际运行：

```text
autonomy.qwen_calls = 2
```

一次用于候选问题生成，一次用于对选中主题的学习回答。  
不是代码路径推断，也不是伪造计数。

## 4. 是否形成新知识

**是，但只是 model_inferred，不是已验证事实。**

新 concept：

```text
name: 识别用户反馈中的隐含信息
status: model_inferred
provenance: qwen
uncertainty: 0.3
mastery: 0.15
attributes:
  - 回答可能解决了用户明确提出的具体问题。
  - 回答可能提供了用户未曾想到的解决方案。
  - 回答可能以简洁易懂的方式解释了复杂概念。
relations: []
```

摘要说明：从“有帮助”的简短评价反推用户具体困惑，需要上下文线索；
证据不足时保留推断。

这不是外部事实验证，也不是“已经完全掌握”。`mastery=0.15` 仍很低，
`relations` 为空，说明世界模型关联尚未形成。

## 5. 新知识保存在哪里

- live memory：`christus_platform/state/unified_memory.db`
- 表：`concepts`、`concept_attributes`、`concept_evidence`
- concept summary 同时写为 `[concept] ...` semantic memory，可被
  `LongTermMemory.retrieve` / `EvidenceBuilder` 检索
- 来源/事件：`metadata.source=qwen`，`event_id=autonomous-internal:561`
- 错误历史 concept 仍保留为 `disputed`，未删除

## 6. 新知识如何影响后续目标

- 新 concept 已进入 `memory.concepts()`；
- `GoalGenerator` 会把它作为低 mastery concept 候选；
- 当前 `pending_learning_questions` 保存了 Qwen 提出的具体问题；
- `autonomous.self_state.last_learning` 记录 topic/concept_id/status；
- 未来检索可通过 semantic memory 命中该 concept；
- 但本次尚未观察到“该 concept 改变后续回答/行为”的实际案例，
  不能宣称已验证影响。

## 7. 当前真实运行状态

```text
step=561
language_source=local-cognitive-engine
autonomy.running=true
autonomy.qwen_calls=2
```

最近自主结果：

```text
topic: 识别用户反馈中的隐含信息
question: 如何从“有帮助”的简短评价中反推之前的回答
          具体解决了什么潜在困惑？
status: model_inferred
```

## 8. 持续学习能力

- 完成当前 goal 后会重新读取 concept/gap/need/appraisal；
- 新 concept 的 mastery 低，会成为后续候选；
- 无具体目标时可再次请求 Qwen 提出候选（受时间窗预算限制）；
- 不设固定课程；
- 没有目标时 WAIT；
- 不能无限调用 Qwen。

## 9. 尚未实现

- D:\Christus_Knowledge 仍为空：没有文档学习。
- 新 concept 的 attributes 有 3 条，relations 为空；世界模型仍很薄。
- 新知识尚未在真实对话中被验证为可改变判断。
- 没有外部证据，不能把 model_inferred 升级为事实。
- 摄像头/真实视觉仍未接入。
- 社会/自我模型样本很少。
- 用户聊天与自主 Qwen 的优先级/Lock 未处理（本轮明确不处理）。
- 未重跑历史测试或 72 组实验。

## 10. 结论

自主学习停滞的真实原因已定位并修复：属性错误、JSON 截断、缺少 `re`
导入、残留 llama-server 占显存，以及无意义 social memory 回退。

本轮**发生了真实 Qwen 调用（2 次）**，并形成了第一个 model_inferred
concept；它已进入统一长期记忆和后续目标候选。

但这不是“已经掌握事实”，也没有文档证据或视觉观察。下一步应让该
concept 参与后续检索/对话，并形成新的具体 gap，而不是重复同一问题。
