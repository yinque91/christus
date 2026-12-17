# CHRISTUS-COGNITION-08 — 基础知识学习状态

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：2560
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. 代码修改

### 概念类型

`memory.py`：

- `concepts.kind` 新增：entity / category / property / process / skill /
  relation / abstract_concept；
- `upsert_concept(..., kind=...)` 保存类型；
- 已有 `识别用户反馈中的隐含信息` 标为 `skill`；
- historical 错误 concept 仍 disputed。

### 两种学习模式

`session.py` 新增 `general_learn(topic, question)`：

- 明确告诉 Qwen：这是一般知识学习，使用预训练知识；
- 不要求它证明某个具体用户的意图；
- 要求输出定义、属性、相关概念/关系、适用条件、反例、不确定性；
- 结果以 `provenance=model_prior`、`status=model_inferred` 保存；
- 不标记为 verified，不当作外部证据；
- 关系只保存 Qwen 明确给出的；没有就为空。

`autonomous.py`：

- Qwen 候选问题改成一般知识方向：从已有概念中找更基础概念；
- 候选 kind=`general`，仍由 Subject 评分选择；
- `general` 目标走 `session.general_learn`，不是具体事件推断；
- `_has_knowledge_target` 不再因“已有 concept”就强制关系推断；
- 持久化 attempted goals / pending / completed questions；
- relation 目标仍保留，但不会被强制。

### 关系字段

`concept_relations` 增加：

- source
- uncertainty
- evidence

关系仍保持 model_inferred/model_prior，不升级为事实。

## 2. 当前真实状态

```text
step=570
autonomy.running=true
qwen_calls=1
last_learning.topic=从模糊反馈中提取具体认知线索
last_learning.status=unresolved
```

当前 concepts：

```text
识别用户反馈中的隐含信息
  kind=skill
  status=model_inferred
  mastery=0.15
  uncertainty=0.3
  attributes=3
  relations=0

你好。请用一句话说明你现在能确定什么、不能确定什么。
  kind=abstract_concept
  status=disputed
  attributes=5
  relations=1（历史无效关系）
```

本轮 Qwen 返回：

> 由于当前没有提供具体的概念或资料，无法建立具体的概念关系……

因此：

- 没有新增一般知识 concept；
- 没有新增有效 relation；
- 没有把拒答写成知识。

## 3. 一般知识路径

代码路径已存在：

```text
Subject 选择 general goal
→ session.general_learn
→ Qwen 预训练知识
→ 概念/属性/关系
→ memory.upsert_concept
→ provenance=model_prior
```

但实际运行中，目标仍落在旧的“关系推断”路径，Qwen 回答证据不足；
general_learn 尚未产生新知识。这是实际观察，不是代码不可用。

## 4. 已有知识参与未来

- concept 会被 `GoalGenerator` 读取；
- `internal_turn` 会把 concept summary/attributes 注入问题；
- `general_learn` 使用 concept 作为主题；
- 新 concept 会写 semantic memory，可被检索；
- 仍有 mastery/uncertainty，不冒充掌握。

## 5. 防止重复

- attempted_learning_goals 持久化；
- pending_learning_questions 完成后移除；
- completed_questions 保留；
- gap attempts 限制重复；
- 同目标无新证据不反复执行。

## 6. 当前未实现

- 没有成功的一般知识 concept；
- 现有 skill concept 仍 `relations=0`；
- D:\Christus_Knowledge 为空；
- Qwen 在缺少上下文时仍会拒答；
- 真实视觉未接入；
- 社会/自我模型样本不足；
- 长期连续运行未验证；
- 未重跑历史测试/72 组实验。

## 7. 结论

概念类型、general_learn、一般知识候选、关系来源字段和防重复机制已实现；
但本轮实际 Qwen 调用仍返回证据不足，没有形成新的一般知识或关系。

不能把 general_learn 代码路径、Qwen 调用次数或数据库字段等同于主体已经
掌握知识。当前仍是 **PARTIAL**。
