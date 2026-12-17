# CHRISTUS-COGNITION-12 — 知识运用与修正机制

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：27808
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. 实际修改

### 知识来源修正

`memory.set_concept_provenance()` 已把：

```text
世界与语言共同演化
```

的来源修正为：

```text
provenance = user_reported
metadata.hypothesis_source = user_reported
metadata.interpretation_source = model_prior
metadata.applicability = general theoretical hypothesis; not a specific event fact
```

四条属性和两条关系仍是：

```text
provenance = model_prior
status = model_inferred
```

即：用户提出研究假设，Qwen 给出解释；解释不能被反写成假设的原始来源。

### 按任务检索知识

`memory.concept_search(query, limit)`：

- 不再无条件注入整个知识库；
- 按当前问题检索相关 concept；
- 排除 disputed/corrected；
- 返回最多 3 个相关 concept。

`memory.knowledge_context(query, limit)` 返回：

- name / summary；
- attributes；
- relations；
- provenance；
- status；
- uncertainty。

### 知识参与内部认知

`session.internal_turn()`：

- 如果 topic 有精确 concept，注入其摘要/属性；
- 否则按当前问题检索相关 concept；
- 只注入最多 3 个；
- 明确标注 `model_inferred/model_prior`，不是现实证据；
- 记录真实使用：`knowledge_uses` 表；
- 更新 `self_state.last_knowledge_use`。

### 知识应用目标

`GoalGenerator` 新增：

```text
apply:<concept_id>
```

当 concept 有属性且有关系时，主体可以形成“使用已有结构解释一般问题”的
候选目标；仍由 Subject 选择，不强制。

### 修正机制

新增 `knowledge_revisions` 表：

- 旧 summary；
- 新 summary；
- reason；
- source；
- 旧/新 metadata。

`upsert_concept()` 在已有 concept 内容变化时先写 revision，不静默覆盖。

接口：

```text
GET /api/knowledge/revisions
```

## 2. 实际运行证据

本轮实际状态：

```text
step=577
autonomy.running=true
qwen_calls=2
```

实际知识使用记录：

```json
{"query": "世界与语言共同演化",
 "concepts": ["世界与语言共同演化"]}
```

说明知识确实被检索并注入内部问题。

但 Qwen 本轮回答：

> 根据现有记录，我无法确认这一点。我不会在没有证据时编造答案。

因此：

- **知识可检索：是**
- **知识被注入：是**
- **Qwen 被调用：是**
- **知识被正确应用：未证明**
- **产生新知识：否**
- **知识改变判断：未观察到**

## 3. 当前知识结构

`世界与语言共同演化`：

```text
kind=abstract_concept
status=model_inferred
provenance=user_reported
uncertainty=0.6
mastery=0.15
attributes=4
relations=2
```

属性：

- 双向因果性
- 历时性
- 范畴化重构
- 适应性

关系：

- 世界与语言共同演化 --理论支撑与争议--> 语言相对论
- 世界与语言共同演化 --机制基础--> 具身认知

关系带：

- relation_type
- direction
- conditions
- source=model_prior
- uncertainty=0.6
- evidence/source_span

## 4. 修正记录

当前 `/api/knowledge/revisions` 返回 0 条。  
原因：本轮没有产生新的、可写入的 concept 内容变化；没有静默覆盖。

机制已存在，实际修正尚未发生。

## 5. 情绪/记忆

- NeedState、AffectState、Event Appraisal 保留；
- 知识检索使用当前查询/状态；
- 未做情绪影响知识检索的对照实验；
- 不能宣称情绪已改变知识判断。

## 6. 当前实际运行状态

- `autonomy.running=true`
- `qwen_calls=2`
- `step=577`
- `knowledge_uses` 有真实记录
- `knowledge_revisions` 为 0
- D:\Christus_Knowledge 为空
- 无真实视觉
- 未重跑历史测试/72 组实验

## 7. 尚未实现

- Qwen 对已注入知识仍回答“证据不足”，未正确使用；
- 关系类型仍是自然语言标签，未归一化为严格类型系统；
- `apply` 目标存在，但本次没有成功应用；
- 知识修正机制未被实际触发；
- 知识是否改变后续判断未证明；
- 社会/自我模型不足；
- 长期连续运行未验证。

## 8. 结论

已完成：

- 来源修正（user_reported 假设 vs model_prior 解释）；
- 按任务检索、限量和注入；
- 实际记录知识使用；
- apply 目标；
- 变更前 revision 机制。

未完成：

- 知识被正确应用；
- 新信息修正旧认识；
- 认知变化有证据。

当前仍是 **PARTIAL**。
