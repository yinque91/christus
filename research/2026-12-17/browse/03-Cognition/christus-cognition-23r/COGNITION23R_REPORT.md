# CHRISTUS-COGNITION-23R — 主体反思与经验连续性整改

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：29824
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. evidence gate 与 Subject appraisal

保留 `evaluate_inference()` 作为证据门控：

- 完整性；
- 来源；
- 直接观察/文档；
- uncertainty。

新增 `subject_appraise_inference()` 作为 Subject 评价：

- 读取 source concepts/attributes；
- 检查直接证据；
- 检查冲突记忆；
- 检查内容是否引用来源；
- 记录未知；
- 记录 review steps；
- 读取 NeedState/AffectState；
- 计算 `goal_relevance`；
- 形成 `next_question`；
- 不调用 Qwen，不是外部验证。

两者分开记录，避免把规则门控冒充完整反思。

## 2. inf_a8 的实际评价结果

```text
inference_id: inf_a8dcf37b38a3
decision: provisionally_accepted
acceptance: theory_only
evidence_level: model_inferred_only
source_concepts: ["书架"]
source_visual_objects: []
conflicts: 0
goal_relevance: 0.55
uncertainty: 0.6
```

未知项：

```text
没有可追溯的视觉对象来源
没有独立观察或文档证据
```

下一次问题：

```text
需要什么独立证据才能检验这条推论？
```

评价已写入：

- `inferences.subject_evaluation_json`
- `UnifiedState.last_evaluation`

## 3. 认识生命周期

```text
model_inferred
→ provisionally_accepted
```

同时保留：

```text
acceptance=theory_only
evidence_level=model_inferred_only
limitations
next_question
```

不升级为 verified。

## 4. 视觉来源追溯

历史 `inf_a8` 的：

```text
source_visual_objects = []
```

这是真实历史记录，未补造视觉来源。

未来 `apply_knowledge()` 会记录：

- `source_visual_objects`；
- `source_inferences`；
- 相关 concept IDs；
- task question；
- stage；
- knowledge_use。

当前历史 inf_a8 没有可追溯的视觉对象来源，这是明确限制。

## 5. 推论内部结构

`subject_appraise_inference()` 记录：

- source concepts；
- source attributes；
- referenced_sources；
- conflicts；
- unknowns；
- review_steps；
- need_snapshot；
- affect_snapshot；
- goal_relevance；
- limitations；
- next_question。

其中：

- `referenced_sources=["书架"]` 表示正文明确提到来源概念；
- 不等于真实世界证据；
- 不等于模型实际使用了视觉对象。

## 6. 是否影响未来目标

没有发生。

- `influenced_at = null`
- `influenced_by_goal = ""`
- 新的 `revisit:<inference_id>` 候选已存在；
- 但 Subject 尚未选择它。

所以不能记录为 influenced。

## 7. 经验修正

`knowledge_revisions=1`。

该记录是：

```text
world/language concept 的模型重写
reason=new model attempt; prior version retained
```

属于 `model_reformulation`，不是 evidence/experience-based revision。

## 8. 情绪

`subject_appraise_inference()` 读取了：

- NeedState deficits；
- AffectState（curiosity/fatigue 等）；
- 计算 goal_relevance。

这只是将当前内部状态纳入评价输入，**没有证明情绪因果改变了选择**。

没有修改情绪数值。

## 9. 自主运行

当前：

```text
step=582
autonomy.running=true
qwen_calls=0
```

最近无新 Qwen 调用，处于 WAIT；没有制造任务。  
没有长期连续运行证据。

## 10. 实际修改

- `memory.py`
  - `subject_appraise_inference()`；
  - `evaluate_inference()` 保留为 evidence gate；
  - `inferences` 增加 source_visual_objects/source_inferences/subject_evaluation/
    acceptance/limitations/next_question/influenced_at；
  - `mark_inference_influenced()`。
- `session.py`
  - apply 记录 source visual/inference IDs；
  - apply 后调用 Subject appraisal；
  - last_application 保存 evaluation。
- `autonomous.py`
  - 已评价的 inference 可形成 `revisit` 候选；
  - 选中后标记 influenced（但当前未选中）。
- `server.py`
  - 启动时执行 `subject_appraise_inference(inf_a8)`；
  - 保存 last_evaluation。

## 11. 当前真实状态

- 服务：`http://127.0.0.1:8765`
- PID：29824
- `step=582`
- `qwen_calls=0`
- `vision.enabled=false`
- inf_a8: provisionally_accepted / theory_only
- `influenced_at=null`
- `knowledge_revisions=1`（模型重写）
- `source_visual_objects=[]`

## 12. 尚未完成

- Subject appraisal 仍是确定性审查流程，不是开放反思；
- 视觉来源缺失无法追溯补造；
- 没有 influenced；
- 没有经验修正；
- 情绪因果作用未验证；
- 没有长期连续运行；
- 没有自主观察；
- revisit 候选未被选择。

## 13. 结论

已区分：

```text
evidence gate: 规则/证据门控
Subject appraisal: 来源、冲突、需求、情绪、目标价值的结构化评价
```

inf_a8 已被评价为：

```text
provisionally_accepted / theory_only / model_inferred_only
```

并保留 `next_question` 与限制。  
但它尚未影响未来目标，也没有发生经验修正。
