# CHRISTUS-COGNITION-23 — Subject 评价与认识生命周期

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：23376
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. inf_a8dcf37b38a3 的真实内容

数据库记录：

```text
originating_task: apply:书架
status: provisionally_accepted
provenance: model_inferred
uncertainty: 0.6
target_question: 使用已有概念“书架”及其属性和关系，分析一个新的问题
```

完整回答存在，包含：

- 理论迁移声明；
- 使用的概念/属性/关系；
- 书架与储物柜/收纳箱的对比；
- 结构、材质、视觉表现；
- 空间位置；
- 方法论声明：这是 theory_transfer，不是现实观察验证。

`source_concepts`：

```text
["书架"]
```

`source_visual_objects`：

```text
[]
```

即：该 inference 的数据库记录没有保存视觉对象 ID；后续记录才会保存。
不能补造它曾使用视觉对象。

`source_attributes` 包含书架的结构、材质、视觉表现、形态等属性。

## 2. Subject 评价机制

新增 `memory.evaluate_inference(inference_id)`，不调用 Qwen：

检查：

- inference status/content 是否完整；
- source concept 的 provenance；
- 是否存在 direct_observation/document 来源；
- uncertainty；
- 是否只能作为 model_inferred 理论。

规则：

```text
incomplete / <120 字 -> unresolved
只有 model_prior/model_inferred -> provisionally_accepted
有直接/文档来源 -> provisionally_accepted + partially_supported
```

不会自动升级为 verified。

## 3. 实际评价结果

启动日志：

```text
subject evaluation inf_a8:
{
 "decision": "provisionally_accepted",
 "acceptance": "theory_only",
 "evidence_level": "model_inferred_only",
 "source_concepts": ["书架"],
 "source_visual_objects": [],
 "limitations": "no direct observation or document evidence; model-generated theory inference only",
 "uncertainty": 0.6
}
```

`UnifiedState.last_evaluation` 已保存同一结果。

## 4. 认识状态变化

`inf_a8dcf37b38a3`：

```text
model_inferred -> provisionally_accepted
```

并记录：

```text
acceptance=theory_only
evidence_level=model_inferred_only
limitations=no direct observation/document evidence
```

这不是 verified。

历史 `inf_852...`：

```text
status=incomplete
```

保持 unresolved。

## 5. 长期记忆

inference 仍在现有 `inferences` 表：

```text
concept_id 关联：书架
source_concepts: ["书架"]
source_attributes: 书架结构/材质/视觉表现等
source_visual_objects: []
status: provisionally_accepted
```

没有创建新的长期知识库。

## 6. 未来目标选择

当前没有证据显示 `inf_a8...` 已影响未来目标选择。

`last_evaluation` 只是评价记录；没有记录：

- 新目标由该评价产生；
- 旧目标被改变；
- `influenced` 阶段。

不能仅凭评价存在宣称 influenced。

## 7. 经验修正

`knowledge_revisions=1`，但内容是：

```text
world/language concept 的模型重写
reason=new model attempt; prior version retained
```

这是 model_reformulation，不是 evidence_based_revision 或 experience_based_revision。

没有真实新证据导致旧认识改变。

## 8. 情绪

没有新证据证明情绪参与这次评价。

`evaluate_inference()` 使用来源、证据、不确定性规则，不使用 AffectState 数值决定事实真假。
这不是情绪因果影响，只是评价机制。

## 9. 自主运行

当前：

```text
step=581
autonomy.running=true
qwen_calls=1
```

最近实际任务已完整执行；但之后没有持续新决策记录。
不能宣称长期连续自主运行。

## 10. 代码修改

- `memory.py`
  - `inferences` 增加 subject_evaluation/evaluated_at/acceptance/limitations/
    source_visual_objects/source_inferences；
  - `evaluate_inference()`；
  - 生命周期状态。
- `session.py`
  - apply 记录 source visual objects/source inferences；
  - apply 后调用 `evaluate_inference()`；
  - `last_application` 保存 evaluation。
- `server.py`
  - 启动时把 inf_a8 重新评价；
  - 保存 `UnifiedState.last_evaluation`。

## 11. 尚未实现

- Subject 评价仍是规则化，不是开放反思；
- 未根据评价修改概念或旧推论；
- 未发生 evidence-based/experience-based revision；
- 没有 influenced 证据；
- 情绪未实际参与；
- 没有长期连续运行；
- 视觉关系仍 observation-level；
- 不是所有推理都能正确引用视觉来源。

## 12. 结论

`inf_a8...` 已被 Subject 评价为：

```text
provisionally_accepted / theory_only / model_inferred_only
```

这是认识状态的实际变化，并保留了限制。

但没有变成 verified，没有影响未来目标，也没有经验修正。
