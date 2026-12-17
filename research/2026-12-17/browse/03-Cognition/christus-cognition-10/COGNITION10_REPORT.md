# CHRISTUS-COGNITION-10 — 自主学习启动与决策链

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：1976
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. 两条 WAIT 的真实原因

读取 `learning_decisions.jsonl` 和数据库决策记录后，候选并非为空。

WAIT 时的候选之一是：

```text
relations:concept_...
concept:...
coherence:internal
active:LEARN
active:RESPOND
```

但每一条都带有：

```text
exclusion: "attempted"
```

即：

- Subject 已经尝试过关系补全、概念解释、active goals、coherence；
- `attempted_learning_goals` 持久化后，这些候选全部被排除；
- 没有新的候选来源；
- 因此 `selected=null`、`reason=no_meaningful_goal`；
- 不是没有候选，而是 **候选全部被“已尝试”排除**。

另一个问题是：当时的一般知识候选虽然存在，但 score 只有约 0.158，接近阈值；
且其 `attempted` 状态使其无法再次入选。

## 2. 实际修复

### 用户提供的长期认知方向

在 `UnifiedSubjectState.self_state` 增加：

```text
long_term_directions = [
  "认识物理世界", "理解语言", "理解人类", "理解自己",
  "研究情绪", "研究社会化", "持续学习", "世界与语言共同演化"
]
long_term_direction_source = "user_reported"
```

这些是用户此前研究总纲提供的外部发展方向，不是 Christus 自己产生的欲望。
Subject 可以：

- 选择其中一个；
- 拒绝；
- 延后；
- 改变方向。

### GoalGenerator

新增 `direction:<方向>` 候选：

- kind=`general`；
- 由用户提供的发展方向形成；
- 说明来源 `user_reported`；
- 由既有评分/排除机制选择；
- 选中后走 `general_learn`；
- 不固定顺序、不强制主题。

### 决策记录

`learning_decisions` 表已实际记录：

- WAIT 决策；
- 选中目标的决策；
- 候选、score、exclusion；
- need/affect；
- chosen/reason；
- qwen_used；
- result/concept_ids。

接口：

```text
GET /api/autonomy/decisions
```

## 3. 实际发生的目标选择

本轮实际记录：

```text
reason = selected_by_subject_state
qwen_used = 1
chosen  = direction:世界与语言共同演化
```

这不是 Qwen 决定的；Qwen 只是被调用的认知资源。  
Subject 从候选集合中选择了用户提供的长期方向之一。

## 4. 实际 Qwen 调用与知识形成

发生了真实 Qwen 调用 1 次。

形成的新 concept：

```text
name: 世界与语言共同演化
kind: abstract_concept
status: model_inferred
provenance: model_prior
attributes(可用): 0
relations(可用): 0
```

Qwen 返回了定义、双向因果、历时性、范畴化重构等一般知识；  
但由于返回含 Markdown 标题/列表，属性全部进入 `pending_review`，没有作为
可靠 attribute 暴露；没有可靠 relation。

这仍是 **model_prior**，不是现实观察，也不是已验证事实。

## 5. 新知识如何进入长期记忆

- concept 写入 `concepts`；
- 原始 Qwen 回答保留在 summary；
- attributes 原始行保留，但 Markdown 污染项 status=`pending_review`；
- relations 没有可靠项，保持 0；
- provenance=`model_prior`；
- status=`model_inferred`；
- 参与后续 `GoalGenerator` 候选。

## 6. 当前真实运行状态

```text
step=574
autonomy.running=true
qwen_calls=1
```

当前有效概念：

```text
世界与语言共同演化
  可解释属性 0，关系 0

用户报告作为认知线索的适用条件
  可解释属性 1，关系 0，held 3

人类主观陈述作为认知线索的适用条件
  可解释属性 0，关系 0，held 3

识别用户反馈中的隐含信息
  skill，属性 3，关系 0
```

disputed 历史概念不计入有效知识。

决策记录已从 2 条 WAIT 增加到包含选中目标的完整记录。

## 7. 尚未实现

- 新 concept 没有可用属性/关系，不能算内化；
- Qwen 的 Markdown 格式仍导致属性被隔离；
- D:\Christus_Knowledge 为空；
- 没有真实视觉；
- 社会/自我模型样本不足；
- 未证明新 concept 改变后续判断；
- 长期连续运行未验证；
- 未重跑历史测试/72 组实验。

## 8. 结论

**WAIT 的真实原因不是没有候选，而是所有候选都被 `attempted` 排除。**

通过引入用户提供的长期认知方向，Subject 已实际选择了一个方向，调用 Qwen，
并形成一个 `model_prior/model_inferred` concept。

但新知识没有可用属性或关系，不能宣称世界模型已建立；当前仍是 **PARTIAL**。
