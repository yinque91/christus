# CHRISTUS-COGNITION-11 — 知识结构化修复报告

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：26484
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. 知识提取失败的真实原因

不是 Qwen 没有给出内容，而是提取链有三个具体问题：

1. **Markdown 被当成属性**
   Qwen 原文包含：
   - `**主题：...**`
   - `**定义**`
   - `**主要属性**`
   - 编号/星号列表

   旧提取器按行粗切，标题和列表符号进入 attributes，随后质量规则把
   Markdown 全部标为 `pending_review`，导致可用属性变成 0。

2. **属性投影被错误清空**
   `knowledge_review.review_general()` 对非特定 TOPIC 的 model_prior
   concept，把所有属性默认设为 `hold`，然后 `attributes=[]`。  
   数据库已有结构化属性，但 API 投影看不到。

3. **关系使用简单正则**
   旧规则从“影响”等词直接生成关系，无法区分定义句和真正的概念关系，
   生成过 `和 → 情境下`、`包含 → 关系` 等低质量关系。

另外，concept summary 在写入时会截断到 2000 字符；本次原文约 561 字符，
未受 2000 截断影响，但末尾本身不完整。

## 2. 实际修改

### 新增结构解析器

`christus_hybrid_local/knowledge_extract.py`：

- 去除代码围栏、Markdown 标记；
- 识别章节：定义、主要属性、关系、条件、例子、反例、不确定性；
- 标题、列表符号不作为属性；
- 属性要求独立语义；
- 关系要求明确的“属于...关系”等结构，保留 source_span。

### 数据库结构

`concept_attributes` 增加：

```text
attribute_name, description, provenance, uncertainty, evidence, source_span
```

`concept_relations` 增加：

```text
direction, conditions
```

原有 source/uncertainty/evidence/status 保留。

### 重新解析已有概念

`memory.reparse_concept("世界与语言共同演化")`：

- 只使用已保存的 Qwen 原文；
- 不重新调用 Qwen；
- 保留原始记录；
- 旧 Markdown 属性标为 `pending_review`；
- 写入新结构化属性；
- 写入结构化关系；
- metadata 记录 `parser_version=2`、定义和抽取统计。

### 投影修复

`knowledge_review.py` 对非特定 TOPIC 的结构化属性允许 `candidate`；
只有无结构证据的旧关系继续 `held`。

## 3. 修复结果

实际执行日志：

```text
knowledge reparse: {'concept': 1, 'attributes': 4, 'relations': 2}
```

### 世界与语言共同演化

```text
kind: abstract_concept
status: model_inferred
provenance: model_prior
uncertainty: 0.6
mastery: 0.15
attributes: 4
relations: 2
```

有效属性：

```text
双向因果性：不存在绝对的“世界决定语言”或“语言决定世界”的单向路径，
            两者互为因果，形成闭环反馈。

历时性：该过程发生在漫长的时间尺度上，是跨代际的累积效应，
        而非个体瞬间的心理活动。

范畴化重构：语言通过创造特定的词汇和语法范畴，将连续的世界离散化，
            这种离散化成为后续认知操作的基础。

适应性：演化方向往往指向提高群体在特定环境下的生存效率、
        信息传递精度或社会协作能力。
```

每条属性保留：

- attribute_name
- description
- status=model_inferred
- confidence=0.4
- provenance=model_prior
- uncertainty=0.6
- evidence/source_span

有效关系：

```text
世界与语言共同演化 --理论支撑与争议--> 语言相对论（Sapir-Whorf 假说）
世界与语言共同演化 --机制基础--> 具身认知（Embodied Cognition）
```

每条关系保留：

- relation_type
- to_concept
- direction=subject->object
- conditions
- status=model_inferred
- source=model_prior
- uncertainty=0.6
- evidence/source_span

这些是 **model_prior 结构**，不是 verified fact。

## 4. 低质量数据仍保留

COGNITION-09-R 的隔离未撤销：

- `和 → 情境下` 等关系仍 `pending_review`；
- Markdown 旧属性仍 `pending_review`；
- 不删除历史；
- 新结构化属性与旧行并存。

## 5. 当前真实运行状态

```text
step=575
autonomy.running=true
qwen_calls=0
```

本轮未调用 Qwen；只是用已有原文重新解析，符合“不重复调用 Qwen”要求。

当前概念（API 投影）：

```text
世界与语言共同演化
  attrs=4, rels=2

用户报告作为认知线索的适用条件
  attrs=1, rels=0, held=3

人类主观陈述作为认知线索的适用条件
  attrs=0, rels=0, held=3

识别用户反馈中的隐含信息
  skill, attrs=3, rels=0
```

## 6. 知识如何进入长期记忆

- concept 行保留原始 summary；
- 结构化属性写入 `concept_attributes`；
- 结构化关系写入 `concept_relations`；
- 每条有 source_span/evidence；
- semantic memory 仍有 concept summary；
- 后续可通过 `/api/unified-knowledge` 检索。

## 7. 后续如何使用

现有 Subject 已可通过：

- `memory.concept(name)` 读取 attributes/relations；
- `GoalGenerator` 将其作为候选；
- `internal_turn` 注入已有认识；
- `general_learn` 继续扩展。

但**尚未观察到**该 concept 改变后续判断或对话的实际证据。  
知识“可检索”成立；“已被使用”尚未证明。

## 8. 尚未实现

- 关系的适用条件/反例仍有限；
- Qwen 原回答末尾本身不完整；
- D:\Christus_Knowledge 为空；
- 无真实视觉；
- 无稳定社会/自我模型；
- 未做长期运行验证；
- 未重跑历史测试/72 组实验。

## 9. 结论

结构化失败的真实原因是 Markdown 标题/列表被当属性、属性投影被清空、
关系用简单正则生成。

已修复解析器，并用保存的原文重新解析：

- 4 条结构化属性；
- 2 条结构化关系；
- 全部保留 model_prior/model_inferred、不确定性与 evidence/source_span；
- 未重新调用 Qwen，未删除历史。

知识结构可检索；是否真正参与未来认知，仍未被实际观察。
