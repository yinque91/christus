# CHRISTUS-COGNITION-09 — 一般知识学习实际执行报告

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：8952
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. 真正阻塞 general_learn 的原因

实际执行记录显示：

```text
autonomy step failed:
OperationalError: 10 values for 11 columns
```

`memory.upsert_concept()` 在加入 `kind` 字段后，INSERT 写了 11 列，
但只有 10 个 `?` 占位符。

因此：

1. `general_learn()` 拿到 Qwen 回答；
2. 调用 `upsert_concept()` 写 concept 时抛 SQL 错误；
3. autonomy step 失败；
4. 下一次循环回退到旧的 relation/gap 路径；
5. Qwen 继续被问“具体关系”，返回证据不足。

这不是 GoalSelector 单独的问题，也不是 Qwen 不回答一般知识。

修复：`VALUES(?,?,?,?,?,?,?,?,?,?,?)`。

## 2. 修复后的实际执行

修复后，`general_learn()` 真正执行并完成：

- Qwen 返回一般知识解释；
- 写入 concept；
- 写入 attributes；
- 写入 relations（extraction 结果，需谨慎看待）；
- provenance=`model_prior`；
- status=`model_inferred`；
- 记录在 self_state.history：`action=general_learn`。

新 concept：

```text
name: 用户报告作为认知线索的适用条件
kind: abstract_concept
status: model_inferred
provenance: model_prior
uncertainty: 0.6
mastery: 0.15
attributes: 6
relations: 3
```

它不是 verified fact，也不是现实观察。

## 3. 关系质量问题

新 concept 的 3 条 relation 来自自动正则抽取，其中包含：

```text
relation="和", to="情境下"
relation="包含", to="使用者的意图或目的"
relation="包含", to="关系"
```

这些关系的目标过于泛化，不能当作可靠世界知识。

已修改后续抽取规则：

- 不再把“与/和”当作关系类型；
- 只保留影响/导致/依赖/属于/包含/用于等明确动词；
- 关系仍标 `model_inferred`，不升级为事实。

现有 3 条历史抽取结果保留，但在报告中不视为已验证关系。

## 4. 当前真实状态

```text
step=570
autonomy.running=true
qwen_calls=1
```

当前 concepts：

```text
用户报告作为认知线索的适用条件
  kind=abstract_concept
  status=model_inferred
  provenance=model_prior
  attributes=6
  relations=3（自动抽取，质量不足）

识别用户反馈中的隐含信息
  kind=skill
  status=model_inferred
  attributes=3
  relations=0

你好。请用一句话说明你现在能确定什么、不能确定什么。
  status=disputed
```

## 5. 一般知识如何进入长期记忆

`session.general_learn()`：

1. 明确告诉 Qwen 这是一般知识学习；
2. 提供 topic + question；
3. Qwen 使用预训练知识；
4. 提取定义/属性/关系/条件；
5. `upsert_concept` 写入 concepts、concept_attributes、concept_relations；
6. concept summary 写入 semantic memory；
7. provenance=`model_prior`，status=`model_inferred`；
8. 不标记 verified。

## 6. 当前知识缺口/后续

- 新 concept 的 relations 质量不足，不能作为可靠关系；
- 其 attributes 有 6 条，但部分来自 Markdown 文本，仍需清洗；
- D:\Christus_Knowledge 仍为空，没有外部文档证据；
- 没有真实视觉；
- 没有稳定社会化自我模型；
- 需要后续以更严格的 relation 抽取和外部证据修正。

## 7. 代码修改

- `memory.py`：修复 concept INSERT 占位符；`kind` 字段；关系来源字段。
- `session.py`：`general_learn()`；一般知识 prompt；关系抽取过滤；已有 concept 注入。
- `autonomous.py`：general 目标分发；候选问题；attempted/pending 持久化。
- `server.py`：概念 kind 迁移、状态恢复、知识摄取。

## 8. 结论

**general_learn 已实际执行，并创建了一个 model_prior concept。**  
之前一直进入旧关系路径的根因是 concept INSERT 的 10/11 列 SQL 错误，
不是 Qwen 或 GoalSelector 单独造成。

但新 concept 的关系抽取质量不足，不能宣称已形成可靠世界关系；
也没有外部证据或真实观察。当前仍是 **PARTIAL**。
