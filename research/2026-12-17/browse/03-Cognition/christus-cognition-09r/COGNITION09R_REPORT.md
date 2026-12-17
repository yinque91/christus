# CHRISTUS-COGNITION-09-R — 知识质量与决策追踪修复

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：26344
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
数据库：`christus_platform/state/unified_memory.db`
备份：`christus_platform/state/backup_unified_memory_cognition09r.db`

## 1. 三条低质量关系处理

已保留原始行，不删除；状态改为 `pending_review`：

```text
用户报告作为认知线索的适用条件
  relation="和"    to="情境下"                 pending_review
  relation="包含"  to="使用者的意图或目的"     pending_review
  relation="包含"  to="关系"                   pending_review
```

另外两条相似抽取也一并标记：

```text
人类主观陈述作为认知线索的适用条件
  relation="包含" to="对某事"                  pending_review
  relation="依赖" to="性"                      pending_review
  relation="依赖" to="于共享的语言规则和社会语境" pending_review
```

效果：

- API 对外可用 relations：这两项均为 0；
- `extraction_review.held_relations` 保留 3 条；
- 原始 source/uncertainty/evidence 保留；
- 不再作为可靠关系参与推理；
- 未来可重新审查，不删除历史。

## 2. 六条属性清理

原始 Qwen 回答保留在 concept summary 中；Markdown 标题、列表符号、
不完整句子被标记为 `pending_review`，没有删除。

迁移统计：

```text
attributes pending_review: 9
```

对外可用属性被过滤；例如：

```text
用户报告作为认知线索的适用条件
  DB 原始属性: 6
  对外可解释属性: 1
```

其余属性保留在 `concept_attributes`，但状态为 `pending_review`，不作为
可靠知识参与推理。

## 3. provenance / status

- provenance：来源，例如 `model_prior`、`qwen`、`document`；
- status：认识状态，例如 `model_inferred`、`disputed`、
  `document_reported`；
- `model_prior` 不自动升级为 verified；
- `model_inferred` 不自动升级为事实；
- 关系也有独立 status/source/uncertainty/evidence。

## 4. 决策记录

新增 `learning_decisions` 表：

```text
decision_id, ts, step, state_json, need_json, affect_json,
candidates_json, chosen_json, reason, qwen_used,
result_json, concept_ids_json
```

服务启动后已实际写入 2 条 WAIT 决策：

```text
reason=no_meaningful_goal
qwen_used=0
chosen={}
```

这些记录包含：

- 决策前 state/self_state；
- need_state；
- affect_state；
- 候选目标列表及 score/exclusion；
- 最终 chosen（本次 WAIT 为空）；
- 实际 reason；
- 是否调用 Qwen；
- 结果。

接口：

```text
GET /api/autonomy/decisions
```

仍然保留 `learning_decisions.jsonl` 的逐阶段 trace：
`ranking` / `dispatch` / `outcome`。

## 5. 当前真实状态

```text
step=574
autonomy.running=true
qwen_calls=1
```

当前知识（API 投影）：

```text
用户报告作为认知线索的适用条件
  kind=abstract_concept
  status=model_inferred
  provenance=model_prior? 实际行保留
  attributes(可用)=1
  relations(可用)=0
  held_relations=3

人类主观陈述作为认知线索的适用条件
  attributes(可用)=0
  relations(可用)=0
  held_relations=3

识别用户反馈中的隐含信息
  kind=skill
  status=model_inferred
  attributes(可用)=3
  relations=0
```

## 6. 版本与实际运行

- Git HEAD：`9dec815...`
- 工作区：有未提交修改；
- 正式进程 PID 26344 加载的是当前工作区代码；
- 数据库是 live `unified_memory.db`；
- 修改前已备份数据库；
- 不能仅凭 HEAD 相同宣称服务运行的是“最新代码”。

## 7. 尚未实现

- 可用关系仍为 0；当前没有可靠概念关系；
- 一般知识概念名称偏问题化，仍需后续修正；
- D:\Christus_Knowledge 为空；
- 没有真实视觉；
- 社会/自我模型样本不足；
- 决策记录目前只有 WAIT 样本，尚无“学习目标被选中并完成”的完整决策链；
- 长期连续运行未验证；
- 未重跑历史测试/72 组实验。

## 8. 结论

数据质量修复已完成：低质量关系和属性被隔离、保留、可审查；  
决策记录已实际落库；知识库没有被删除或覆盖。

但当前仍无可靠关系，也没有新的成功学习，不能宣称知识体系已经完善。
