# CHRISTUS-COGNITION-21 — 认知调用链审计与闭环修复

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：30080
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. COGNITION-20R 实际调用链

决策记录：

```text
step=580
goal=transfer:concept_bc9e19443453+concept_d6b3870e2b65
reason=two structured concepts offer a cross-concept transfer opportunity
qwen_used=1
```

执行链：

```text
Subject 选择
→ apply_knowledge()
→ knowledge_context()
→ visual_context()
→ inference_search()
→ Qwen
→ 回答保存
```

## 2. Qwen 原始请求/回答

- **原始请求未保存完整文本**：现有 `knowledge_uses.context_json` 保存的是知识上下文，
  不保存完整 prompt；不能补造。
- 原始回答部分保存于：
  - `knowledge_uses.inference`
  - `inferences inf_852348c6692c`
  - `last_application.reply`
- 回答实际只有 52 个字符：

```text
### 1. 使用的概念、属性与关系

在此理论推论中，我调用了以下来自已有知识的要素：

**概念 A
```

- llama-server 日志：

```text
prompt eval time = 2136.18 ms / 993 tokens
eval time = 3657.81 ms / 31 tokens
total time = 5793.99 ms / 1024 tokens
stop processing: n_tokens = 1023, truncated = 1
```

结论：**context 1024 被 prompt 占满，只生成 31 tokens，输出被截断。**

## 3. 书架与世界语言共同演化之间的理论联系

**不成立。**

因为 Qwen 输出在 52 字符处终止，只有“概念 A”开头：

- 没有解释书架提供了什么；
- 没有解释世界与语言提供了什么；
- 没有共同/不同条件；
- 没有推理步骤；
- 没有结论；
- 没有不确定性说明。

不能因为两个概念进入上下文，就宣称完成了理论迁移。

## 4. 各阶段真实状态

```text
retrieved: 是
injected: 是
referenced: 否
applied: 否
influenced: 否
revised: 否
```

`knowledge_uses` 记录为：

```text
stage=injected
```

不是 `referenced`/`applied`。

## 5. 视觉知识是否真正进入

是，但只是注入：

```text
last_visual_use = {
  query: "世界与语言共同演化|书架 ...",
  objects: ["vobj_722cd74fff1c"]
}
```

对象“书架”确实进入上下文。  
Qwen 没有在可用输出中引用它。

## 6. 推论是否真正参与

是，但只是注入：

```text
last_inference_use = {
  inference_ids: ["inf_0c9253844cbd"]
}
```

没有证据表明 Qwen 在截断输出中实际使用了它。

## 7. 新推论

**没有形成有效新推论。**

历史 `inf_852348c6692c` 只有 52 字符，已标记：

```text
status=incomplete
```

`last_application` 已修正为：

```text
status=unresolved_incomplete
audit_status=context_overflow_or_truncated_output
```

原始记录保留。

## 8. Subject 评价与状态吸收

旧代码在输出截断时仍把它记录成 `model_inferred` 应用结果，这是缺陷。

已修复：

- 少于 120 字符或没有“适用/结论/迁移/不确定”等结构 → `unresolved_incomplete`；
- 不写入新 inference；
- `knowledge_uses.stage=incomplete`；
- `last_application` 标记不完整。

## 9. 新认识是否影响未来目标

没有证据。

当前 `last_visual_use` / `last_inference_use` 是后续“书架”应用任务的注入记录，
不是 COGNITION-20R 书架任务产生的认知结果影响目标。

没有制造这种记录。

## 10. 情绪是否参与

没有新证据。

NeedState/AffectState/Appraisal 存在，但本轮没有可证明的情绪改变认知评价或选择。
不宣称因果作用。

## 11. 自主运行连续性

当前：

```text
step=580
autonomy.running=true
qwen_calls=0（重启后）
```

服务进程存在，决策记录存在；但没有小时/天级连续运行证据。
不能只凭 `running=true` 宣称持续自主学习。

## 12. 实际代码修改

- `session.py`
  - `general_learn()` 增加 `visual_context()` / `inference_search()`；
  - `apply_knowledge()` 增加视觉/推论上下文；
  - 压缩 apply prompt：概念 2、属性 3、关系 2、视觉 2、推论 1；
  - 增加不完整输出保护。
- `server.py`
  - 对已保存原文重解析 `床/书架`；
  - 启动时把 `inf_852...` 标为 incomplete；
  - 修正 `last_application.status`。
- `memory.py`
  - `mark_incomplete_inferences()`；
  - 已有视觉对象/关系/链接与 orphan 隔离。

## 13. 当前知识

```text
人     attrs=2, rels=0
床     attrs=4, rels=1
书架   attrs=4, rels=1
```

书架/床的 1 条关系是结构化 model_inferred 关系，不是视觉事实验证。

## 14. 尚未完成

- COGNITION-20R 的书架理论迁移不成立；
- 未重新执行同一任务；
- 没有由视觉+推论形成的新有效推论；
- 没有知识修正；
- 没有证据显示新认识改变未来目标；
- 没有情绪因果证据；
- 没有长期连续运行；
- 视觉关系仍停留在观察实例级。

## 15. 结论

COGNITION-20R 的实际任务**没有完成理论迁移**：

- 视觉对象和 inference 确实被检索/注入；
- 但 Qwen 因 1024 context 被 prompt 占满，只输出 31 tokens；
- 输出在“概念 A”处截断；
- 因此不能记录为 applied，更不能记录为 influenced/revised。

已修复截断检测、上下文压缩和状态标记；原始记录保留，不伪造后续成功。
