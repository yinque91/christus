# CHRISTUS-COGNITION-22 — 上下文修复与认知任务执行审计

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：35592
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. 1024 context 的真实原因

原因不是模型限制，也不是 API 请求临时设置。

`christus_platform/server.py` 在启动文本 engine 时使用：

```python
context=int(os.environ.get("CHRISTUS_QWEN_CONTEXT", "1024"))
```

`local-cognitive-language` 的 `max_tokens=256` 也挤压了生成预算。

COGNITION-21 的实际日志：

```text
prompt eval = 993 tokens
generation = 31 tokens
total = 1024 tokens
truncated = 1
```

即 prompt 占满 1024 context，模型只剩 31 tokens 输出。

## 2. 实际修改

`server.py`：

```text
CHRISTUS_QWEN_CONTEXT 默认 1024 -> 4096
LocalCognitiveLanguage max_tokens 256 -> 512
```

`engine.py`：

- 新增 `complete_meta()`；
- 返回 content、finish_reason、usage、context、generation_budget；
- `complete()` 仍保持原接口。

`session.py` / `memory.py`：

- `knowledge_uses` 增加：
  - prompt_text；
  - prompt_tokens；
  - generation_tokens；
  - context_size；
  - generation_budget；
  - finish_reason；
  - truncated；
  - parsed_json；
  - subject_evaluation。
- apply 使用 `complete_meta()`；
- 输出长度、`finish_reason=length`、生成 token 到预算都纳入 incomplete 判断；
- 原始 prompt 与 token 统计可写入现有 knowledge_uses，不新建日志系统。

## 3. 实际 context 与生成预算

llama-server 实际日志：

```text
n_ctx_slot = 4096
```

当前：

```text
context = 4096
language max_tokens = 512
apply max_tokens = 512
```

实际 GPU：

```text
total 8151 MiB
used  5421 MiB
free  2479 MiB
```

4096 context 已成功加载，未 OOM。

## 4. 实际成功任务

Subject 自然选择了新任务：

```text
step=581
topic=书架
application_type=theory_transfer
qwen_calls=2
```

llama-server 日志：

```text
prompt eval = 169 tokens
eval = 320 tokens
total = 489 tokens
truncated = 0
```

`last_application`：

```text
stage=referenced
status=model_inferred
reply=完整理论迁移分析
```

回答包含：

- 任务类型；
- 方法论声明；
- 使用的概念/属性/关系；
- 书架与储物柜的对比；
- 视觉表现；
- 空间位置；
- 不确定性和假设说明。

这次不是截断输出。

## 5. 原始 prompt 保存状态

历史 `knowledge_uses` 的 `prompt_text` 为空，因为那些记录发生在字段加入之前。

新代码会保存：

- 完整 apply prompt；
- prompt/generation tokens；
- context size；
- generation budget；
- finish_reason；
- truncated；
- 模型回答。

但本轮自然成功任务发生在字段加入之前，因此它的 `prompt_text` 仍为空。  
不能声称该任务的完整 prompt 已保存。

## 6. 视觉知识是否被引用

- 视觉对象“书架”存在于历史观察；
- `visual_context()` 能按主题匹配；
- `last_visual_use` 在后续任务中记录过书架/椅子对象；
- 本轮书架任务的 Qwen 输出没有明确说“我使用了某张图像”；
- 因此只能确认视觉知识路径存在，不能确认本轮书架回答实际引用了图像证据。

## 7. 推论是否被引用

已有 6 条 inference。

`last_inference_use` 记录过相关 inference，但本轮书架回答的文本没有明确引用其中的具体推论。

不能把上下文注入当成 referenced/applied。

## 8. 是否形成有效新推论

是，`inf_a8dcf37b38a3`：

```text
originating_task=apply:书架
status=model_inferred
```

它是完整的理论迁移，不是视觉事实验证。  
但 Subject 尚未对其做独立评价；当前只是 `accepted_as_model_inferred`。

## 9. 输出截断保护

- 历史 52 字符 shelf 输出已标记 `incomplete`；
- `inf_852348c6692c` status=`incomplete`；
- `last_application` 历史状态已修正为 `unresolved_incomplete`；
- 新 apply 使用 finish_reason/token 预算判断；
- 完整输出正常保存。

## 10. 认识修正

`knowledge_revisions=1`。

该 revision 记录的是“世界与语言共同演化”的一次模型重写：

```text
reason = new model attempt; prior version retained
source = model_prior
```

这不是现实证据导致的修正，也没有把旧认识删除。  
不能把它称为“经验修正”。

## 11. 是否影响未来目标

没有证据。

书架任务完成后，当前没有观察到：

- 新目标由该认识直接产生；
- 旧目标被重新评价；
- 未来选择因该认识改变。

不能仅凭 `last_application` 宣称 influenced。

## 12. 自主运行连续性

当前：

```text
step=581
autonomy.running=true
qwen_calls=2
```

最近有实际决策与完整 apply；但 35 秒观察内没有新的 step，随后处于 WAIT。
没有小时/天级连续性证据。

## 13. 当前真实状态

```text
context=4096
generation budget=512
GPU used=5421 MiB, free=2479 MiB
vision.enabled=false
last_application=书架, stage=referenced
knowledge_revisions=1
inferences=6
```

## 14. 尚未完成

- 历史任务 prompt 未保存；
- 视觉证据是否实际进入书架推理未证明；
- inference 是否实际被引用未证明；
- Subject 对 `inf_a8...` 未做独立评价；
- 没有证据显示新认识影响未来目标；
- 没有真实经验修正；
- 没有长期连续运行；
- 没有 Subject 自主观察；
- 情绪因果作用未验证。

## 15. 结论

1024 的真实根因是启动配置，不是模型限制。

已将 context 提升到 4096、生成预算提升到 512，并验证了一次自然任务完整输出：

```text
prompt=169 tokens
generation=320 tokens
truncated=0
```

但“视觉知识实际引用”“推论实际引用”“Subject 评价”“未来影响”仍未完成证据闭环。
