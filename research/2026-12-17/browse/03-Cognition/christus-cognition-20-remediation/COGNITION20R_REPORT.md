# CHRISTUS-COGNITION-20-REMEDIATION — 实际整改报告

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：30060
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. 实际根因

### visual_context 为什么一直是 null

`internal_turn()` 已有视觉检索路径，但最近的自主学习主要走：

```text
general_learn()
apply_knowledge()
```

这两个函数没有调用 `memory.visual_context()`。

因此：

- visual_context 代码存在；
- 但相关认知任务从未经过它；
- last_visual_use 一直为 null。

不是没有匹配、不是数据丢失，而是**调用链缺失**。

### inference 为什么一直是 null

同理，`general_learn()` 与 `apply_knowledge()` 没有调用
`memory.inference_search()`；只有 `internal_turn()` 有该路径。

已有 3 条 inference，但相关任务没有经过检索函数。

### 床/书架为什么没有属性

它们的 Qwen 原始回答包含 Markdown 标题/列表，落入
`concept_attributes` 时被质量规则过滤为 pending_review；
而启动时只对“人”和“世界与语言共同演化”执行了 `reparse_concept()`。

不是 Qwen 没给出内容，而是没有对这两个概念执行结构化重解析。

## 2. 实际修改

### session.py

`general_learn()` 新增：

- `knowledge_context(topic, 2)`；
- `visual_context(topic + question, 3)`；
- `inference_search(topic + question, 2)`；
- 相关视觉/推论写入 Qwen 上下文（明确标注 model_inferred）；
- 命中时写 `last_visual_use` / `last_inference_use`。

`apply_knowledge()` 同样加入：

- 相关视觉对象/空间关系；
- 相关 inference；
- 写实际使用记录。

### server.py

启动时对：

```text
世界与语言共同演化
人
床
书架
```

执行已有原始回答的结构化 `reparse_concept()`，不重新调用 Qwen。

### memory.py

已有：

- `visual_context()`；
- `visual_objects` / `visual_relations` / `visual_concept_links`；
- `inference_search()`；
- `link_visual_concept()`；
- orphan link 隔离。

## 3. 实际数据修复

启动日志：

```text
visual concept reparse 床: {'concept': 1, 'attributes': 4, 'relations': 1}
visual concept reparse 书架: {'concept': 1, 'attributes': 4, 'relations': 1}
```

当前：

```text
人     attrs=2, rels=0
床     attrs=4, rels=1
书架   attrs=4, rels=1
```

这些属性/关系来自已保存的 Qwen 原文，不重新调用模型。  
仍为 model_prior/model_inferred，不是视觉验证事实。

## 4. 视觉知识实际被使用

本轮实际记录：

```text
last_visual_use = {
  query: "世界与语言共同演化|书架 ...",
  objects: ["vobj_722cd74fff1c"]
}
```

对应对象：

```text
书架
```

说明在 Subject 选择的跨概念应用任务中，视觉对象“书架”被检索并注入。

这是 **实际使用记录**，不是人为制造。

## 5. 已有推论实际被使用

本轮实际记录：

```text
last_inference_use = {
  query: "世界与语言共同演化|书架 ...",
  inference_ids: ["inf_0c9253844cbd"]
}
```

使用的是已有的跨概念推论：

```text
世界与语言共同演化 + 理解自己
```

它被带入了新的“世界与语言共同演化 + 书架”任务。

## 6. 实际应用任务

本轮发生：

```text
Subject 选择跨概念迁移
topic = 世界与语言共同演化|书架
application_type = theory_transfer
qwen_calls = 2
```

该任务同时涉及：

- 已有概念；
- 视觉对象“书架”；
- 已有推论 inf_0c...；
- Qwen 理论应用。

这是第一次有记录显示视觉知识与已有 inference 同时参与了实际认知任务。

## 7. 当前概念关系

当前 visual links：

```text
人     -> candidate
床     -> candidate
书架   -> candidate
历史 orphan_link -> orphan_link
```

有效链接 3 条，孤立链接 1 条，历史保留。

空间关系仍为：

```text
4 条，全部 observation-level spatial candidate
```

没有升级为一般概念关系。

## 8. 情绪/记忆

- NeedState、AffectState、Event Appraisal 继续存在；
- 没有重新开发情绪模块；
- 本轮没有对照实验证明情绪改变目标选择；
- 不能宣称情绪已因果影响视觉认知。

## 9. 自主运行真实性

当前：

```text
step=581
autonomy.running=true
qwen_calls=2
```

本轮 step 从 579 到 581，且有实际决策记录与实际视觉/推论使用；
不是只读布尔值。

但长期连续性仍未验证。

## 10. 尚未实现

- 视觉关系未进入一般概念关系；
- 衣物、椅子、手机仍无正式概念；
- 没有经验修正；
- knowledge_revisions=0；
- 没有连续观察/对象跟踪；
- 没有 Subject 自主摄像头观察；
- 没有隐私授权 UI；
- 情绪对认知的因果作用未验证。

## 11. 结论

实际根因是：

1. `general_learn` / `apply_knowledge` 缺失 visual_context 调用；
2. 同样缺失 inference_search；
3. 床/书架没有执行已有原文的结构化重解析。

修复后：

- 床/书架获得 4 条结构化属性、1 条结构化关系；
- 视觉对象“书架”实际进入应用任务；
- 已有 inference `inf_0c...` 实际参与同一任务；
- 真实记录为 `last_visual_use` 与 `last_inference_use`。

这证明视觉知识和已有推论已经至少一次进入实际认知调用链。
仍未证明它们改变了最终判断或导致知识修正。
