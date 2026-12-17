# CHRISTUS-COGNITION-20 — 视觉知识主体化与概念审计

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：23128
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
语言模型：Qwen3.5-9B-Q4_K_M
视觉模型：Qwen3-VL-4B-Instruct-Q4_K_M + mmproj-Q8_0

## 1. 概念 ID 审计

当前视觉对象对应的正式概念：

```text
人      concept_c4c8abf75ba2
床      concept_b811df212bcb
书架    concept_d6b3870e2b65
```

`人` 只有一个同名 concept（没有重复的 `name='人'`）。

视觉对象有 6 个：

```text
vobj_6216... 人
vobj_fa0f... 床
vobj_722c... 书架
vobj_d9f5... 衣物
vobj_5d62... 椅子
vobj_d164... 手机
```

当前链接：

```text
vobj_6216 -> concept_c4c8...   candidate
vobj_fa0f -> concept_b811...   candidate
vobj_722c -> concept_d6b3...   candidate
vobj_dc65 -> concept_c4c8...   orphan_link  （历史错误，保留）
```

三个对象尚未建立概念链接：

```text
衣物、椅子、手机
```

## 2. orphan_link 的根因

旧版 `ingest_visual_understanding()`：

1. 每次导入都生成新的 `object_id`；
2. 用 `INSERT OR IGNORE` 写对象；
3. 若对象已存在，插入被忽略；
4. 但链接仍然使用**新生成的、不存在的 object_id**。

因此产生 orphan_link。

修复：

- 先按 `(observation_id, label)` 查询已有对象；
- 存在则复用原 `object_instance_id`；
- 只有真正新对象才生成新 ID；
- 历史 orphan_link 不删除，状态改为 `orphan_link`；
- 启动时自动隔离新的孤立链接。

## 3. 实际修改

- `memory.py`
  - `visual_objects` / `visual_relations` / `visual_concept_links`；
  - `ingest_visual_understanding()`；
  - `visual_context(query)`；
  - `link_visual_concept()`；
  - `quarantine_orphan_visual_links()`。
- `session.py`
  - 内部认知按查询检索视觉对象/关系；
  - 注入为 `model_inferred` 候选；
  - 记录 `last_visual_use`。
- `autonomous.py`
  - 未链接视觉对象可形成 `visual_concept` 候选；
  - 仍是 Subject 评分/选择；
  - 选择后通过 `general_learn` 形成概念并写入链接。

## 4. 对象实例与一般概念

对象实例仍保持：

```text
provenance=model_inferred
status=candidate
uncertainty=0.6
```

一般概念：

```text
人     status=model_inferred, provenance=model_prior, attrs=2
床     status=model_inferred, provenance=model_prior, attrs=0（可用）
书架   status=model_inferred, provenance=model_prior, attrs=0（可用）
```

概念形成不是导入程序直接创建，而是 Subject 选择 `visual_concept` 目标后，
通过 Qwen 一般知识路径形成。

`人` 的属性和 `床/书架` 的空属性差异，反映 Qwen 回答格式和现有结构化过滤；
没有把它们冒充视觉事实。

## 5. 四条空间关系

全部仍是观察实例关系：

```text
人 --坐在--> 椅子      spatial
人 --在--> 床下方      spatial
衣物 --挂在--> 床架    spatial
书架 --在--> 床下方    spatial
```

来源：

```text
model_inferred
evidence=vision_model_response
uncertainty=0.6
applicability=single image; no bounding box
status=candidate
```

没有自动升级为一般关系：

```text
椅子通常供人坐
衣物通常挂在床架
```

这些需要进一步语言知识/证据，当前没有写入。

## 6. 视觉属性参与理解

- 对象实例保存 visible_attributes；
- 概念形成问题中包含这些属性；
- 概念属性来自 Qwen 一般知识，不是从图像自动验证；
- `人` 的可用属性是 model_prior，不是对图中具体人的身份验证；
- 其他对象的属性仍需后续结构化。

## 7. 视觉知识检索

新增 `memory.visual_context(query)`：

- 按 label/visible_attributes 匹配；
- 只返回相关对象与关系；
- 不无条件注入整个视觉库。

当前：

```text
last_visual_use = null
```

说明视觉检索路径存在，但本轮自然认知没有实际触发它。  
没有制造使用记录。

## 8. 推论使用

当前：

```text
inferences=3
last_inference_use=null
```

视觉任务没有自然检索 C15 推论；没有伪造 inference_use。

## 9. 知识应用与修正

- 新的理论 apply：本轮未见；
- 视觉对象概念化：已发生 3 个（人、床、书架）；
- 概念关系：仍为 0；
- `knowledge_revisions`：0；
- 没有视觉经验修正；
- 没有把一次模型输出当作旧知识错误。

## 10. Subject 自主性

决策记录显示 Subject 曾自然选择：

```text
visual_concept:vobj_6216...  (人)
visual_concept:vobj_fa0f...  (床)
```

这些不是导入程序直接创建概念；是 Subject 选择后调用 Qwen 形成。

但本轮观察本身仍由用户/API 触发，`vision.enabled=false`，不是 Subject 自主拍摄。

## 11. 当前真实状态

```text
step=579
autonomy.running=true
qwen_calls=1（重启后）
vision.enabled=false
objects=6
relations=4
links=3 valid candidate + 1 orphan_link
concepts: 人、床、书架
last_visual_use=null
last_inference_use=null
knowledge_revisions=0
```

## 12. 尚未实现

- 衣物、椅子、手机未形成概念；
- 概念“人/床/书架”没有可靠 relations；
- 视觉属性和概念属性尚未逐条对照；
- 视觉知识没有被后续自然任务实际检索；
- 推论未参与视觉认知；
- 没有真实经验修正；
- 没有连续观察/对象跟踪；
- 没有 Subject 自主观察；
- 没有隐私授权 UI。

## 13. 结论

已修复对象实例与概念链接的数据完整性：

- 6 个实例；
- 4 条观察级空间关系；
- 3 条有效 candidate 链接；
- 1 条历史 orphan_link 已隔离；
- 3 个正式概念由 Subject 选择后形成。

但“视觉知识被后续自然检索/使用”“经验修正”“自主观察”仍未发生，不能宣称视觉知识已经成为持续认知的一部分。
