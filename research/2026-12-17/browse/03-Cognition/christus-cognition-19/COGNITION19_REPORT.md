# CHRISTUS-COGNITION-19 — 视觉对象、概念链接与经验整合

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：29264
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
语言模型：Qwen3.5-9B-Q4_K_M
视觉模型：Qwen3-VL-4B-Instruct-Q4_K_M + mmproj-Q8_0

## 1. 实际修改

### 视觉对象实例

`memory.py` 新增：

```text
visual_objects
visual_relations
visual_concept_links
```

字段包括：

- observation_id；
- object_instance_id；
- label；
- visible_attributes；
- source_image；
- provenance；
- uncertainty；
- status；
- memory_id。

关系字段包括：

- subject_label / predicate / object_label；
- relation_type；
- observation_id；
- provenance / evidence / uncertainty；
- applicability / status。

这些表与现有 `concepts` 分开：对象实例不是一般概念。

### 从已保存视觉结果导入

`ingest_visual_understanding()` 只读取 `last_vision_understanding`，不重新调用 VLM，
不重新采集图像。

实际导入：

```text
visual object ingest: objects=6, relations=4, links=1
```

对象候选全部为：

```text
provenance=model_inferred
status=candidate
uncertainty=0.6
```

### 概念形成候选

`GoalGenerator` 增加一个来自未链接视觉对象的 `visual_concept` 候选；
仍由 Subject 选择，不强制生成六个概念。

## 2. 六个视觉对象

本次图像 `obs_f718112f48` 保存了 6 个对象实例：

```text
人
床
书架
衣物
椅子
手机
```

每个实例均保存：

- object_instance_id；
- observation_id；
- 可见属性候选；
- source_image；
- provenance=model_inferred；
- uncertainty=0.6；
- status=candidate。

没有伪造 bounding box。

## 3. 已有概念链接

实际链接：

```text
link: vobj_6216... -> concept_c4c8...
concept: 人
link_type: observed_instance
provenance: model_inferred
uncertainty: 0.6
status: candidate
```

即：本次图像中的“人”实例与长期概念“人”建立候选链接。

另一条旧链接：

```text
vobj_dc650... -> 人
status=orphan_link
```

这是数据导入缺陷产生的孤立链接，已标记 `orphan_link`，不计入可靠链接。
原始行保留，未删除。

## 4. 是否产生新的正式概念

**是，一个。**

由视觉概念候选形成：

```text
name: 人
kind: abstract_concept
status: model_inferred
provenance: model_prior
uncertainty: 0.6
mastery: 0.15
attributes: 2
relations: 0
```

可用属性：

```text
生物特征：直立行走、双足运动、拥有复杂神经系统及感官系统。
行为特征：具备工具使用能力、抽象思维、情感表达及社会协作能力。
```

这是 Qwen 一般知识，不是对图像中具体个人的身份或敏感属性的验证。  
没有把该概念写成 `direct_observation`。

## 5. 四个空间关系

全部记录为观察实例关系：

```text
人 --坐在--> 椅子        spatial
人 --在--> 床下方        spatial
衣物 --挂在--> 床架      spatial
书架 --在--> 床下方      spatial
```

字段：

```text
relation_type=spatial
provenance=model_inferred
evidence=vision_model_response
uncertainty=0.6
applicability=single image; no bounding box
status=candidate
```

没有把这些关系升级为一般功能关系或因果关系。

## 6. 视觉证据与语言知识

严格区分：

```text
原始图像：direct_observation
视觉对象/关系：model_inferred
概念“人”的解释：model_prior
概念链接：model_inferred
```

视觉模型自报 uncertainty=0.0 没有被当作校准正确率；对象实例统一保留
0.6 不确定性。

## 7. 概念链接与记忆

- 对象实例存于 `visual_objects`；
- 空间关系存于 `visual_relations`；
- 概念链接存于 `visual_concept_links`；
- 原始图像与视觉响应文件保留；
- concept “人”进入现有 `concepts`；
- 没有创建第二套知识库。

## 8. C15 推论是否参与视觉

当前：

```text
last_inference_use = null
```

已有 3 条 inference，但视觉导入没有自然检索它们。  
没有人为制造使用记录。

## 9. 是否发生认知应用/修正

- 知识应用：本轮没有新的理论 apply；
- 经验修正：没有发生；`knowledge_revisions` 仍为 0；
- 视觉对象只形成候选与一个概念候选链接，没有修正旧概念；
- 没有足够新证据改变原有认识。

## 10. Subject 是否自主观察

没有。

- `vision.enabled=false`；
- 本轮使用已保存的 `obs_f718112f48`；
- 没有重新采集；
- 没有 Subject 自主开启摄像头；
- 观察由用户/API 触发。

## 11. 当前真实状态

```text
step=579
autonomy.running=true
qwen_calls=0（重启后计数）
vision.enabled=false
objects=6
relations=4
links=2（1 candidate + 1 orphan_link）
inferences=3
knowledge_revisions=0
```

## 12. 尚未实现

- 其余五个对象没有形成正式概念；
- 对象实例没有跨时间跟踪；
- 空间关系没有进入一般概念关系；
- 视觉概念“人”没有可靠 relations；
- 没有对象属性与视觉证据的逐条对照验证；
- 没有视觉经验修正；
- 没有 C15 推论在视觉中的自然使用；
- 没有 Subject 自主观察；
- 没有隐私授权 UI。

## 13. 结论

已完成：

```text
6 个视觉对象实例
4 个空间关系候选
1 个有效概念链接
1 个新的正式概念“人”
```

这些全部有来源和不确定性，且没有把视觉候选冒充事实。

尚未完成：

```text
对象概念全面形成
概念关系
跨时间视觉经验
知识应用
经验修正
```

当前是 **PARTIAL**：视觉已接地到长期概念体系的第一步，但还没有证明视觉经历改变未来认知。
