# CHRISTUS-COGNITION-13 — 知识应用与三种认知任务

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：12160
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers

## 1. apply 路径修复

新增 `session.apply_knowledge(topic, question)`：

```text
Subject 选择 apply goal
→ memory.knowledge_context(topic, 3)
→ 取 concept 的属性/关系/来源/不确定性/条件
→ 构造“理论应用”提示
→ Qwen complete
→ 判断是否引用知识（referenced/injected）
→ knowledge_uses 记录 stage
→ self_state.last_application
```

`autonomous.step()` 现在按 goal.kind 分流：

```text
general  → general_learn（理论解释）
apply    → apply_knowledge（理论应用）
其他     → internal_turn
```

事实验证单独保留：

```text
verify_claim() → unresolved_no_external_evidence
```

没有可靠外部证据时，不会让 Qwen 冒充验证。

## 2. 三种任务

### A. 理论解释

`general_learn()`：

- 使用 Qwen 预训练知识；
- 不要求某个具体事件的外部证据；
- 保存 provenance=model_prior；
- status=model_inferred；
- 不是 verified。

### B. 理论应用

`apply_knowledge()`：

- 检索已有 concept/属性/关系；
- 要求 Qwen 说明：
  - 使用了哪些概念/属性/关系；
  - 是否适用当前问题；
  - 推理依据；
  - 结论与不确定性；
  - 其他解释；
- 不宣布事实验证；
- 记录 stage=`referenced` 或 `injected`。

### C. 事实验证

`verify_claim()`：

- 需要外部可靠证据；
- 当前没有外部证据 → 返回 unresolved；
- Qwen 预训练知识不当作验证证据。

## 3. 当前实际运行

```text
step=576
autonomy.running=true
qwen_calls=1
```

本轮实际选择的是用户长期方向：

```text
理解自己
```

它走的是理论解释/一般知识路径，形成了新 concept：

```text
理解自己
  provenance=model_prior
  status=model_inferred
  attributes=5
  relations=0
```

Qwen 返回了自我认知的定义、属性等一般知识；不是现实观察。

## 4. apply 是否实际发生

**没有。**

当前：

```text
self_state.last_application = null
```

本轮没有观察到 apply 目标被选中并成功执行。

`apply` 目标代码路径已存在，但 Subject 本轮选择了“理解自己”的一般知识目标。
没有伪造 apply 记录。

## 5. 已有概念

```text
世界与语言共同演化
  provenance=user_reported
  status=model_inferred
  attributes=4
  relations=3

理解自己
  provenance=model_prior
  attributes=5
  relations=0

理解人类
  provenance=model_prior
  attributes=0
  relations=0

识别用户反馈中的隐含信息
  provenance=qwen
  attributes=3
  relations=0
```

`世界与语言共同演化` 的来源修正为 user_reported；其属性和关系是
model_prior，不是 verified。

## 6. 知识使用记录

C12 已有一次 knowledge use：

```text
query=世界与语言共同演化
stage=injected
```

本轮没有新的 apply，因此没有新的 `stage=referenced` 记录。

知识阶段必须区分：

```text
存在 → 检索 → 注入 → 引用 → 应用 → 修正
```

当前：

- 存在：是；
- 检索：是；
- 注入：是；
- 引用：未观察到；
- 应用：未观察到；
- 修正：未发生。

## 7. 修正机制

`knowledge_revisions` 表存在，`upsert_concept` 在内容变化时先记录旧版本。
当前 revisions = 0，因为本轮没有对同一 concept 进行覆盖更新。

## 8. 尚未实现

- apply 未被实际选中/执行；
- Qwen 理论应用尚未产生可报告结果；
- 没有新的认知推论被验证；
- 没有知识修正；
- 关系类型仍是自然语言标签；
- D:\Christus_Knowledge 为空；
- 无真实视觉；
- 未重跑历史测试/72 组实验。

## 9. 结论

本轮完成了三种认知任务的分流和 apply 路径，但没有实际 apply 成功；
实际发生的是“理解自己”的理论解释和新 concept 写入。

不能把代码路径、qwen_calls 或 concept 数量等同于知识应用成功。
