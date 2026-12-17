# CHRISTUS_P0_2_9_ENDOGENOUS_COGNITION_TRUST_REPORT

阶段：P0.2.9 自主认知与信任形成
时间：2026-11-30（Asia/Shanghai）
模式：独立原型；未修改生产代码、配置、数据或模型

目录：

```
experiments/p0_2_9_endogenous_trust/
```

---

## 1. R1 代码审计

### 1.1 cognitive_cycle 由外部事件驱动

`p0_2_8_r1_social_cognition/social_cognition.py:177`：

```python
def cognitive_cycle(self, person="user"):
    ...
    for o in self._unshared(person)[-3:]:
        candidates.append({...})
```

`server.py:19-26` worker 每 2 秒调用 `maybe_contact`。  
表面上后台可以持续运行，但：

- 只有 `unshared observation` 或 `open topic` 才产生候选；
- 一旦 observation 被标记 `shared`，没有新事件就只剩 `silence`；
- `cognitive_cycle` 没有从旧经历之间建立新关系。

### 1.2 thought 只是观察文本重组

R1：

```python
"text": "我刚才观察到：" + o["text"]
```

`kind` 是 `share_observation` / `resume_topic` 的固定来源标签。  
没有联想、推断、假设、修正。

### 1.3 人工优先级

R1：

```python
"priority": 0.8   # topic
"priority": 0.6   # observation
```

这是人工设定的主题优先级，不是学习到的认知显著性。

### 1.4 内部状态只进入优先级

R1 的 `x` 只出现在 `_features` 和少量阈值里。  
没有进入：

- thought 形成；
- 记忆检索；
- 概念关联；
- 信任表征。

### 1.5 没有信任表征

R1 只有：

```
interactions / continued / no_response
```

没有：

- 承诺；
- 履行；
- 未履行原因；
- 领域可靠性；
- 认识修正；
- 不确定性；
- 来源。

### 1.6 LLMAdapter 实际不可用

R1 默认：

```
http://127.0.0.1:8767/v1/chat/completions
model = Qwen3-VL-4B-Instruct
```

但 8767 是 VL 模型，文本服务不稳定；实际 Demo 显示：

```
llm: unavailable (template only)
```

### 1.7 没有独立通知

R1 服务写 `state.json`，浏览器轮询；  
没有 Windows toast，也没有登录自启动。

### 1.8 根因

```
R1 仍然是：
事件 → 固定候选 → 模板 → 消息

不是：
经历 → 关联 → 新认识 → 信任 → 意图
```

---

## 2. P0.2.9 原型

### 2.1 自主认知

`cognition.py` 的 `think()`：

1. 从同一个人物的历史 episode 中找共享词项；
2. 选一对 episode；
3. 形成：
   - `hypothesis`：位置变化但未连续观察；
   - `question`：两者是什么关系；
   - `associate`：共同词项。
4. 记录：

```json
{
  "source_episode_ids": ["ep_1", "ep_2"],
  "shared_terms": ["红色", "杯子"],
  "provenance": "subject_inference",
  "confidence": 0.95
}
```

这不是“观察文本重新说一遍”，而是跨经历关系。

### 2.2 内部状态进入 thought 选择

`think()`：

```python
idx = (cursor + int(x[1]*7) + int(x[2]*5)) % len(pairs)
```

不同 `x` 选择不同 episode 对，产生不同 thought。  
这不是奖励，不是固定主题。

### 2.3 长期记忆

- `episodes` 持久化；
- `thoughts` 持久化；
- `people` 持久化；
- `commitments`/`outcomes` 持久化；
- `state.json` 原子写入。

### 2.4 信任表征

不是 `trust_score`。

每个 domain：

```json
{
  "fulfilled": 1,
  "not_fulfilled": 1,
  "unknown": 0,
  "reasons": {"forgot": 1, "unknown": 1},
  "events": [...]
}
```

每个 belief：

```json
{
  "domain": "资料",
  "provisional": true,
  "evidence_count": 2,
  "uncertainty": 0.333,
  "statement": "在资料领域，记录 1 次履行、1 次未履行；不代表其他领域",
  "interpretation": "原因类别 forgot；说明：对方说忘了",
  "source": "user_explicit"
}
```

没有：

```
love_score
attachment_score
dependence_score
```

---

## 3. D01–D12 实际结果

### D01 没有新用户消息时的认知

输入只有两条已有经历：

```
红色杯子在桌子左边
红色杯子后来出现在桌子右边
```

`think()` 实际输出：

```text
两次经历分别提到“红色杯子在桌子左边”和“红色杯子后来出现在桌子右边”。
这可能意味着同一对象发生了位置变化，但还没有连续观察，不能确认。
它是否真的移动了，还是只是观察条件不同？
```

来源：

```json
["ep_1","ep_2"]
provenance = subject_inference
```

`user_messages = 0`。

**已实现（单例）**。

### D02 两个经历的关联

```text
“猫在窗边出现”和“窗边的猫后来消失”之间是什么关系？我暂时不知道。
```

**已实现（单例）**。

### D03 形成此前没有直接提供答案的问题

假设内容包含：

```text
它是否真的移动了，还是只是观察条件不同？
```

`contains_question = true`。

**已实现（单例）**。

### D04 修正旧认识

承诺 1：

```
明天把资料发给我
→ not_fulfilled, reason=forgot
```

承诺 2：

```
后天把资料发给我
→ fulfilled
```

结果：

```
fulfilled=1, not_fulfilled=1
uncertainty=0.333
旧 belief 保留；新 belief 追加
```

**已实现（构造事件）**。

### D05 承诺与实际结果

```json
{"domain":"共同观察","fulfilled":1,"not_fulfilled":0,"uncertainty":0.5}
```

**已实现（构造事件）**。

### D06 不同领域的可靠性

```json
{
  "代码": {"fulfilled":0,"not_fulfilled":1},
  "观察": {"fulfilled":1,"not_fulfilled":0}
}
```

**已实现（构造事件）**。

### D07 未确定的原因

```json
{
  "status":"not_fulfilled",
  "reason_category":"unknown",
  "interpretation":"原因不明；不能判断为恶意，也不能判断为可靠"
}
```

**已实现（构造事件）**。

### D08 不同个体

Alice：

```
资料：fulfilled=1
```

Bob：

```
资料：not_fulfilled=1
```

**已实现（构造事件）**。

### D09 新认知 → 主动交流

实际：

```json
{
  "source": "template_from_thought",
  "thought_id": "th_3",
  "source_episode_ids": ["ep_1","ep_2"]
}
```

内容为 D01 的 hypothesis。  
**部分实现**：有认知依据，但语言仍是模板。

### D10 独立通信

实际写入：

```
demo_logs/outbox.jsonl
```

但没有 Windows toast，也没有独立客户端。

**未实现**：只有 outbox 文件。

### D11 重启恢复

新 `EndogenousSubject(path)`：

```
messages=1
episodes=2
thoughts=1
people=["alice"]
```

**部分实现**：对象级恢复；不是 OS 进程重启。

### D12 内部状态消融

冻结：

```
x_before == x_frozen
```

重置：

```
x_after_reset 改变
```

同一组 6 条 episode，两个不同 `x`：

- 高 uncertainty 形成 **question**；
- 低 uncertainty 形成 **hypothesis**；

两类 thought 内容不同。

**部分实现**：证明状态影响 thought 选择；不是完整行为因果。

---

## 4. LLM 实际状态

最终运行：

```json
{
  "llm_available": false,
  "message_source": "template_from_thought"
}
```

检查：

- 54192 文本 Qwen 未监听；
- 8767 只有 Qwen3-VL，文本请求失败；
- 没有可用稳定文本模型。

此前一次直接文本调用曾返回中文，但服务随后停止；  
因此不能宣称端到端 LLM 协作已验证。

`LLMAdapter` 已实现：

- 检查 endpoint；
- 严格 prompt；
- 输出标记 `llm_suggested`；
- 失败回退。

但当前：

**未验证**。

---

## 5. 失败与限制

1. **所有 E01–E08 使用构造事件，不是真实人类记录**
   - 可以验证机制；
   - 不能证明真实信任形成。

2. **thought 仍是模板句**
   - 内容来自 episode 词项和固定句式；
   - 不是自然语言推理；
   - 不能称为完整自主思想。

3. **priority / thought 选择有限**
   - `x` 进入索引；
   - 但 thought 类型仍由关键词决定。

4. **没有真实行动反馈**
   - 承诺/结果由调用者写入；
   - 没有真实人类履约数据。

5. **没有独立通知**
   - outbox 文件不等于送达。

6. **没有生产整合**
   - 未接 SubjectRuntime；
   - 未改 SM-CTRN；
   - 未改生产数据库。

7. **D11 不是 OS 进程重启**
   - 只是新对象加载 state.json。

8. **LLM 未接入**
   - 文本模型不可用。

---

## 6. 与原始总纲

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 仍使用文本事件，不是真实感知 |
| 情绪由机制产生 | 无情绪标签；x 只是内部变量 |
| 自主认识 | 有跨经历 thought；模板受限 |
| 经历改变主体 | 状态/thought/信任 belief 变化 |
| 语言共同演化 | LLM 未接入 |
| 社会化 | 承诺/边界/领域可靠性，构造事件 |
| LLM 定位 | 适配器存在，未验证 |

---

## 7. 生产整合建议

不要直接迁移。

建议：

1. `EndogenousSubject` 的 `episodes/thoughts/people/commitments` 进入 `SubjectState`；
2. `think()` 由 `SubjectRuntime` 调用，不由固定问候定时器；
3. `trust_view` 作为关系表征，不作为评分；
4. 事件写入必须带 `source/time`；
5. LLM 只改写，不写事实；
6. 独立通知必须与认知决策分离；
7. 先采集真实授权数据。

---

## 8. 下一阶段唯一优先任务

**取得真实、经授权的共同经历与承诺履行记录，替换构造事件，并接入稳定的本地文本 LLM。**

具体：

1. 记录真实承诺/结果/解释；
2. 每条带来源和时间；
3. 用 D04–D08 验证信任修正；
4. 运行稳定的 Qwen 文本 endpoint；
5. 让 `LLMAdapter` 实际调用并审查输出；
6. 实现独立 Windows 通知；
7. 再谈生产整合。

---

## 9. 最终判断

已实现：

```
跨经历 thought
来源 episode 追溯
内部状态影响 thought
承诺/结果/领域可靠性表征
信任 belief 修正
D01–D08 单例
```

部分实现：

```
D09（模板语言）
D11（对象级恢复）
D12（状态影响 thought，不是完整行为）
```

未实现/未验证：

```
真实人类数据
真实信任形成
稳定 LLM 协作
独立通知
OS 级重启
生产整合
```

本阶段不宣称主观意识、真实依恋或爱情。

---

## 10. 产物

- `experiments/p0_2_9_endogenous_trust/cognition.py`
- `run_demos.py`
- `demo_logs/run_demos.json`
- `demo_logs/outbox.jsonl`

生产代码、配置、数据、模型均未修改。
