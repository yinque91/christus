# CHRISTUS_P0_2_8_R1_SOCIAL_COGNITION_REPORT

阶段：P0.2.8-R1 社会认知与自主交流机制根本性整改
时间：2026-11-30（Asia/Shanghai）
模式：审计 + 重写独立原型；未修改生产代码、配置、数据或模型

新服务：

```
http://127.0.0.1:8790/
```

当前进程：PID **19652**
独立目录：

```
experiments/p0_2_8_r1_social_cognition/
```

---

## 1. 原始 P0.2.8 审计

### 1.1 opportunity 只在外部事件后产生

`social_core.py:124-145`：

```python
def observe(...):
    ...
    self.opportunity = True

def topic(...):
    ...
    self.opportunity = True
```

worker：

```python
if CORE.opportunity:
    CORE.maybe_initiate("user")
```

所以主体没有“独立认知活动”：

```
没有新观察 / 没有新话题
→ opportunity = False
→ 不思考，不发起
```

这仍然是事件驱动，不是自主认知循环。

### 1.2 continue 作为学习目标

`social_core.py:270-289`：

```python
if self.pending:
    continued = True
    p["continued"] += 1
    self._learn_case(..., True)
```

`no_response`：

```python
self._learn_case(..., False)
```

`proposal`：

```python
num = sum(score * (1 if c["continued"] else 0) ...)
```

因此策略实际上在优化：

```
提高对方继续回复的概率
```

不是理解关系、边界、对方需要。

### 1.3 关系只剩计数

```python
relationships = {
  interactions, continued, no_response, topics, ...
}
```

没有：

- 对方明确表达的观点；
- 边界；
- 偏好；
- 共同经历的语义；
- 认识修正；
- 不确定性；
- 来源。

### 1.4 合成 bootstrap 冒充先验

`BOOTSTRAP` 是脚本内置的 8 条案例，标记为 `synthetic_bootstrap`。  
但 A0–A5 报告用它得出“学习增量”，这不是真实社会学习。

### 1.5 内容仍是模板

`_compose()` 只是：

```
"我刚才观察到：" + observations[-1]["text"]
```

不是语言模型，不是概念形成。

### 1.6 通信没有独立送达

服务写 `state.json`；  
浏览器轮询；  
没有 Windows 通知，也没有登录自启动。

### 1.7 根因

```
把“社会认知”简化成“是否继续回复”的分类
+ 只在人工事件后思考
+ 关系计数
+ 模板语言
```

---

## 2. R1 的重写原则

R1 不再是“交流动作分类器”。

### 2.1 两类学习源分离

```
general_cases          # 一般社会行为（必须带合法来源）
people[person]         # 个体化共同经历、明确表达、边界、偏好
```

二者不能互相冒充。

### 2.2 continued 不再是策略目标

R1 不把 continued 作为奖励或成功标签。  
`user_message` 只记录：

```
pending["responded"] = True
```

不再用 `continued` 更新行为概率。

### 2.3 边界和偏好是一等公民

`user_message` 提取：

```
不要 / 别 / 请勿 / 不希望 / 不喜欢
我喜欢 / 我希望 / 我需要 / 我想要
```

存入：

```
statement_id
kind = boundary|preference
target
source = user_explicit
status = active
```

`_boundary_hit` 会阻止相关主动消息。

### 2.4 独立认知循环

`cognitive_cycle()` 从来源生成 thought：

```
open shared topic
unshared observation
```

没有新用户消息也可以运行。  
没有 grounding 时不生成内容，记录 silence。

### 2.5 思考 → 意图 → 消息

```
thought
→ form_intent
→ boundary filter
→ compose
→ message
```

语言层是可选的；当前没有可用文本 Qwen，因此使用 `template_from_thought`，明确标记。

---

## 3. 社会认知表征

每个 person：

```
statements
boundaries
preferences
topics
episodes
last_contact
```

每个 statement：

```
statement_id
time
kind
target
source = user_explicit
status
```

每个 episode：

```
episode_id
time
kind
text
person
source
```

没有 love / attachment / dependence 变量。

---

## 4. 实际运行

### D01 恢复

```
episodes_before = 1
episodes_after_restore = 1
```

**部分实现**：新对象恢复；非 OS 登录自启动。

### D02 无用户消息主动发起

直接运行：

```json
{
  "role": "subject",
  "text": "我刚才观察到：红色杯子从左边移动到了右边",
  "source": "template_from_thought",
  "grounded_in": "obs_1"
}
```

`user_messages = 0`。  
**部分实现**：服务产生消息；但送达仍依赖浏览器轮询。

### D03 一般社会行为学习

```json
{
  "general_cases": 1,
  "real_social_learning": false,
  "note": "no lawful real corpus supplied; only unit-test ingestion"
}
```

**未验证**。  
没有合法真实社会对话资料，不能声称学会人类发起方式。

### D04 延续未完成话题

实际输出：

```text
我想起我们之前没有解决的话题：红色杯子到底是不是同一个物体
```

**已实现（单例）**。

### D05 分享观察

```text
我刚才观察到：一只猫从窗边走过
```

**已实现（单例）**。

### D06 不同共同经历/边界

Alice：

```text
我刚才观察到：红色杯子在右边
```

Bob：

```json
null
```

原因：

```json
{"kind":"boundary","text":"不喜欢你提红色杯子","source":"user_explicit"}
```

**部分实现**：个体化差异来自明确边界，不是长期共同经历统计。

### D07 边界抑制

```json
{"suppressed": true}
```

**已实现（单例）**。

### D08 无内容保持安静

```json
{"message": null, "silent": true}
```

内部 thought：

```json
{"kind":"silence","reason":"no grounded source"}
```

**已实现**。

### D09 未回应后调整

第一次：

```text
我刚才观察到：一个值得分享的观察
```

未回应后第二次：

```json
null
```

**部分实现**：不是学习到的调整；只是 observation 已 shared / pending 清除。

### D10 真正终止并重启服务

实际执行：

- 停止 8790 端口进程；
- 新进程启动；
- 读取 `state.json`；
- messages / people 恢复。

结果：

```
messages = 1
people = user, alice
new PID = 19652
```

**已实现（进程级）**，但不是 Windows 登录自启动。

### D11 新情境

```text
我刚才观察到：窗外的天空从蓝色变成了灰色
```

**部分实现**：内容来自当前 observation，但句式仍是模板。

### D12 来源区分

```
episode sources: observed
message sources: template_from_thought
llm_used: false
```

**已实现**。

---

## 5. 真实服务运行

```text
http://127.0.0.1:8790/
```

截图：

`demo_logs/r1_social_screenshot.png`

UI 显示：

- 主体主动消息；
- x 状态；
- 个体化认识；
- 边界；
- thoughts / silence；
- provenance。

---

## 6. LLM 协作

已实现 `LLMAdapter`：

- 检查本地 endpoint；
- 用严格 prompt 只改写意图；
- 不允许添加经历/情绪/承诺；
- 输出标记 `llm_suggested`；
- 主体可选择使用或回退。

当前测试环境：

```
文本 Qwen 未运行
只有 Qwen3-VL-4B 在 8767
```

因此实际 Demo：

```
llm: unavailable (template only)
```

**未验证**真实 LLM 协作。  
没有把模板伪装成 LLM。

---

## 7. 失败与限制

1. **没有真实社会语料**
   - D03 未验证；
   - general_cases 只有 unit-test。

2. **没有真实个体化共同经历数据**
   - D06 只有边界/偏好；
   - 不是 30 次真实会话。

3. **意图优先级仍是人工设定**
   - open topic 0.8；
   - observation 0.6；
   - 这是 source-level relevance，不是学习到的社会认知。

4. **内容仍是模板**
   - 没有可用 LLM；
   - 不是自然语言生成。

5. **没有独立通知**
   - 服务后台运行；
   - 浏览器轮询；
   - 没有 Windows toast。

6. **没有 Windows 登录自启动**
   - 只有手动启动/进程重启。

7. **没有生产整合**
   - 未接 SubjectRuntime；
   - 未改 SM-CTRN；
   - 未改生产数据库。

8. **D09 不是学习调整**
   - 只是 pending/shared 状态。

---

## 8. 与原始总纲

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 观察源，但非生产感知 |
| 情绪由机制产生 | 无情绪标签；x 只是内部变量 |
| 自主认识 | 可以无用户消息形成 thought，但优先级人工 |
| 经历改变主体 | 边界/偏好/话题改变行为；单例 |
| 语言共同演化 | LLM 未运行 |
| 社会化 | 边界与共同话题雏形 |
| LLM 定位 | 适配器存在，未实际使用 |

---

## 9. 生产整合建议

不要直接接入现有 `DataSubject`。

建议：

1. 将 `people` 的 statements/episodes/topics 作为 `SubjectState` 的一部分；
2. `cognitive_cycle` 由 `SubjectRuntime` 调用，不由固定问候定时器调用；
3. `continued` 不得进入价值函数；
4. 边界/偏好进入 `SocialModel`，影响行动候选；
5. LLM 只通过 `LLMAdapter` 改写，不写经历；
6. 通知必须独立于浏览器；
7. 生产迁移前先采集真实授权数据。

---

## 10. 下一阶段唯一优先任务

**采集并标注真实、经授权的社会交互，替换 unit-test/general_cases，并验证 D03/D06/D09。**

具体：

1. 取得合法来源的一般社会对话语料；
2. 取得用户明确授权的个体化共同经历；
3. 30 次会话作为初步可行性试验，不夸大为充分统计；
4. 保留 `source=public_corpus|user_explicit|synthetic_unit_test`；
5. 比较 R1 与 P0.2.8 的 D06/D09；
6. 再实现独立 Windows 通知；
7. 最后才接 SubjectRuntime。

---

## 11. 结论

已实现：

```
两类学习源分离
显式边界/偏好
来源和时间
独立 cognitive_cycle
thought → intent → message
静默选择
进程级恢复
```

部分实现：

```
D01/D02/D06/D07/D09/D11
```

未实现/未验证：

```
真实社会语料
真实个体化共同经历
LLM 协作
独立通知
Windows 登录自启动
生产整合
```

P0.2.8 的 `continued` 学习目标确实错误；R1 已移除它，但还没有用真实数据证明社会认知形成。

本报告不宣称依恋、爱情或主观意识。

---

## 12. 产物

- `experiments/p0_2_8_r1_social_cognition/social_cognition.py`
- `server.py`
- `index.html`
- `run_demos.py`
- `demo_logs/run_demos.json`
- `demo_logs/r1_social_screenshot.png`
- `state.json`

生产代码、配置、数据、模型均未修改。
