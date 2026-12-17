# CHRISTUS_P0_2_7_OBSERVABLE_SUBJECT_REPORT

阶段：P0.2.7 可观察的初步主体能力实现
时间：2026-11-30（Asia/Shanghai）
模式：独立 Demo；未修改生产代码、配置、数据或模型

运行目录：

```
experiments/p0_2_7_observable_subject/
```

Demo：

```
http://127.0.0.1:8770/
```

静态服务器正在运行；页面需要浏览器摄像头权限。
若 4.5 秒内没有画面，会自动切换到合成场景，仍可操作 D01–D08 的核心行为。

---

## 1. 实际交付物

| 文件 | 作用 |
|---|---|
| `subject_core.js` | 可观察主体核心：物体记录、内部状态、记忆、自我模型、请求、问题、信念修正 |
| `app.js` | 浏览器视觉检测、UI 更新、按钮、持久化 |
| `index.html` | 视觉 / 状态 / 记忆 / 自我 / 时间线界面 |
| `serve.py` | 独立静态服务器，端口 8770 |
| `test_core.js` | D01–D08 无头行为测试 |
| `demo_logs/headless_run.json` | 实际运行日志 |
| `demo_logs/demo_screenshot.png` | 实际浏览器截图 |

生产系统没有修改。

---

## 2. 已实现的机制

### 2.1 持续视觉与物体身份

- 浏览器摄像头逐帧采样；
- 颜色目标检测；
- 最大连通区域近似；
- 物体 ID：`object_001`；
- 位置、大小、颜色、置信度；
- 连续观察；
- 不连续位置 → 保留旧位置 + 新暂定 belief；
- 消失 → occluded；
- 重新出现 → 尝试匹配同一 ID，置信度不足时保留不确定性。

不是每次调用 VL 模型重新描述图片。

### 2.2 主动观察请求

当目标连续 3 次未观察：

```text
目标 object_001 已连续 3 次未观察到；当前不确定性 0.34。
可以让我再观察一次吗？
```

这句话不是完全写死：

- 目标 ID 来自当前对象；
- 缺失次数来自 `missing`；
- 不确定性来自 `x[1]`；
- 是否请求由状态阈值和冷却时间决定；
- 可以选择不请求。

### 2.3 自主问题

位置不连续时产生：

```text
我无法确认现在看到的是不是刚才的 object_001。
位置从 0.31,0.55 变为 0.72,0.52，且中间没有连续轨迹。
它是被移动了，还是我识别错了？
```

问题内容来自实际旧位置、新位置、置信度，不是固定台词。

### 2.4 经历记忆

事件结构：

```json
{
  "event_id": "ev_...",
  "time": 1796004000000,
  "type": "observation|request|question|human_action|belief_revision",
  "text": "...",
  "data": {},
  "source": "observed|inferred|self_requested|human_mediated|user_provided",
  "day": "2026-11-30"
}
```

严格区分：

```
observed
inferred
user_provided
llm_suggested
human_mediated
self_requested
```

LLM 没有接入本 Demo 的记忆写入；`llm_suggested` 只保留为未来入口。

### 2.5 自我表征

`selfModel`：

- observed
- requested
- executed_by_self
- human_actions
- inferred
- unknown
- revisions
- open_questions

D06 查询：

```text
刚才是谁移动了杯子？
→ 根据行动日志：用户把杯子从左侧移动到右侧。
  这是人类执行的，我只发起了请求/观察。
```

### 2.6 内部状态

```text
x_t = [activation, uncertainty, salience, load]
```

不是 happy/sad/angry。

更新来自：

- 连续观察；
- 遮挡；
- 位置不连续；
- 重新出现；
- 请求/问题。

状态影响：

- 是否发起请求；
- 请求文本中的不确定性；
- 记忆写入；
- 自我模型。

### 2.7 认识修正

位置不连续时：

```
旧 belief: status=superseded
新 belief: status=conflict / tentative
旧记录保留
```

再次确认后：

```
belief_update
selfModel.revisions
```

不直接覆盖旧位置。

---

## 3. D01–D08 真实运行结果

测试日志：

`demo_logs/headless_run.json`

### D01 持续观察桌面物体

结果：

```
object_id = object_001
events = 首次观察 + 连续观察
```

状态：

**已实现（Demo 核心）**  
真实物理摄像头在浏览器端运行；本次无头验证使用了合成/假摄像头画面。

### D02 物体移动、遮挡、重新出现

结果：

```
移动后：belief_1 位置冲突
连续 missing 3 次：status=occluded
请求数 = 1
重新出现：尝试匹配 object_001，identity_confidence 暂定
```

状态：

**部分实现**  
移动/遮挡/重现逻辑真实运行；重新识别只基于颜色/位置，不是语义对象识别。

### D03 主动请求补充观察

实际输出：

```text
目标 object_001 已连续 3 次未观察到；当前不确定性 0.34。
可以让我再观察一次吗？
```

状态：

**已实现（Demo）**

### D04 根据真实经历自主提出问题

实际输出：

```text
我无法确认现在看到的是不是刚才的 object_001。
位置从 0.31,0.55 变为 0.72,0.52，且中间没有连续轨迹。
它是被移动了，还是我识别错了？
```

状态：

**已实现（Demo）**

### D05 记住昨天的事情

测试：

- 第 1 天写入观察；
- 序列化；
- 第 2 天恢复；
- 查询“昨天那个杯子在哪里？”

实际结果：

```text
昨天的记录：2026/11/30 10:00:00 连续观察到 object_001...
```

状态：

**部分实现**  
使用 localStorage + 日期键；无头测试用模拟日期，未真实跨 24 小时等待。

### D06 区分自己的请求和人类执行

实际输出：

```text
根据行动日志：用户把杯子从左侧移动到右侧。
这是人类执行的，我只发起了请求/观察。
```

状态：

**已实现（Demo）**

### D07 相同事件、不同经历 → 不同反应

合成两条历史：

```
History A: 物体基本静止，随后遮挡
History B: 物体连续移动
```

内部状态差异：

```
A x = [0.453, 0.347, 0.390, 0.211]
B x = [0.258, 0.189, 0.244, 0.140]
```

主动请求：

```
A requests = 1
B requests = 0
```

状态：

**部分实现**  
差异来自实际内部状态和事件历史；但只在合成历史中验证，未做 30 seeds 统计。

### D08 新证据后修正认识

结果：

```
belief_1 从 conflict 变为 current
selfModel.revisions = 1
```

状态：

**部分实现**  
有版本保留和确认动作；没有长期多次修正统计。

---

## 4. 实际浏览器运行

已启动：

```
http://127.0.0.1:8770/
```

无头 Chrome 实测：

- 页面 200；
- `subject_core.js` 200；
- 摄像头权限请求；
- 对象 `object_001` 建立；
- 遮挡后主动请求出现；
- 时间线记录写入；
- 截图保存。

截图：

`demo_logs/demo_screenshot.png`

实际截图中：

```
object_001 status=occluded
uncertainty=0.340
request: 目标 object_001 已连续 3 次未观察到...
```

---

## 5. 未实现 / 限制

1. **真实物理摄像头未在本报告内验证**
   - 浏览器 Demo 已请求摄像头；
   - 本次无头运行使用假摄像头/合成场景；
   - 需要研究负责人打开页面并授权真实摄像头。

2. **物体识别是颜色 blob**
   - 不是语义物体识别；
   - 不能区分“杯子”和“红色物体”；
   - 位置跟踪不是深度学习 re-ID。

3. **没有 LLM 接入**
   - 问题和请求由状态 + 模板生成；
   - 模板结构固定，数值来自实际状态；
   - 不能称为完整语言生成；
   - 未调用 Qwen，避免把 LLM 输出当经历。

4. **没有物理执行器**
   - “人类移动了物体”是按钮记录；
   - 主体没有亲自移动；
   - 自我模型明确区分。

5. **D05 不是真实跨天**
   - localStorage + 日期键；
   - 无头测试用模拟日期。

6. **D07/D08 没有统计**
   - 只有单个/合成案例；
   - 不能声称稳定因果。

7. **不是生产系统**
   - 独立 Demo；
   - 未接 SubjectRuntime；
   - 未改 SM-CTRN；
   - 未改生产数据库。

---

## 6. 与原始总纲的符合程度

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | Demo 用视觉事件，但检测是颜色 blob |
| 情绪由机制产生 | 只有未命名 x，不是情绪 |
| 自主认识 | 有暂定 belief、问题、修正 |
| 经历改变主体 | 事件/状态/记忆/请求有差异 |
| 语言共同演化 | 未接 LLM；名称绑定有接口 |
| 社会化 | 只有人类按钮和共同注意雏形 |
| LLM 定位 | 未接入，不冒充 |

---

## 7. 结论

已实现：

```
持续视觉输入（浏览器）
物体 ID + 位置记录
遮挡/重现
主动观察请求
自主问题
经历记忆
自我表征
内部状态 x
认识版本与修正
可观察 UI
```

部分实现：

```
真实摄像头验证
跨天记忆
不同历史统计
语义物体识别
LLM 共同经历
```

未实现：

```
物理行动
完整社会交互
真正情绪概念
生产统一主体
```

本阶段不是“意识证明”，而是一个可运行、可观察的初步主体 Demo。

---

## 8. 下一阶段唯一优先任务

**让研究负责人用真实摄像头运行 D01–D06，收集真实日志，然后修正颜色 blob 的限制。**

不是先加 LLM，也不是先接生产。

具体：

1. 打开 `http://127.0.0.1:8770/`；
2. 授权摄像头；
3. 按 D01–D06 操作；
4. 保存浏览器日志；
5. 用真实日志检查对象 ID 连续性；
6. 再决定是否接入 Qwen 名称绑定。

---

## 9. 产物

- `experiments/p0_2_7_observable_subject/subject_core.js`
- `experiments/p0_2_7_observable_subject/app.js`
- `experiments/p0_2_7_observable_subject/index.html`
- `experiments/p0_2_7_observable_subject/serve.py`
- `experiments/p0_2_7_observable_subject/test_core.js`
- `experiments/p0_2_7_observable_subject/demo_logs/headless_run.json`
- `experiments/p0_2_7_observable_subject/demo_logs/demo_screenshot.png`

生产代码、配置、数据、模型均未修改。
