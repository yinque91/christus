# CHRISTUS_P0_2_10_GROUNDED_COGNITION_REPORT

阶段：P0.2.10 真实经历驱动的认知发展
时间：2026-11-30（Asia/Shanghai）
模式：只读真实关键帧 + 独立认知原型
未修改生产代码、配置、数据或模型

目录：

```
experiments/p0_2_10_grounded_cognition/
```

---

## 1. P0.2.9 审计

### 1.1 episode 来源

`cognition.py:82-105`：

- `observe` 写 `observation`；
- `user_message` 写 `human_message`；
- `commitment` / `outcome` 写构造事件。

### 1.2 跨经历关联

`think()`：

```python
pairs = self._pairs()
...
idx = (cursor + int(x[1]*7) + int(x[2]*5)) % len(pairs)
```

`_pairs` 只要求同一 person 且共享 token。

### 1.3 thought 类型

```python
if a["text"] == b["text"]:
    associate
elif any(w in a["text"] + b["text"] for w in ("左","右","移动")):
    hypothesis
else:
    question
```

这是关键词决定的，不是概念推理。

### 1.4 状态只改变选中的 episode 对

`idx` 改变选择哪一对，**没有改变认知内容生成规则**。  
P0.2.9 报告已把这一点标为“部分”。

### 1.5 thought 不能继续作为材料

P0.2.9 `think()` 只读 episodes，不读 previous thoughts。  
没有 thought 链。

### 1.6 信任是构造事件

`commitment` / `outcome` 由调用者写入；没有真实履约数据。

### 1.7 LLM 未接入

最终：

```json
{"llm_available": false, "message_source": "template_from_thought"}
```

---

## 2. 真实经历输入

### 2.1 数据来源

当前 `CameraStream`：

```
camera active = true
frames = 7712
track_status = idle
```

本次只读：

```
christus_platform/state/observations/keyframes/*.jpg
```

最近 30 张关键帧，时间约 22:17–22:28。

### 2.2 提取方法

`vision_pipeline.py`：

- 读真实 JPEG；
- 帧差；
- 阈值 + 形态学；
- 最大前景轮廓；
- 归一化 bbox；
- motion；
- 无前景标记。

这不是对象识别。  
它只检测“运动前景”，可能是人、衣物、物体或相机变化。

### 2.3 实际结果

```json
{
  "files": 30,
  "foreground": 29,
  "source": "camera_keyframe",
  "no_foreground_frames": 1
}
```

输出：

`demo_logs/real_observations.json`

前几帧：

```
kf_...221756: no_foreground
kf_...221813: bbox [0.0125,0.4333,0.7406,0.5667], area .2135
kf_...221829: bbox [0.0,0.2167,0.775,0.7833], area .243
```

这是真实图像，不是合成图。

---

## 3. 真实视觉认知结果

### D01 连续真实观察

输入前 10 张关键帧。

`user_messages = 0`。

主体实际 thought：

```text
一段真实观察没有检测到前景实体，另一段检测到了前景实体。
这可能是遮挡或离开视野，但也可能是检测失败；
我没有连续中间帧，不能确认物体是否持续存在。
它是否只是被挡住了？
```

来源：

```json
["ep_1", "ep_3"]
provenance = subject_inference
```

**已实现（真实关键帧单例）**。

限制：

- 不是杯子身份；
- 只是前景 bbox；
- 不能证明物体恒存性。

### D02 遮挡/重新出现

30 帧中：

```
no_foreground_frames = 1
```

实际 thought 与 D01 同类：

```
可能是遮挡或离开视野，也可能是检测失败
```

**部分实现**：只有 1 个无前景帧，不能构成可靠遮挡序列。

### D03 跨经历新认识

连续两次 `think()`：

- 第一次：occlusion hypothesis；
- 第二次：另一个 episode 对。

**部分实现**：能产生不同 thought，但类型仍由规则决定。

### D04 新认识引出新问题

实际 chained thought：

```text
我上次形成的推断是：“一段真实观察没有检测到前景实体...”。
这个推断是否忽略了我没有连续观察中间过程？
```

来源：

```json
"source_thought_ids": ["th_13"],
"source_episode_ids": ["ep_1","ep_3"]
```

**已实现（单例）**。  
这是真正的 thought → thought 链。

### D05 新证据修正旧认识

实际中，`revision_thought` 仍然是 **occlusion hypothesis**，没有修改旧 belief。  
**失败**：只是新增 thought，不是修正。

### D06 内部状态影响

高 uncertainty 与低 uncertainty 两个副本：

```json
"different": false
```

**失败**：本次真实 episode 对选择没有产生不同 thought。  
P0.2.9 的构造数据差异不能外推到真实数据。

### D07 承诺与结果

```json
{"domain":"资料","fulfilled":1,"not_fulfilled":0,"uncertainty":0.5}
```

**部分实现（构造事件）**，不是真实承诺。

### D08 不同领域

```json
{
  "代码":{"fulfilled":0,"not_fulfilled":1},
  "观察":{"fulfilled":1,"not_fulfilled":0}
}
```

**部分实现（构造事件）**。

### D09 不确定关系

```json
{
  "reason_category":"unknown",
  "interpretation":"原因不明；不能判断为恶意，也不能判断为可靠"
}
```

**部分实现（构造事件）**。

### D10 新认知 → 交流意图

实际消息：

```json
{
  "source": "template_from_thought",
  "source_episode_ids": ["ep_1","ep_3"]
}
```

**部分实现**：有 grounding，但语言是模板。

### D11 独立通信

写入：

```
demo_logs/outbox.jsonl
```

**未实现完整送达**：没有 Windows toast。

### D12 重启与状态

恢复：

```
messages=1
episodes=30
thoughts=1
people=["alice"]
```

冻结：

```
frozen_unchanged = true
```

重置：

```
x 改变
```

**部分实现**：对象级恢复；不是 OS 进程重启。

---

## 4. 真实 LLM 状态

最终：

```json
{"llm_available": false}
```

检查：

- 54192 文本 Qwen 未监听；
- 8767 不是稳定文本服务；
- 没有可用文本 LLM。

因此 D10 使用：

```
template_from_thought
```

此前一次直接调用曾返回中文，但服务随后停止，不能作为可复现端到端结果。

**未验证。**

---

## 5. 关键失败

1. **前景 bbox 不是物体身份**
   - 检测到的是运动前景；
   - 可能是人/衣物/相机变化；
   - 不能声称“杯子连续性”。

2. **遮挡序列不足**
   - 只有 1 个 no_foreground 帧；
   - 不能建立可靠物体恒存性。

3. **D05 没有修正**
   - 只新增 thought；
   - 没有更新旧 belief。

4. **D06 状态影响失败**
   - 真实 episode 对选择未产生不同 thought。

5. **D07–D09 仍是构造事件**
   - 不是真实承诺数据。

6. **LLM 不可用**
   - 没有端到端语言协作。

7. **没有独立通知**
   - outbox 文件不是送达。

8. **没有生产整合**
   - 未接 SubjectRuntime/CameraStream/AudioSensor/SM-CTRN。

---

## 6. 与原始总纲

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 使用真实关键帧；但只是前景 bbox |
| 情绪由机制产生 | 无情绪标签 |
| 自主认识 | 有 thought 链；类型规则化 |
| 经历改变主体 | 真实 observation 进入记忆；信任仍构造 |
| 语言共同演化 | LLM 未接入 |
| 社会化 | 承诺/边界构造 |
| LLM 定位 | 适配器未运行 |

---

## 7. 生产整合建议

不要直接接生产。

需要先补：

1. 真实对象检测/跟踪（不是运动前景）；
2. 遮挡序列与身份置信度；
3. 真实承诺/结果记录；
4. 稳定文本 LLM；
5. 独立通知；
6. SubjectRuntime 单状态。

---

## 8. 下一阶段唯一优先任务

**先建立真实物体身份与连续跟踪，再谈真实认知。**

具体：

1. 用现有摄像头固定拍摄一个已知物体；
2. 物体移动/遮挡/重现；
3. 记录 object_id、bbox、时间、遮挡状态、身份置信度；
4. 允许“身份不确定”，不得强行匹配；
5. 用真实序列验证 D01/D02/D05；
6. 再接入 LLM 与通知。

当前“运动前景 bbox”不足以承担物体连续性认知。

---

## 9. 结论

已实现：

```
真实关键帧读取
真实前景提取
真实 observation 进入 episode
thought 链
承诺/领域信任表征（构造）
状态冻结/重置
```

部分实现：

```
D01/D02/D03/D04/D07/D08/D09/D10/D12
```

失败/未实现：

```
D05 认识修正
D06 状态影响（本次）
真实物体身份
真实承诺数据
LLM
独立通知
OS 重启
生产整合
```

本阶段不宣称已经形成物体恒存性、真实信任、依恋或主观意识。

---

## 10. 产物

- `experiments/p0_2_10_grounded_cognition/vision_pipeline.py`
- `grounded.py`
- `run_grounded.py`
- `demo_logs/real_observations.json`
- `demo_logs/run_grounded.json`
- `demo_logs/outbox.jsonl`

生产代码、配置、数据、模型均未修改。
