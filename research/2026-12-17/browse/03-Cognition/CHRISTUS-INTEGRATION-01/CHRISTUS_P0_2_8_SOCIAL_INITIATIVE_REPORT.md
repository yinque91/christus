# CHRISTUS_P0_2_8_SOCIAL_INITIATIVE_REPORT

阶段：P0.2.8 学习型社会主动性与关系发展
时间：2026-11-30（Asia/Shanghai）
模式：独立服务 + Demo；未修改生产代码、配置、数据或模型

Demo：

```
http://127.0.0.1:8780/
```

服务进程：PID 11588，独立于浏览器运行。

---

## 1. P0.2.7 审计

P0.2.7 的 Demo 确实可运行：

- 浏览器摄像头；
- 颜色 blob 检测；
- object_001；
- 遮挡/重现；
- 主动请求；
- 问题；
- 记忆；
- 自我表征。

但它**不是社会性主动行为**，因为：

1. 请求由固定 `missing >= 3` 阈值触发；
2. 问题语句是状态填充模板；
3. 内部状态 `x` 是四个未命名维度；
4. 浏览器关闭后 JS 停止；
5. 没有接生产感知；
6. 真实摄像头未由研究负责人验证；
7. 记忆是 localStorage；
8. 没有 LLM 参与；
9. 没有独立发起对话的通信通道。

所以 P0.2.7 只能作为视觉/记忆/自我表征的 Demo，不是本阶段的社会主体。

---

## 2. 本阶段实际实现

### 2.1 独立后台服务

`server.py`：

- Python 标准库 HTTP 服务；
- 端口 8780；
- `state.json` 持久化；
- worker 线程只提供认知机会；
- **不在固定时间强制说话**。

worker 逻辑：

```python
if CORE.opportunity:
    CORE.maybe_initiate("user")
```

`opportunity` 只由观察/未完成话题设置。  
没有“每隔 N 分钟问候”。

### 2.2 社会经历

`SocialSubject` 记录：

- observations；
- topics；
- experiences；
- messages；
- initiatives；
- relationships；
- cases；
- pending。

来源字段：

```
observed
inferred
self_requested
human_mediated
system
learned_social_initiative
```

没有 `llm_suggested` 实际写入。

### 2.3 学习型交流决策

不是 if/else 问候。

每次由：

```
观察 / 未完成话题
→ 候选 share / ask / resume / joint / silent
→ 从历史案例估计“后续交流是否继续”
→ 按学到的分布抽样
```

案例：

```json
{
  "action": "share",
  "features": [familiarity, engagement, uncertainty, unresolved,
               has_observation, has_topic, continuation_rate],
  "continued": true,
  "source": "real_interaction|synthetic_bootstrap"
}
```

`continued` 是对方是否继续交流，不是 +1 奖励。  
没有 reward、Q 值、novelty 奖励。

### 2.4 关系表征

每个 person：

```
interactions
continued
no_response
topics
first_seen
last_seen
```

没有：

```
love
attachment
dependence
```

没有爱情分数。

### 2.5 主动通信

当前实现：

- 服务写入 `state.json`；
- 浏览器 UI 轮询 `/api/state`；
- 浏览器 Notification API 在页面打开时提示。

**没有 Windows 桌面 toast 独立通知。**  
所以“浏览器关闭后用户仍能收到主动消息”只完成了后台生成，没有完成独立投递。

---

## 3. D01–D12 实际结果

| 编号 | 结果 | 标记 |
|---|---|---|
| D01 浏览器关闭后继续运行 | 服务独立运行；状态持久化；未验证 Windows 登录自启动 | **部分实现** |
| D02 无用户消息时主动发起 | 真实 HTTP 观察事件触发；服务产生主动消息 | **部分实现** |
| D03 学习真实人类发起方式 | 只记录 human_message；没有真实人类训练集 | **未验证** |
| D04 延续未完成话题 | 产生 resume 内容 | **已实现（合成场景）** |
| D05 分享刚观察事件 | 产生 share/joint 内容 | **已实现（合成场景）** |
| D06 不同共同经历产生不同倾向 | Alice/Bob proposal 出现差异 | **部分实现** |
| D07 根据交流历史调整 | 未回应后 proposal 从 joint 变为 silent | **部分实现** |
| D08 无合适内容保持安静 | 无观察/话题时 silent | **已实现** |
| D09 未回应后调整 | pending 清除，后续更倾向 silent | **部分实现** |
| D10 重启恢复关系记忆 | 新对象恢复 cases/messages/relations | **部分实现（非 OS 重启）** |
| D11 新情境无预设台词 | 内容由当前观察/话题生成；仍是模板 | **部分实现** |
| D12 区分主动/被动/模型建议 | provenance 字段区分；无 LLM | **已实现** |

---

## 4. 实际主动消息

通过 HTTP 发送真实观察：

```json
{"text":"我看到桌上的红色杯子被移动到了右边","person":"alice","source":"observed"}
```

服务实际输出：

```text
我看到了“我看到桌上的红色杯子被移动到了右边”，想和你一起确认。
```

来源：

```
learned_social_initiative
```

这不是用户消息，也不是定时问候。

---

## 5. A0–A5 对照

30 个合成种子；**合成社会案例**，不是实际人类数据。

| 组 | grounded rate | 个体化 L1 | 无内容时沉默 |
|---|---:|---:|---:|
| A0 定时问候 | 0.000 | 0.000 | 0.000 |
| A1 固定规则 | 1.000 | 0.000 | 1.000 |
| A2 模仿 | 0.500 | 0.000 | 1.000 |
| A3 学习（无关系） | 0.467 | 0.000 | 1.000 |
| A4 学习 + 关系 | 0.467 | 0.197 | 1.000 |
| A5 完整（+内部状态） | 0.300 | 0.370 | 1.000 |

解释：

- A0 永远问候，不可取；
- A1 内容 grounded，但完全无个体化；
- A2/A3 没有关系差异；
- A4/A5 出现个体化差异；
- A5 个体化更强，但 grounded 率下降，因为更多选择沉默；
- **没有统一奖励分数**，所以不能说 A5 全面更好。

这只能证明关系/状态改变了交流分布，不能证明真实人类关系学习。

---

## 6. 实际服务与截图

服务：

```
http://127.0.0.1:8780/
```

截图：

`demo_logs/social_demo_screenshot.png`

截图中：

- 主体主动消息；
- x 状态；
- policy 分数；
- relationship；
- initiative 记录。

---

## 7. 关键失败与限制

1. **没有真实人类训练数据**
   - 只有 bootstrap 合成案例；
   - D03 不能算实现；
   - 不能说“学会了人类如何发起交流”。

2. **主动内容仍是模板**
   - 内容来自 observations/topics 填充；
   - 不是 LLM 生成；
   - 不是完全自然语言；
   - 不能把模板称为语言概念形成。

3. **没有独立通知**
   - 服务后台生成消息；
   - 但没有 Windows toast；
   - 浏览器关闭后用户不会收到提示。

4. **没有真实跨 OS 重启**
   - D10 只验证了新对象恢复 JSON；
   - 没有杀死服务进程再恢复。

5. **关系差异是合成训练**
   - Alice/Bob 的案例由脚本写入；
   - 不能证明真实共同经历形成关系。

6. **没有 LLM 接入**
   - 语言/知识工具未参与；
   - 没有主体评价 LLM 建议的流程。

7. **没有生产整合**
   - 未接入 SubjectRuntime/CameraStream/AudioSensor；
   - 未修改 SM-CTRN；
   - 未覆盖生产数据库。

---

## 8. 与原始总纲

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 使用观察事件，但非生产感知 |
| 情绪由机制产生 | 无情绪标签；x 未命名 |
| 自主认识 | 有话题/问题，但内容模板化 |
| 经历改变主体 | 关系案例改变策略，合成验证 |
| 语言共同演化 | 未接 LLM |
| 社会化 | 雏形，不是完整社会理解 |
| LLM 定位 | 未使用 |

---

## 9. 是否值得进入下一阶段

**可以进入“真实人类交互采集”阶段，但不能进入生产主体。**

理由：

- 学习型政策已经运行；
- 后台服务独立；
- 关系特征产生差异；
- 但没有真实数据，没有独立通知，没有 LLM 语言整合。

---

## 10. 下一阶段唯一优先任务

**采集真实人类交互，替换合成 bootstrap，再验证 D03/D06/D07。**

具体：

1. 用真实用户与服务的对话记录训练 cases；
2. 标记 `real_interaction`；
3. 保留 `synthetic_bootstrap` 但不得混算；
4. 用 30 个真实/半真实会话验证关系差异；
5. 加 Windows 通知或独立消息通道；
6. 再验证 D01（关闭浏览器）和 D09（未回应）；
7. 通过后才讨论 LLM 语言整合。

不先加自动问候，不先接生产。

---

## 11. 结论

已实现：

```
独立后台服务
状态持久化
社会经历记录
学习型交流抽样
主动发起
沉默选择
关系计数
A0-A5 对照
UI
```

部分实现：

```
D01/D02/D06/D07/D09/D10/D11
```

未实现/未验证：

```
真实人类训练
独立桌面通知
真实 OS 重启
LLM 语言
生产整合
真实爱情/依恋
```

本阶段没有证明主观意识，也没有证明真实爱情或依恋。

---

## 12. 产物

- `experiments/p0_2_8_social_initiative/social_core.py`
- `server.py`
- `index.html`
- `run_demos.py`
- `run_ablation.py`
- `demo_logs/run_demos.json`
- `demo_logs/ablation.json`
- `demo_logs/social_demo_screenshot.png`
- `state.json`

生产代码、配置、数据、模型均未修改。
