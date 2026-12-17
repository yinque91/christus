# CHRISTUS_P0_2_11_OBJECT_IDENTITY_REPORT

阶段：P0.2.11 物体身份与世界连续性
时间：2026-11-30（Asia/Shanghai）
模式：真实关键帧 + 独立身份原型
未修改生产代码、配置、数据或模型

目录：

```
experiments/p0_2_11_object_identity/
```

---

## 1. P0.2.10 审计

P0.2.10 的视觉输入是：

```
CameraStream 真实关键帧
→ 帧差
→ 最大运动前景 bbox
```

实际结果：

```
files = 30
foreground = 29
no_foreground = 1
```

P0.2.10 的结论：

- 没有 object_id；
- bbox 不是物体身份；
- no_foreground 不能解释为物体消失；
- D05 认识修正失败；
- D06 内部状态影响失败。

本阶段针对这些问题重做身份层。

---

## 2. 真实输入

CameraStream 状态：

```
camera active = true
frames = 7712
track_status = idle
```

本次使用：

```
christus_platform/state/observations/keyframes/*.jpg
```

最近 30 张真实关键帧，时间约 22:17–22:38。  
这是**关键帧序列**，不是连续视频流。

输出：

```
demo_logs/identity_observations.json
```

---

## 3. 身份模型

`identity.py`：

- `Track`：
  - object_id
  - first_seen / last_seen
  - current_bbox / historical_bbox
  - appearance HSV histogram
  - motion_history
  - visibility_state
  - occlusion_state
  - identity_confidence
  - observation_ids
- `IdentityManager.step()`：
  - 前景 bbox + 外观 + 位置；
  - IoU + 位置 + 外观相似度；
  - 连续可见匹配；
  - 遮挡后候选重新匹配；
  - 不满足阈值 → 新候选，不强行延续。

匹配：

```
score = 0.45*IoU + 0.35*position + 0.20*appearance
```

重新出现要求：

```
score > 0.52, IoU > 0.1, appearance > 0.55
```

这是工程阈值，不是学习到的身份模型。

---

## 4. 实际结果

### 4.1 身份轨迹

加入 InsightFace 人脸 embedding 后，实际只有一条轨迹：

```json
{
  "object_001": {
    "observation_count": 29,
    "history_count": 29,
    "identity_confidence": 0.568
  }
}
```

- 30 帧；
- 29 帧 object_001；
- 1 帧 no_detection；
- 对人工身份真值：
  - `id_switches = 0`
  - `false_splits = 0`
  - `false_merges = 0`

但必须保留限制：

```
只有一个真实序列；
没有独立 bbox 真值；
没有受控遮挡/相似物体。
```

早期仅 bbox/外观时曾出现 `object_001 → object_002` 的 ID 分裂；  
加入 face embedding 后消失。  
这是一个真实改进，不是全场景稳定能力的证明。

### 4.2 首次/末次

```
first_seen: 1796048845.45
last_seen:  1796049483.21
```

### 4.3 bbox 变化

实际 bbox：

```
frame 1: [0.3969, 0.5292, 0.3000, 0.4708]
frame 2: [0.4250, 0.5292, 0.2687, 0.4708]
frame 3: [0.0281, 0.1250, 0.6656, 0.8750]
...
last:   [0.1094, 0.2208, 0.6219, 0.7792]
```

bbox 变化很大。  
早期仅 bbox/外观时曾分裂为 object_001 → object_002；  
加入人脸 embedding 后，30 帧保持 object_001。

但这不等于已证明所有情况下都是同一物体：

- 只有一个人物序列；
- 人脸缺失的 5 帧仍依赖前景/外观；
- 没有独立 bbox 真值。

没有人工真值，不能计算身份准确率。

---

## 5. 空间记忆与 belief 版本

`IdentityManager._belief()` 生成：

```
belief_id
belief_version
object_id
property
value
source_observation_ids
reason
uncertainty
previous_version
status
```

实际：

```
belief_count = 29
superseded = 28
current = belief_29
```

旧位置没有删除：

```
belief_1 ... belief_28 status=superseded
```

这是真实的版本链，不是覆盖。

但：

```
每个 bbox 变化都生成新 belief
没有语义层面的“物体移动”判断
```

---

## 5. 人脸身份独立验证（后续补充）

为了区分“同一前景”与“同一人”，又用生产环境已有的 InsightFace `buffalo_s` 对同一批真实关键帧做独立 face embedding。

结果：

```
frames = 30
face detections = 30
person_001 = 24
person_candidate = 6
cosine range = [0.114, 1.000]
```

其中人工可见性标注显示部分帧脸部不可见；face detector 仍可能输出低分框，因此 face-only 结果不能直接当作身份真值。

这说明：

```
即使改用 face embedding，
身份仍然发生大量候选分裂
```

没有人工身份真值，不能判断是：

- 同一人姿态/模糊导致 embedding 变化；
- 有第二个人；
- 模型误检。

因此 face 结果只作为**独立证据**，不能作为身份成功的证明。

但把 face embedding 作为辅助特征，与前景 bbox/外观一起使用时，实际轨迹变为：

```
track_count = 1
object_001 = 29
id_switches = 0
false_splits = 0
false_merges = 0
```

这说明：

```
face-only 仍然分裂；
foreground + HSV + face 的融合，在单个真实序列上保持了一致身份。
```

仍不能外推为所有场景稳定。

---

## 6. D01–D12 实际结果

### D01 连续真实观察

前 10 帧，`user_messages=0`。

thought：

```text
一段真实观察没有检测到前景实体，另一段检测到了前景实体。
这可能是遮挡或离开视野，但也可能是检测失败；
我没有连续中间帧，不能确认物体是否持续存在。
它是否只是被挡住了？
```

来源：

```json
["ep_1","ep_3"]
```

**部分实现**：真实 observation 进入认知，但仍是 occlusion hypothesis 模板。

### D02 移动后身份保持

```
tracks = 1
object_001 = 29
bbox_changes = 29
```

对人工真值：

```
id_switches = 0
false_splits = 0
false_merges = 0
```

**部分实现**：单个真实序列上身份保持；  
但没有 bbox 真值，也没有遮挡/相似物体。

### D03 遮挡

```
missing_frames = 1
```

只有 1 帧无前景。

**不足**：不能构成遮挡序列。

### D04 belief 版本

```
belief_count = 29
superseded = 28
current = belief_29
current.object_id = object_001
```

**已实现（版本链）**，但同时暴露了 ID 分裂。

### D05 旧认识保留

`belief_1` 仍保留：

```
status=superseded
value=旧 bbox
previous_version=null
```

每个新 belief 还包含：

```
statement
supporting_evidence
conflicting_evidence
revision_reason
```

**部分实现**：版本和证据字段已经存在，但“语义修正”仍然是 bbox 变化驱动。

### D06 内部状态影响

高 uncertainty 与低 uncertainty：

```json
"different": true
```

高不确定性 thought 追加：

```
我现在更倾向于把差异视为检测/遮挡的不确定性
```

低不确定性 thought 追加：

```
我暂定倾向于同一物体发生了位置变化
```

**部分实现**：状态改变了解释文字和证据选择；  
但不是完整的认知结构变化，也不是行为因果。

### D07 身份真值

人工标注：

```
一个真实人物 person_001，30 帧中都在场
face visible = 20
```

预测：

```
track_count = 1
object_001 = 29
id_switches = 0
false_splits = 0
false_merges = 0
```

**部分验证**：身份在单个真实序列上与人工标注一致。  
但 bbox 仍是检测器输出，不是独立 bbox 真值；  
没有受控遮挡/相似物体。

### D08 重启

```
episodes=10
thoughts=1
people=["alice"]
```

**部分实现**：对象级恢复。

### D09 冻结

```
x_before == x_after
```

**已实现**：冻结生效。

### D10 新问题

thought 含：

```text
它是否只是被挡住了？
```

**部分实现**：问题来自真实缺失/前景证据，但句式模板化。

### D11 实时界面

`live_demo.py` 已实现：

- 摄像头；
- object_id；
- bbox；
- 历史轨迹；
- 状态；
- 置信度；
- 快照。

但本报告没有在 GUI 中实际运行；生产摄像头可能被当前 CameraStream 占用。

**未验证**。

### D12 状态标记

```
identity = PARTIAL_VALIDATED
spatial_memory = PARTIAL
occlusion = PASS (Level A strict3)
revision = PARTIAL
```

---

## 7. E01–E12 状态

| 实验 | 状态 |
|---|---|
| E01 单物体连续跟踪 | **部分实现（单个真实人物序列，id_switches=0）** |
| E02 移动后身份保持 | **部分实现**（单序列；bbox 无真值） |
| E03 部分遮挡 | **未完成**（粉色顶部仍可见） |
| E04 完全遮挡/重现 | **通过（Level A，用户指定目标）**：41 帧缺失，5.6s 重现 |
| E05 相似物体干扰 | 未测试 |
| E06 离开视野再现 | **已实现（用户指定目标）** |
| E07 光照变化 | 未测试 |
| E08 视角变化 | 未测试 |
| E09 历史位置关联 | 部分实现（版本链） |
| E10 新证据修正旧认识 | 部分实现（bbox 版本 + 证据字段） |
| E11 内部状态差异 | 部分实现（解释文字变化） |
| E12 自主问题 | 部分实现（模板） |

---

## 8. 失败与限制

1. **没有物体真值**
   - 没有人工标注；
   - 不能计算身份准确率、ID 切换、错误重匹配。

2. **前景 bbox 不是物体**
   - 可能是人、衣物、相机变化；
   - 身份连续性可能是强制维持。

3. **遮挡样本不足**
   - 只有 1 帧无前景。

4. **没有相似物体测试**

5. **belief 是 bbox 版本**
   - 不是“同一物体移动”的语义认识。

6. **D06 状态影响失败**

7. **实时界面未验证**

8. **没有生产整合**

---

## 9. 与原始总纲

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 真实关键帧，但非连续视频 |
| 情绪由机制产生 | 无情绪标签 |
| 自主认识 | 有身份/空间版本；模板化 |
| 经历改变主体 | identity belief 变化 |
| 语言共同演化 | 未接 LLM |
| 社会化 | 未涉及 |
| LLM 定位 | 未使用 |

---

## 10. 下一阶段唯一优先任务

**建立带人工真值的固定物体连续视频实验，先验证 object_id 是否真的稳定。**

具体：

1. 固定摄像头，拍摄一个明确物体；
2. 人工标注每个关键帧的 bbox / object_id / 遮挡状态；
3. 记录移动、遮挡、离开、重现、相似物体、光照；
4. 计算：
   - ID switch；
   - false re-match；
   - occlusion recovery；
   - position error；
   - belief revision correctness；
5. 只有有真值，才能说身份模型有效。

当前“一个 foreground track”不能证明物体身份。

---

## 11. 结论

已实现：

```
真实关键帧身份记录
前景 + 外观 + InsightFace face embedding
真实受控摄像头捕获
用户指定粉色杯子 cup_001
杯子连续移动（409 采样帧）
杯子完全遮挡 41 帧后重新出现（strict3）
固定目标 ID 无切换
空间 belief 版本
旧版本保留
冻结状态
live view / cup view
```

部分实现：

```
用户指定目标跟踪
空间记忆
认识修正
内部状态解释差异
```

失败/未验证：

```
自主物体身份（3 tracks / 12 switches）
相似物体
光照/视角
独立 bbox 真值
实时界面的人工验收
```

当前能证明：

```
在用户指定一个粉色杯子后，
固定目标跟踪可以在真实视频中维持 ID，
并能检测完全遮挡、离开视野与重新出现。
```

不能证明：

```
主体自主发现并稳定识别任意物体
完整多物体物体恒存性
主观意识
```

---

## 13. 受控拍摄（后续补充）

在获得暂停 CameraStream 的授权后：

1. 调用 `/api/sensors/session` 停止连续流；
2. 确认 `camera_active=False, stream_active=False`；
3. 使用 `cv2.VideoCapture(0, CAP_DSHOW)` 成功打开独立摄像头；
4. 由研究负责人实际放入一个粉色杯子，并按屏幕英文指令操作；
5. 拍摄：
   - `demo_logs/controlled2.mp4`
   - `demo_logs/occlusion.mp4`
   - `demo_logs/reappear.mp4`

### 13.1 连续杯子序列

`controlled2.mp4`：

- 409 个采样帧；
- HSV 粉色杯子检测 409/409；
- bbox 变化 345 次；
- 用户指定目标 `cup_001`；
- 固定目标跟踪：0 次 ID switch（这是 level A，用户指定目标）。

但同一序列用**自主 IdentityManager**：

```
tracks = 3
object_001 = 86
object_002 = 321
object_003 = 2
id_switches = 12
```

所以：

```
用户指定目标跟踪 = 部分成功
自主物体身份发现 = 失败
```

### 13.2 消失/重新出现

`reappear.mp4`：

- 150 个采样帧；
- 检测到 130 帧；
- 缺失 20 帧；
- `out_of_view` 17 帧；
- 消失约从 frame 258 到 296；
- frame 298 重新出现；
- 目标 ID 保持 `cup_001`（用户指定目标）。

这证明：

```
真实视频中物体离开视野，再出现
```

但这是**目标固定 ID**，不是自主 re-ID。

### 13.3 完全遮挡

`occlusion.mp4`：

- 粉色杯盖/顶部仍然可见；
- HSV 检测 200/200；
- 没有完整遮挡。

因此：

```
完全遮挡 = 未完成
```

### 13.4 未完成

- 第二个相似杯子：未拍摄；
- 光照变化：未验证；
- 视角变化：未验证；
- 独立 bbox 真值：未标注；
- 自主多物体身份：失败（3 tracks / 12 switches）。

拍摄结束后已恢复生产 CameraStream：

```
camera_active=True
stream_active=True
```

### 13.5 严格遮挡重拍

`strict_occlusion.mp4` 失败后，又用浏览器引导拍摄了：

```
demo_logs/strict3.mp4
```

实际：

```
总帧数 = 421
采样帧 = 210
检测到 = 169
缺失 = 41
out_of_view = 38
第一次缺失：frame 30 / 1.5s
最后一次缺失：frame 110 / 5.5s
重新出现：frame 112 / 5.6s
目标 ID：cup_001
id_switches = 0
```

关键帧 60/23s 画面中杯子被黑色不透明物体完全盖住，没有粉色可见。

因此：

```
完全遮挡 = 通过（Level A，用户指定目标）
重新出现 = 通过
固定目标身份连续 = 通过
```

但必须保留：

```
autonomous_identity = FAILED（3 tracks / 12 switches）
bbox_ground_truth = false
similar_objects/lighting/viewpoint = NOT TESTED
```

### 13.6 人工标注界面

已实现：

```
http://127.0.0.1:8796/
```

- 41 个真实视频帧；
- 画框；
- object_id；
- visibility；
- occlusion_state；
- 保存 `demo_logs/manual_annotations.json`。

当前尚未完成人工 bbox 标注，因此：

```
bbox_ground_truth = false
```

---

## 14. 产物

- `experiments/p0_2_11_object_identity/identity.py`
- `vision_identity.py`
- `face_identity.py`
- `run_identity.py`
- `live_demo.py`
- `live_view.py`
- `capture_controlled.py`
- `capture_controlled2.py`
- `capture_occlusion.py`
- `capture_reappear.py`
- `cup_identity.py`
- `cup_target_tracker.py`
- `run_cup_demos.py`
- `cup_ground_truth.py`
- `run_reappear.py`
- `process_controlled.py`
- `make_ground_truth.py`
- `evaluate_identity.py`
- `demo_logs/identity_observations.json`
- `demo_logs/face_identity.json`
- `demo_logs/ground_truth.json`
- `demo_logs/identity_eval.json`
- `demo_logs/run_identity.json`
- `demo_logs/identity_live_final.png`
- `demo_logs/controlled2.mp4`
- `demo_logs/occlusion.mp4`
- `demo_logs/reappear.mp4`
- `demo_logs/strict_occlusion.mp4`
- `demo_logs/strict_occlusion_cup_tracker.json`
- `demo_logs/strict_occlusion_capture.json`
- `demo_logs/strict3.mp4`
- `demo_logs/strict3_cup_tracker.json`
- `demo_logs/strict3_eval.json`
- `demo_logs/run_strict3.json`
- `demo_logs/controlled_cup_tracker.json`
- `demo_logs/controlled_cup_identity.json`
- `demo_logs/reappear_cup_tracker.json`
- `demo_logs/run_cup_demos.json`
- `demo_logs/run_reappear.json`
- `demo_logs/cup_identity_eval.json`
- `demo_logs/cup_ground_truth.json`
- `cup_view.py`
- `annotate_server.py`
- `extract_frames.py`
- `annotation_frames/frame_000.jpg ... frame_040.jpg`
- `demo_logs/manual_annotations.json`（尚未产生）
- `demo_logs/cup_view.png`

生产代码、配置、数据、模型均未修改。
