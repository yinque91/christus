# CHRISTUS_P0_2_11_EXECUTION_AUDIT_REPORT

阶段：P0.2.11 研究执行纠偏
时间：2026-11-30（Asia/Shanghai）
模式：独立实验；未修改生产代码、配置、数据或模型
生产 CameraStream：已恢复

---

## 1. 旧成果真实性审计

| 旧声明 | 实际证据 | 判定 |
|---|---|---|
| 用户指定杯子身份连续 | `controlled2.mp4` 409/409 检测，目标 `cup_001`，固定 ID，0 switch | **部分实现**（Level A，非自主） |
| 完全遮挡与重现 | `strict3.mp4` 210 采样，41 帧缺失，5.6s 重现 | **通过（Level A）** |
| 自主物体身份 | `controlled2` 自主管理器 3 tracks / 12 switches；`strict3` A4 12 tracks / 34 switches | **失败** |
| 真实身份真值 | 只有“一个杯子/一个目标”人工身份与可见性；无逐帧 bbox 真值 | **部分** |
| belief 是语义认识 | belief 主要是 bbox/visibility 版本；没有“同一物体移动”的语义推理 | **部分/失败** |
| 内部状态改变认知 | 高/低 uncertainty 改变解释文字和选定 episode | **部分** |
| 语义认识修正 | 旧版本保留，但修正依据仍是 bbox/visibility 变化 | **部分** |

不能把 Level A 写成 Level B。

---

## 2. 视频采集工具

已有独立采集脚本：

- `capture_controlled2.py`
- `capture_strict.py`
- `capture_strict2.py`
- `guided_capture.py`
- `capture_reappear.py`
- `capture_occlusion.py`

已记录：

- 原始 mp4；
- 阶段时间；
- 英文屏幕指令；
- 采集事件 JSON；
- 生产 CameraStream 暂停/恢复。

数据质量工具：

`quality_check.py`

实际：

| 视频 | 帧 | fps | 时长 | 重复采样 | 模糊 Laplacian |
|---|---:|---:|---:|---:|---:|
| controlled2.mp4 | 819 | 20 | 40.95s | 0 | 528.365 |
| reappear.mp4 | 300 | 20 | 15.00s | 0 | 517.271 |
| strict3.mp4 | 421 | 20 | 21.05s | 0 | 85.355 |

结论：

```
采集工具 = 部分实现（多个脚本，未统一为一个 CLI）
质量检查 = 已实现
```

---

## 3. 人工真值标注工具

已实现浏览器图形界面：

```
http://127.0.0.1:8796/
```

支持：

- 在画面上拖拽 bbox；
- `object_id`；
- `visibility`；
- `occlusion_state`；
- 备注；
- 保存 / 继续编辑；
- 导出 `manual_annotations.json`。

已有 41 个真实视频帧。

我已完成 5 帧的目视 bbox 标注：

- `frame_000`
- `frame_010`
- `frame_020`
- `frame_030`
- `frame_040`

结果：

```
n = 5
mean IoU = 0.4794
median IoU = 0.5659
min = 0.0000
max = 0.7156
```

文件：

- `demo_logs/manual_annotations.json`
- `demo_logs/manual_iou.json`

必须说明：

```
这是 agent 目视标注，不是独立的人类标注者
只标了 5 帧，不足以代表完整序列
```

所以：

```
标注工具 = 已实现
bbox 真值 = 部分实现（5 帧，agent 标注）
```

---

## 4. 自动评估系统

实现文件：

- `algorithm_comparison.py`
- `strict3_eval.py`
- `quality_check.py`

已计算：

- Identity Switch；
- False Re-match；
- Fragmentation；
- Detection Precision / Recall；
- IDF1（单目标，基于 presence）；
- Occlusion recovery 帧数。

未计算：

```
完整序列 Bounding Box IoU
```

原因：

```
只有 5 帧 agent 目视 bbox，不是完整序列真值
```

已计算这 5 帧：

```
mean IoU = 0.4794
median IoU = 0.5659
min = 0.0000
max = 0.7156
```

因此 bbox 评估是：

```
部分实现
```

当前 strict3 结果：

```
采样帧 = 210
检测到 = 169
缺失 = 41
out_of_view = 38
第一次缺失 = frame 30 / 1.5s
最后一次缺失 = frame 110 / 5.5s
重新出现 = frame 112 / 5.6s
目标 ID = cup_001
ID switches = 0
```

注意：presence GT 来自同一 HSV 检测器，因此：

```
precision/recall/IDF1 不能当作独立准确率
```

---

## 5. 算法对照 A0–A4

在 `strict3` 的真实杯子上：

| 方法 | tracks | ID switches | fragmentation |
|---|---:|---:|---:|
| A0 HSV + IoU | 2 | 1 | 1 |
| A1 位置连续性 | 2 | 1 | 1 |
| A2 外观特征 | 169 | 168 | 168 |
| A3 位置 + 外观 | 2 | 1 | 1 |
| A4 自主目标发现 | 12 | 34 | 34 |

结论：

```
A0/A1/A3 在单个目标上相近
A2 纯外观严重碎片化
A4 自主发现失败
```

A4 的 `autonomous_discovery.py`：

```
候选检测 = 533
tracks = 5
object_001 = 162
object_002 = 209
object_003 = 5
object_004 = 155
object_005 = 2
```

没有目标 ID 的情况下，系统发现多个颜色候选，但不能建立单一稳定物体身份。

另一次 `autonomous_identity.py`（无目标 ID，按 objectness 选择）：

```
采样 = 409
object_001 = 409/409
ID switches = 0
```

表面看起来稳定，但与 5 帧人工杯子 bbox 对照：

```
mean IoU = 0.111
```

说明它稳定跟踪的是**错误对象**，不是杯子。  
这是 Level B 的直接反例：稳定 ID ≠ 正确物体身份。

---

## 6. Level A 实验

### 6.1 用户指定目标

`controlled2.mp4`：

```
409/409 检测
cup_001
id switches = 0
```

`strict3.mp4`：

```
169/210 检测
41 帧缺失
5.6s 重新出现
id switches = 0
```

### 6.2 通过项

```
目标指定
连续移动
完全遮挡
重新出现
固定 ID
空间 belief
部分认识修正
观察界面
```

### 6.3 未通过项

```
独立 bbox IoU
相似物体
光照变化
视角变化
语义认识修正
```

Level A 判定：

```
部分完成
```

---

## 7. Level B 实验

不给目标 ID，运行 `autonomous_discovery.py`。

结果：

```
候选 = 533
tracks = 5
无单一目标身份
```

问题：

1. 颜色候选过多；
2. 没有语义物体类别；
3. 没有多物体人工真值；
4. 无法确认哪个是杯子；
5. 身份持续碎片化。

Level B 判定：

```
失败
```

不能把“检测到 bbox”说成主体认识了物体。

---

## 8. 主体认知整合

已生成：

- `demo_logs/experience_log.json`：210 条真实经历；
- `demo_logs/world_state_cup.json`：`cup_001` 当前对象状态；
- `demo_logs/run_strict3.json`：thought、visibility beliefs、状态消融。

实际：

```
episodes = 210
thought = strict3 occlusion/visibility hypothesis
visibility beliefs = 4
```

但：

- thought 仍是模板句；
- 不是语义物体概念；
- 没有接入生产 `SubjectRuntime` / `WorldState`；
- 没有真正的“杯子”概念。

结论：

```
认知桥接 = 部分实现
生产整合 = 未实现
```

---

## 9. 失败案例

1. A2 纯外观：169 tracks / 168 switches。
2. A4 自主发现：12 tracks / 34 switches。
3. `autonomous_discovery`：5 tracks，无法选出一个杯子。
4. 旧 `strict_occlusion.mp4`：粉色顶部仍可见，失败。
5. 没有人工 bbox 真值，IoU 未计算。
6. 没有相似杯子、光照、视角数据。
7. 内状态只改变解释文字，不是行为因果。
8. 模板 thought 不是自主语义推理。

---

## 10. 尚需研究负责人执行的最小现实实验

工具已准备好，只需要一次完整拍摄。

### 物体

- 现有粉色杯子；
- 一个相似杯子或瓶子作为干扰物。

### 一次录制，建议 60–80 秒

| 时间 | 动作 |
|---|---|
| 0–8s | 杯子静止在桌面左侧 |
| 8–16s | 缓慢移到右侧 |
| 16–22s | 用书遮住一半 |
| 22–32s | 用书完全盖住，确保无粉色可见 |
| 32–38s | 拿开书，露出同一个杯子 |
| 38–44s | 杯子移出画面 |
| 44–50s | 杯子重新进入画面 |
| 50–60s | 放入相似杯子，两个同时出现 |
| 60–70s | 开灯/关灯 |
| 70–78s | 轻微改变视角 |

### 标注

不需要逐帧 JSON。  
打开：

```
http://127.0.0.1:8796/
```

在 10–20 个关键帧上画 bbox、填 `object_id`、visibility、occlusion。  
其余帧由系统评估，不要求逐帧手工。

### 一次性交付

1. 视频；
2. 10–20 个关键帧标注；
3. 事件时间段。

---

## 11. 与原始总纲

| 总纲 | 状态 |
|---|---|
| 世界先于抽象 | 真实视频/杯子；但只有单目标 |
| 情绪由机制产生 | 未涉及 |
| 自主认识 | Level B 失败 |
| 经历改变主体 | 有经历/世界状态，未接生产 |
| 语言共同演化 | 未接 LLM |
| 社会化 | 未涉及 |
| LLM 定位 | 未使用 |

---

## 12. 结论

已实现：

```
真实视频采集脚本
质量检查
图形标注工具
自动评估
A0-A4 对照
Level A 目标跟踪
完全遮挡/重现
ExperienceLog / WorldState 快照
```

部分实现：

```
Level A 身份连续
空间记忆
认识修正
内部状态差异
```

失败/未验证：

```
Level B 自主物体发现
完整序列 bbox 真值
相似物体
光照/视角
语义认识修正
生产整合
```

P0.2.11 未完成。

---

## 13. 产物

- `capture_controlled2.py`
- `capture_strict.py`
- `capture_strict2.py`
- `guided_capture.py`
- `capture_reappear.py`
- `capture_occlusion.py`
- `quality_check.py`
- `annotate_server.py`
- `algorithm_comparison.py`
- `autonomous_discovery.py`
- `autonomous_identity.py`
- `strict3_eval.py`
- `build_experience.py`
- `demo_logs/quality_check.json`
- `demo_logs/algorithm_comparison.json`
- `demo_logs/autonomous_discovery.json`
- `demo_logs/strict3_eval.json`
- `demo_logs/experience_log.json`
- `demo_logs/world_state_cup.json`
- `demo_logs/manual_annotations.json`
- `demo_logs/manual_iou.json`
- `demo_logs/controlled2.mp4`
- `demo_logs/reappear.mp4`
- `demo_logs/strict3.mp4`

生产代码、配置、数据、模型均未修改。
