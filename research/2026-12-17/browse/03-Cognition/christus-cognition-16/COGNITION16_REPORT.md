# CHRISTUS-COGNITION-16 — 真实摄像头接入与视觉能力状态

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：17232
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. 模型实际视觉能力

检查结果：

- 当前 Qwen3.5-9B-Q4_K_M 是 **GGUF 文本模型**；
- 模型目录没有 `mmproj`/视觉投影文件；
- 当前环境没有 `torch`、`transformers`；
- 没有找到可用的 Qwen-VL / LLaVA / 其他本地视觉语言模型；
- 仅有 `MOSS-Image-SFT-Q4_K_S.gguf`，但它是图像生成模型，不能当作图像理解模型；
- 因此当前 Qwen **不能直接读取摄像头图像**。

没有静默下载新模型。

## 2. 摄像头接入

环境检查：

```text
cv2 5.1.0
camera 0: opened=True, read=True, 640x480
camera 1: opened=True, read=True, 1280x720
```

新增 `christus_hybrid_local/vision.py`：

- 按需打开真实摄像头；
- 默认 `enabled=False`；
- 必须显式 enable 才能 capture；
- 保存 JPEG 原始帧；
- 记录采集时间、分辨率、BGR 均值、亮度、清晰度、与上一帧运动差；
- 不伪造图像、不使用合成帧。

API：

```text
GET  /api/vision/status
POST /api/vision/enable
POST /api/vision/capture
POST /api/vision/disable
```

只允许 `127.0.0.1` 控制摄像头。

## 3. 实际真实图像观察

本轮实际执行：

```text
enable → capture → disable
```

结果：

```text
observation_id: obs_f718112f48
width: 640
height: 480
path: christus_platform/state/observations/obs_20261128_123855_7dd896.jpg
file size: 99064 bytes
brightness: 133.4
sharpness: 259.13
motion_from_previous: 0.0
objects: []
semantic_model: null
memory_id: mem_7538cd96fb10
```

图像文件真实存在，并已本地保存。

摄像头已经重新禁用：

```text
vision.enabled = false
```

该帧包含个人生活场景；没有做人物识别、身份推断或持续录制。

## 4. 视觉与知识整合

当前只完成：

```text
raw image
→ direct_observation memory
→ self_state.last_observation
```

没有完成：

```text
对象识别
→ 对象属性
→ 空间关系
→ concept
→ concept relation
```

原因：没有本地视觉语言模型。  
因此 `objects=[]`、`semantic_model=null`，没有把任何标签写成现实事实。

## 5. 来源区分

- 原始图像：`direct_observation`；
- 亮度/清晰度/运动：对真实像素的测量；
- 对象/场景语义：**不存在**，没有模型生成；
- Qwen 文本知识：本轮没有用于解释图像；
- `model_prior` 与本轮图像没有混淆。

## 6. 主体是否自主选择观察

**没有。**

本轮摄像头由用户/接口显式 enable 和 capture，不是 Subject 自己决定观察。

当前 `GoalGenerator` 没有 `observe` 执行路径；没有伪造“主体主动观察”。

## 7. C15 推论是否被使用

当前：

```text
last_inference_use = null
```

也就是说，C15 的推论虽然已持久化，但本轮视觉观察没有自然检索它们。  
没有人为制造推论使用记录。

## 8. 当前真实服务状态

```text
step=577
autonomy.running=true
qwen_calls=0
vision.enabled=false
last_observation=obs_f718112f48
```

`knowledge_revisions` 仍为 0。  
D:\Christus_Knowledge 为空。

## 9. 尚未实现

- 本地视觉语言模型 / 图像理解；
- 对象、属性、空间关系识别；
- 连续观察与对象跟踪；
- Subject 自主决定观察方向；
- 视觉经验修正概念；
- 推论在视觉任务中被实际检索；
- 隐私授权 UI（目前只有 API 状态与显式开关）；
- 人物/他人隐私保护策略的完整实现。

## 10. 结论

摄像头已经真实接入，并成功采集、保存了一帧真实图像；采集后已关闭。

但当前没有本地视觉理解模型，所以只能形成**原始视觉证据**，不能形成对象概念或
世界关系。不能把“摄像头可用”或“图像已保存”等同于 Christus 已经理解现实。
