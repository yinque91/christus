# CHRISTUS-COGNITION-17 — 视觉理解缺口与观察路径

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：35772
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`

## 1. 本地视觉模型检查结果

实际检查：

```text
llama-server: llama.cpp 0.7.0-dev (build 36e36e6), Vulkan 2.64 后端
GPU: NVIDIA GeForce RTX 5060 Laptop, 8191 MiB total
当前空闲显存: 约 2836 MiB（Qwen3.5-9B 已占用）
Python: 3.12 x64
cv2: 5.1.0
torch: 未安装
transformers: 未安装
mmproj: 未找到
```

本地模型：

```text
Qwen3.5-9B-Q4_K_M.gguf      5.68 GB（纯文本）
MOSS-Image-SFT-Q4_K_S.gguf  3.46 GB（图像生成，不是图像理解）
```

结论：

- 当前 Qwen 不能读取图像；
- 没有 mmproj/视觉投影；
- 没有可用的本地视觉语言模型；
- 不能用 MOSS-Image 冒充 VLM；
- 未下载任何新模型。

## 2. 建议的视觉模型方案（待用户批准）

不静默下载。建议优先验证：

### 方案 A：Qwen3-VL-4B-Instruct GGUF

- 类型：本地 VLM，图文输入；
- 量化：Q4_K_M + 对应 mmproj；
- 预计权重：约 3–4 GB；
- 预计 mmproj：约 0.5–1 GB；
- 显存：建议 6–8 GB；当前 8 GB 卡可运行，但需要与 9B 文本模型**分时加载**；
- 后端：llama.cpp（需确认当前 2.64 构建包含该架构）；
- 许可：需以官方模型卡为准（Qwen 系列通常 Apache-2.0，部署前核对）；
- 协作：VLM 生成结构化视觉候选；Qwen3.5-9B 负责语言解释；两者不同时占用 GPU。

### 方案 B：Qwen2.5-VL-7B-Instruct GGUF

- 预计权重：约 5–6 GB；
- mmproj：约 1.2–1.5 GB；
- 8 GB 显存较紧，需要 CPU offload 或更低量化；
- 能力更强，但部署风险比 4B 高。

### 方案 C：其他小型 VLM

只有在本地 llama.cpp 已明确支持、许可证允许、mmproj 完整时再考虑。

**以上文件大小/显存为估算，需在下载前核对官方 manifest。**
**未获批准前不会下载。**

## 3. 摄像头与授权

`vision.py` 现在：

- 默认 `enabled=False`；
- `enable` 创建限时授权：`authorized_until`、`frames_remaining`；
- capture 同时检查 enabled、时间、帧预算；
- 用完后自动关闭；
- 单次授权默认 1 帧、300 秒；
- 没有连续后台录制；
- 不支持人脸识别或敏感属性推断。

API：

```text
GET  /api/vision/status
POST /api/vision/enable
POST /api/vision/capture
POST /api/vision/disable
```

当前：

```text
enabled=false
authorized_until=0
frames_remaining=0
```

## 4. 真实图像证据

COGNITION-16 实际采集并保存：

```text
observation_id: obs_f718112f48
path: christus_platform/state/observations/obs_20261128_123855_7dd896.jpg
640x480; 99064 bytes
brightness=133.4
sharpness=259.13
memory_id=mem_7538cd96fb10
```

`last_observation` 仍保留在 UnifiedState。  
该帧包含个人生活场景；没有做人物识别、身份推断或持续录制。

## 5. 当前视觉整合程度

已完成：

```text
摄像头 → 原始 JPEG → direct_observation memory
→ UnifiedState.last_observation
```

未完成：

```text
VLM 调用
→ 对象候选
→ 属性候选
→ 空间关系候选
→ concept
→ 概念关系
```

因此：

```text
semantic_model=null
objects=[]
```

没有把任何视觉标签写成事实。

## 6. Subject 自主观察路径

新增：

- `session.observe()`；
- `GoalGenerator` 的 `observe:visual` 候选；
- 只有 `vision_authorized_until` 有效时才生成；
- Subject 可以忽略该候选而 WAIT；
- 授权过期/帧预算用完自动关闭。

本轮没有 Subject 自主观察；`vision.enabled=false`。

## 7. C15 推论在视觉任务中的使用

当前：

```text
last_inference_use = null
```

已有 3 条 inference，但本轮视觉观察没有自然检索它们。  
没有人为制造推论使用记录。

## 8. 当前真实运行状态

```text
step=579
autonomy.running=true
qwen_calls=1
vision.enabled=false
last_observation=obs_f718112f48
inferences=3
knowledge_revisions=0
```

D:\Christus_Knowledge 仍为空。

## 9. 尚未实现

- 本地 VLM 下载/部署/验收；
- 图像对象识别；
- 属性与空间关系；
- 连续观察、对象跟踪；
- 视觉经验形成/修正概念；
- 推论在视觉任务中实际使用；
- 完整隐私授权 UI；
- 真实视觉理解能力。

## 10. 结论

摄像头和原始图像采集是真实的；当前模型没有视觉能力，因此没有伪造任何对象识别。

视觉理解要进入下一步，必须先由用户批准并部署一个经实际验证的本地 VLM
（建议优先 Qwen3-VL-4B-Instruct GGUF + mmproj，与 9B 文本模型分时使用）。

在此之前，Christus 只能保存原始视觉证据，不能宣称已经理解现实世界。
