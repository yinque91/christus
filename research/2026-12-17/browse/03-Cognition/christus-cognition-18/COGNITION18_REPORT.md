# CHRISTUS-COGNITION-18 — Qwen3-VL 部署与视觉理解报告

日期：2026-11-28
服务：`http://127.0.0.1:8765`
PID：4640
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
语言模型：Qwen3.5-9B-Q4_K_M，16 GPU layers
视觉模型：Qwen3-VL-4B-Instruct-Q4_K_M + mmproj-Q8_0

## 1. 兼容性检查

- llama.cpp 后端：`0.7.0-dev (build 36e36e6)`，Vulkan 2.64；
- `llama-server --help` 支持：
  - `--mmproj`
  - `--mmproj-offload`
  - `--image-min-tokens` / `--image-max-tokens`
- 同目录存在 `mtmd.dll`；
- `mtmd.dll` 内含 `qwen3vl` 架构字符串；
- 因此当前 llama.cpp 具备 mmproj/mtmd 与 Qwen3-VL 架构支持的构建条件。

## 2. 下载与完整性

仅下载两个文件，没有下载整个仓库：

```text
D:\Christus_Models\Qwen3-VL-4B-Instruct\
  Qwen3VL-4B-Instruct-Q4_K_M.gguf
  mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf
```

实际大小：

```text
main:   2,497,281,664 bytes
mmproj:   453,974,304 bytes
```

SHA256 与官方 LFS OID 一致：

```text
main:
66358CB18BB6B3B1B6675AA412C7A88EF01D228F481184D13668E5201C730A0A

mmproj:
30BA2C7DD3127A4561B6CBA9D13D0F711C91BDB38742E2F56D73C8CB596BD06D
```

许可证：官方模型卡为 Apache-2.0。

## 3. 模型切换

新增 `christus_hybrid_local/vision_engine.py`：

- 使用同一 llama.cpp 二进制；
- 参数：`-m main --mmproj mmproj -c 4096 -ngl 99 --mmproj-offload`；
- 启动视觉服务在端口 8767；
- 分析完成后关闭视觉服务；
- 重启 Qwen3.5-9B 文本服务；
- 同一 `HybridSession`、UnifiedState、Memory 未重建。

实际执行：

```text
停止文本 engine
→ 加载 Qwen3-VL（日志：loaded multimodal model）
→ 分析已有图像
→ 关闭视觉 engine
→ 重启 Qwen3.5-9B
→ 服务恢复 health=200
```

当前：

```text
language_source=local-cognitive-engine
step=578
autonomy.running=true
qwen_calls=1
```

## 4. 真实图像理解

使用 COGNITION-16 已保存的图像，没有重新采集：

```text
observation_id: obs_f718112f48
image: state/observations/obs_20261128_123855_7dd896.jpg
```

实际视觉模型响应已保存：

```text
state/vision_model_responses/vision_1795843083.json
```

解析结果：

- scene: 室内
- environment: 宿舍
- objects: 6
- spatial_relations: 4

对象候选：

```text
人（person）
床（上下铺、金属框架、木质床板）
书架（摆放书籍、杂物）
衣物（挂衣架、白色）
椅子（黄色）
手机（被手持）
```

空间关系候选：

```text
人 坐在 椅子
人 在 床下方
衣物 挂在 床架
书架 在 床下方
```

这些是 **model_inferred** 的视觉候选，不是身份识别结果，也不是已验证事实。  
没有进行人脸身份识别；没有推断敏感属性。

## 5. 视觉结果进入 Memory

已写入：

```text
memory_id: mem_6e12524aadba
status: model_inferred
source: model
subject_key: 视觉观察
```

`UnifiedState.last_vision_understanding` 保存：

- observation_id；
- image；
- response_file；
- parsed objects/relations；
- model/mmproj 名称；
- status=model_inferred。

原始 observation memory 仍保留：

```text
mem_7538cd96fb10
status=directly_observed
```

## 6. 不确定性

视觉模型对所有对象自报 `uncertainty=0.0`。  
这不等于校准正确率；报告不把它当作事实置信度。

当前没有：

- bounding box；
- 对象跟踪；
- 连续帧比较；
- 对象级 concept；
- 视觉关系进入概念图。

## 7. 主体自主观察

- `vision.enabled=false`；
- 分析由用户/API 显式触发；
- `observe:visual` 候选路径存在，但本轮没有 Subject 自主观察；
- 没有连续录制；
- 没有绕过授权。

## 8. C15 推论

当前 `inferences=3`，但：

```text
last_inference_use = null
```

视觉分析没有自然检索这些推论，也没有制造使用记录。

## 9. 当前服务状态

```text
step=578
autonomy.running=true
qwen_calls=1
vision.enabled=false
vision.semantic_model=Qwen3VL-4B-Instruct-Q4_K_M.gguf
last_observation=obs_f718112f48
last_vision_understanding=present
```

## 10. 尚未实现

- 对象候选没有自动形成 concept；
- 没有连续观察/对象跟踪；
- 没有对同一对象跨时间比较；
- 没有把视觉对象与已有概念/推论链接；
- 没有真实视觉经验修正知识；
- 没有验证 VLM 识别准确率；
- 没有 Subject 自主选择观察；
- 没有隐私授权 UI；
- 没有多人/他人隐私策略。

## 11. 结论

**视觉模型已实际部署、加载、分析真实图像并返回结构化结果；模型切换和文本服务恢复成功。**

当前完成：

```text
VLM 已部署
图像已输入
VLM 已返回结果
对象候选已识别
视觉结果已进入 Memory
```

尚未完成：

```text
对象概念化
视觉关系进入概念体系
后续认知使用
经验修正
Subject 自主观察
```
