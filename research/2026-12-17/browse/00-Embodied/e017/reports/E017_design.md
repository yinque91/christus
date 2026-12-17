# E017 具身大脑：JEPA 视觉 + 内心状态 + 本地对话

日期：2026-11-01
目录：`embodied-lab/e017/`

## 1. 架构

```
屏幕/图片 → 32×32 视觉 → JEPA 编码器（3 层卷积 + 32 维潜表征）
      → 线性探针（颜色 4 类 / 形状 3 类）→ 文字描述
内心状态：e（快，警觉）、θ（慢，风险敏感度），按总纲 FSD-1 更新
      → 写进对话系统的“当前内部状态”
对话：本地 LM Studio deepseek-r1-0528-qwen3-8b（enable_thinking=false）
语音：Windows SAPI（zh-CN Huihui）合成；zh-CN DictationGrammar 识别
```

## 2. JEPA 训练（本地、无预训练权重）

- 数据：程序生成的 32×32 彩色形状场景（红/绿/蓝/黄 × 方块/圆/三角，随机位置）；
- 目标：编码 `z=E(x)`，预测器 `P(z1)` 预测增强视图的 `E(view2)`（stop-grad），
  另加颜色/形状分类头联合训练（JEPA 表征 + 可用语义）；
- 结果：5 轮训练后线性探针 **颜色 1.00、形状 0.999**；
- 说明：这不是 V-JEPA/I-JEPA 预训练模型（HF 不可达），是本地 JEPA 类小模型；
  只能识别训练分布内的合成形状，不能理解自然照片。

## 3. 语音

- 合成：SAPI `Microsoft Huihui Desktop`（zh-CN），可用；
- 识别：`MS-2052-80-DESK`（zh-CN）+ DictationGrammar，8 秒窗口；
  实测 3 秒静音返回空（没有麦克风输入时正常），**未在真实说话下验证**。

## 4. 内心活动

- `e ← clip(0.8·e + 0.5·d + 0.2·surprise)`，`θ ← clip(θ + 0.5·(e·d + 0.1·surprise − 0.005θ))`
- 对话每轮更新；`describe()` 输出“平静/有点紧张/警觉”；
- 这是功能性内部状态（数值 + 行为影响），不是主观感受。

## 5. 第一次对话（已跑通）

见 `E017_first_conversation.md`。流程：截屏/图片 → JEPA 描述 → 内部状态 → LLM 回复 → SAPI 朗读。

## 6. 限制（诚实）

- 视觉是合成数据小模型，**不能声称理解自然图像**；
- 无摄像头采集（没有 cv2/PIL），用的是屏幕截图或本地图片；
- STT 未用真实语音验证；若无麦克风/识别失败，退回键盘输入；
- 对话依赖 LM Studio 本地模型，偶发空回复，已有重试+兜底；
- “内心活动”是可计算的内部状态，不等于情绪体验。

## 7. 运行

```powershell
cd embodied-lab\e017
$py = "..\..\venvs\jepa\Scripts\python.exe"
& $py -m src.brain --demo        # 固定演示
& $py -m src.brain               # 交互：回车=语音 8 秒，或直接打字
& $py -m src.brain --image 路径  # 看一张图
```
