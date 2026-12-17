# CHRISTUS-COGNITION-02 — 统一主体成长实现状态

日期：2026-11-27
服务：`http://127.0.0.1:8765`（`python -m christus_platform.server --autonomy`）
PID：22564
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers（24 层 OOM）

## 1. 当前真实运行状态

- 健康检查：200
- `language_source=local-cognitive-engine`（Qwen 已附着）
- `step=534`
- `autonomy.running=true, qwen_calls=0`
- 用户聊天与自主循环共用同一个 `HybridSession`、UnifiedState、memory DB、event DB、runtime lock。
- 自主循环在用户最后聊天 120 秒内 WAIT；这是计算空闲信号，不是真实在场识别。

## 2. 知识形成修改

`memory.py`：

- concepts / attributes / relations / evidence / knowledge_gaps；
- `upsert_concept` 保存 provenance、status、uncertainty、mastery、metadata；
- concept 同时写为可检索 semantic memory，保持 `model_inferred`；
- knowledge_gaps 增加 attempts / last_attempt，避免无新资料反复问；
- 新解答会 resolve 对应 gap；
- Qwen 拒答（“无法确定/不知道/证据不足”）不再写入 concept，只保留 gap。

`session.py`：

- Qwen 学习结果提取 attributes / relations；
- unresolved reply → 只写 knowledge gap；
- 成功概念 → `model_inferred`，不升级为 verified fact；
- 每次用户交流写入 `self_state.social_history`（用户表达、回复、动作、执行结果、来源、理解、不确定性）；
- 更新 self_observation / self_action / self_capability / self_limitation / self_feedback；
- 明确不伪造人类反馈，不把单次交流推断成稳定意图。

`autonomous.py`：

- 学习目标来自 concept、gap、disputed memory、prediction error、NeedState、
  active goals、社会经历；
- Qwen 可用性按实际 language.name 计数，平台 fallback 不计为 Qwen 调用；
- Qwen 时间窗预算；
- 已尝试目标不重复；gap attempts≥2 跳过；
- 无目标 WAIT。

## 3. 当前实际知识与经历（不能美化）

live unified memory 中仍有一条早期错误概念：

```text
name: 你好。请用一句话说明你现在能确定什么、不能确定什么。
summary: 你好。我在这里，会继续使用我们之前的对话历史。
status: model_inferred
mastery: 0.15
uncertainty: 0.7
```

它是 fallback/拒答期间产生的，**不是已掌握知识**。修复后的代码不会再从
这类回复生成 concept，但历史记录没有删除；后续应通过 evidence 修正/
标记 disputed，而不是把它当成事实。

live knowledge_gaps 仍保留若干早期重复问题；新代码会累计 attempts 并停止
无新资料重复询问，但旧 gap 的 attempts 为 0。

当前没有可报告的成功新知识学习结果。

## 4. 社会经验/自我模型

- `social_history` 已记录真实用户交流；
- 每次记录包含对方表达、主体回复、动作、执行结果、来源、理解、不确定性；
- `self_state` 字段持续更新；
- 没有伪造人类反馈；
- 只有少量交流，不能形成稳定他人模型或自我认识；
- 没有做 72 组或历史测试。

## 5. 情绪/记忆参与

- NeedState / AffectState / Event Appraisal 仍每轮更新；
- 学习目标评分读取 epistemic/coherence deficit、concept/gap、appraisal history；
- Affect 只做小幅 priority 调制，不直接决定事实真假或绕过权限；
- 未做行为因果对照，不能宣称情绪改变实际行动。

## 6. 学习来源

实际可用：

- 本地 Qwen3.5-9B（16 层）
- live unified memory（真实用户交流）
- 历史真实交互记录

未接入：

- 明确的本地书籍/资料目录
- 摄像头/实时视觉
- 授权图片/视频
- 用户明确授权的文件资料

没有把项目00/V-00 等实验数据并入 live unified memory。

## 7. 摄像头/现实感知

宿主仍阻断实时摄像头；没有接入真实视觉，没有用模拟帧。
WorldState 不包含真实视觉观察。不能宣称“通过视觉认识世界”。

## 8. 用户操作

```powershell
# 聊天
Invoke-RestMethod http://127.0.0.1:8765/api/chat -Method Post `
  -ContentType "application/json" -Body '{"text":"..."}'

# 暂停自主循环
Invoke-RestMethod http://127.0.0.1:8765/api/autonomy -Method Post `
  -ContentType "application/json" -Body '{"paused":true}'

# 停止
Ctrl+C 或结束 python -m christus_platform.server 进程
```

启动：

```powershell
$env:CHRISTUS_AUTONOMY="1"
$env:CHRISTUS_QWEN="1"
$env:CHRISTUS_QWEN_GPU_LAYERS="16"
python -m christus_platform.server --autonomy
```

## 9. 未完成/失败

- 用户离开后的实际学习尚未观察到：当前 autonomy qwen_calls=0，处于用户
  120s 窗口/无目标；不能宣称已学习。
- Qwen 早期回复被错误存为 concept；历史错误未删除，只是后续逻辑修复。
- 知识属性/关系仍可能为空；没有成功的新知识案例。
- 社会自我模型只有少量真实交互，不充分。
- 摄像头/视觉 NOT TESTED。
- 完整 Subject 重启/长期运行未验证。
- 用户聊天在自主 Qwen 调用期间可能等待 `SESSION.lock`；没有抢占式优先级。
- 24 GPU layers OOM；当前 16 层，不擅自增加。

## 10. 结论

统一主体服务已运行，用户聊天与自主循环共享同一 Session/State/Memory/Event；
知识结构、社会历史、Qwen 预算和目标生成已接入。

但“用户离开后成功学习新知识”“稳定社会自我模型”“真实视觉”尚未实现或
未观测。不能把 Qwen 文本、接口存在或本次运行等同于主体已经掌握知识。
