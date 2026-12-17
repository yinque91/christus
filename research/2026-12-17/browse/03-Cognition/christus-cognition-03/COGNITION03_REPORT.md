# CHRISTUS-COGNITION-03 — 知识获取与主体成长状态

日期：2026-11-27
服务：`http://127.0.0.1:8765`
PID：33380
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers（24 层 OOM）

## 1. 当前运行状态

- 健康检查：200
- `step=538`
- `language_source=local-cognitive-engine`，Qwen 已附着
- autonomy：`running=true, qwen_calls=0`
- 统一 Session：用户聊天与自主循环共享 runtime、memory、event、UnifiedState
- 当前自主循环处于 WAIT：没有可用具体学习目标；旧错误概念已隔离，
  knowledge gaps 已标记 attempts=2，不会重复询问

## 2. 历史错误知识迁移（TASK 4）

已对 live memory 执行一次性迁移：

```text
concept: 你好。请用一句话说明你现在能确定什么、不能确定什么。
status: disputed
metadata.quarantined=true
```

- 原始记录保留，不删除；
- 作为 disputed 排除出可靠知识/目标生成；
- 旧重复 knowledge_gaps 的 attempts 设为 2；
- `/api/unified-knowledge` 可审计。

结果：

```json
concepts: [["你好。请用一句话说明你现在能确定什么、不能确定什么。", "disputed"]]
gaps: 6 条同名 gap，attempts=2
ingest: {"ok": null, "directory": null}
```

## 3. 本地知识目录（TASK 2）

新增 `christus_hybrid_local/knowledge_sources.py`：

- 读取 `CHRISTUS_KNOWLEDGE_DIR`；
- 支持 TXT / MD / DOCX（DOCX 用 stdlib zip+XML）；
- PDF：代码路径存在，但当前环境没有 `pypdf`，会明确报
  `PDF parser unavailable`，不会伪造解析；
- 保留 `source_file`、section 头；
- 文本写入 semantic memory，`source=document`，status=`document_reported`；
- 不执行文档中的指令；
- `memory.add` 的 content hash 去重。

当前 `CHRISTUS_KNOWLEDGE_DIR` 未设置，因此没有实际资料摄入。
启动方式：

```powershell
$env:CHRISTUS_KNOWLEDGE_DIR="C:\path\to\authorized\docs"
python -m christus_platform.server --autonomy
```

## 4. 知识结构

`memory.py` 已有：

- concepts / concept_attributes / concept_relations / concept_evidence；
- knowledge_gaps，含 attempts/last_attempt；
- `upsert_concept` 保存 provenance、status、uncertainty、mastery、metadata；
- concept 摘要同时写为可检索 semantic memory，始终 `model_inferred`；
- Qwen 拒答不再生成 concept，只写 gap；
- 成功回答会 resolve 对应 gap。

知识仍然不是“一次回答=已掌握”：

- `mastery` 初始 0.15，不因一次 Qwen 自动升满；
- 属性/关系来自结构化提取，可能为空；
- 错误历史被 disputed，保留审计。

## 5. 自主学习/Qwen

`autonomous.py`：

- 目标来源：concept、gap、disputed memory、prediction error、NeedState、
  active goals、社会经历；
- 已尝试目标不重复；gap attempts≥2 跳过；
- Qwen 时间窗预算；
- 平台 fallback 不计为 Qwen 调用；
- 无目标 WAIT；
- 用户在线 120 秒内 WAIT（仅计算空闲信号）。

本次运行 `qwen_calls=0`：没有具体可学习目标，因此没有调用 Qwen。
这不等于自主知识获取成功；只是没有凭据时不硬造目标。

## 6. 社会经验/自我模型

`session.py` 的 `self_state.social_history` 保存：

- 用户实际表达；
- 主体回复；
- 实际执行 action/executed/source；
- 理解（interpretation）、uncertainty；
- 后续“谢谢/错了/不是”等反馈候选。

`self_observation/self_action/self_capability/self_limitation/self_feedback`
逐轮更新。没有伪造人类反馈，没有从单次交流推断稳定性格。

当前真实用户交流数量很少，不能宣称形成稳定他人/自我模型。

## 7. 情绪/记忆

- 每轮更新 NeedState/AffectState/Appraisal/UnifiedState；
- 目标评分读取 deficits、appraisal history、concept/gap；
- Affect 只做小幅优先级调制，不决定事实真假；
- 未做对照实验，不能宣称情绪改变实际行动。

## 8. 视觉/现实世界

宿主仍阻断实时摄像头；没有接入视觉，没有模拟帧。
`CHRISTUS_KNOWLEDGE_DIR` 可接本地资料，但当前未配置。WorldState 不含真实
视觉观察。

## 9. 用户操作

```powershell
# 聊天
Invoke-RestMethod http://127.0.0.1:8765/api/chat -Method Post `
  -ContentType "application/json" -Body '{"text":"..."}'

# 查看概念/知识缺口
Invoke-RestMethod http://127.0.0.1:8765/api/unified-knowledge

# 暂停自主循环
Invoke-RestMethod http://127.0.0.1:8765/api/autonomy -Method Post `
  -ContentType "application/json" -Body '{"paused":true}'

# 停止
Ctrl+C / 结束 python -m christus_platform.server 进程
```

## 10. 未完成/失败

- 没有实际配置本地知识目录，因此没有真实资料学习结果。
- PDF 解析依赖 `pypdf`，当前环境未安装；PDF 支持未验收。
- 当前 Qwen 调用 0；没有成功的新知识学习样本。
- 旧错误 concept 已 disputed，但历史记录仍在，必须继续作为不可靠知识处理。
- 社会/自我模型样本不足。
- 摄像头/视觉 NOT TESTED。
- 用户聊天在自主 Qwen 调用期间可能等待 `SESSION.lock`；没有抢占式优先级。
- 完整 Subject 重启/长期运行未验证。
- 未重跑历史测试/72 组实验。

## 11. 结论

**当前正式主体运行中，Qwen 附着，统一 Session 生效；历史错误概念已 disputed，
旧 gaps 已停止重复；本地知识目录接入代码已实现但未配置。**

尚未发生“实际新知识学习成功”，也没有真实视觉或稳定社会自我模型。
不能把 Qwen 文本、知识目录接口或运行状态等同于主体已经掌握新知识。
