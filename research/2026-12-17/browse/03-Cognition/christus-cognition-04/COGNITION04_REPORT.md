# CHRISTUS-COGNITION-04 — 本地知识体系与主体成长状态

日期：2026-11-27
服务：`http://127.0.0.1:8765`
PID：5784
HEAD：`9dec815609166bc5c3abea58817a11ff7342ce3f`
模型：Qwen3.5-9B-Q4_K_M，16 GPU layers（24 层 OOM）

## 1. D 盘知识库

已创建：

```text
D:\Christus_Knowledge\Science
D:\Christus_Knowledge\Language
D:\Christus_Knowledge\Philosophy
D:\Christus_Knowledge\Human_Society
D:\Christus_Knowledge\Programming
D:\Christus_Knowledge\General
```

当前目录为空：**没有资料被摄入，不能报告文档学习成果**。  
目录只是来源分类，不是固定课程。

## 2. 环境配置

已持久化到用户环境变量：

```text
CHRISTUS_KNOWLEDGE_DIR=D:\Christus_Knowledge
CHRISTUS_AUTONOMY=1
CHRISTUS_QWEN=1
CHRISTUS_QWEN_GPU_LAYERS=16
```

项目启动脚本：

`start_christus.ps1`（设置同一组变量并启动 8765 统一服务）。

## 3. 知识资料摄取

`christus_hybrid_local/knowledge_sources.py`：

- 只扫描 `CHRISTUS_KNOWLEDGE_DIR`；
- TXT / MD / DOCX；
- PDF：已向项目 site-packages 安装 `pypdf 7.2.0`，支持解析；
- 保存文件名、路径、SHA256、章节、页码（PDF 文本中标记）、版本、摄取时间；
- `knowledge_documents` 表记录文件哈希/版本；
- 同一文件未变化时跳过（`skipped_unchanged`）；
- 文件变化时写入新版本，旧记录保留；
- 文本写为 `source=document`、`status=document_reported` 的 semantic memory；
- 文档内容不被执行，只作为外部资料。

当前启动时摄取结果：

```json
{"ok": true, "directory": "D:\\Christus_Knowledge", "files": 0,
 "chunks": 0, "skipped_unchanged": 0, "failures": []}
```

## 4. 历史数据整理

- 错误概念已 disputed：
  `你好。请用一句话说明你现在能确定什么、不能确定什么。`
- 原始 concept 保留；
- 六条重复 knowledge_gaps 的 attempts 均设为 2，不再重复生成；
- 另有一条 `谢谢，刚才的回答有帮助。` gap，attempts=2；
- 不删除历史记录。

## 5. 当前运行状态

- 健康检查：200
- `step=542`
- `language_source=local-cognitive-engine`，Qwen 已附着
- `autonomy.running=true`
- `qwen_calls=0`
- 自主循环 WAIT：没有未隔离的具体学习目标；资料目录为空

## 6. 学习目标与 Qwen

`GoalGenerator` 从 concept、knowledge gap、disputed memory、prediction error、
NeedState、active goals、社会经历形成候选；按价值/信息增益/成本排序。
已隔离的 disputed concept 不参与；attempts≥2 的 gap 不再重复。

Qwen 只在 Subject 选中 `use_llm=True` 的具体目标时调用；本次运行没有可靠
目标，所以 `qwen_calls=0`。没有将“调用 Qwen”冒充成学习成功。

## 7. 知识结构

`memory.py`：

- concepts / attributes / relations / evidence / knowledge_gaps；
- `knowledge_documents`（路径、SHA256、版本、摄取时间）；
- concept status/provenance/uncertainty/mastery；
- concept 摘要写为可检索 semantic memory，保持 `model_inferred`；
- 拒答只写 gap，不生成 concept；
- 新回答 resolve 对应 gap。

## 8. 社会/自我模型

`session.py` 的 `self_state.social_history` 保存真实用户表达、回复、动作、
执行结果、来源、理解、不确定性；更新 self_observation/self_action/
self_capability/self_limitation/self_feedback。没有伪造人类反馈；单次交流
不推断稳定性格。

## 9. 情绪/记忆

每轮更新 NeedState、AffectState、Event Appraisal、UnifiedState；目标评分读取
deficits、appraisal history、concept/gap；Affect 仅做小幅优先级调制，不决定
事实真假，不绕过权限。

## 10. 视觉/现实世界

摄像头仍受宿主限制，未接入视觉，未使用模拟帧。D 盘资料可作为静态知识来源，
但不是实时感知，不能宣称认识现实物体。

## 11. 用户操作

```powershell
# 启动（或使用 start_christus.ps1）
$env:CHRISTUS_KNOWLEDGE_DIR="D:\Christus_Knowledge"
$env:CHRISTUS_AUTONOMY="1"
$env:CHRISTUS_QWEN="1"
$env:CHRISTUS_QWEN_GPU_LAYERS="16"
python -m christus_platform.server --autonomy

# 聊天
Invoke-RestMethod http://127.0.0.1:8765/api/chat -Method Post `
  -ContentType "application/json" -Body '{"text":"..."}'

# 查看知识/缺口/摄取状态
Invoke-RestMethod http://127.0.0.1:8765/api/unified-knowledge

# 暂停自主循环
Invoke-RestMethod http://127.0.0.1:8765/api/autonomy -Method Post `
  -ContentType "application/json" -Body '{"paused":true}'

# 停止
Ctrl+C / 结束 python -m christus_platform.server 进程
```

把资料放入六个子目录后重启服务，增量摄取会扫描并记录版本；未变文件跳过。

## 12. 未完成/失败

- **知识目录为空**：没有实际文档学习，不能声称已学到资料内容。
- **Qwen 调用 0**：没有在实际运行中完成模型辅助学习。
- **PDF 依赖已安装，但未用真实 PDF 验收**。
- **摄像头/视觉 NOT TESTED**。
- **社会/自我模型样本不足**。
- **用户优先**：用户聊天仍可能与自主 Qwen 调用竞争 `SESSION.lock`；
  没有抢占式中断。状态读取已改为非阻塞快照。
- **完整重启/长期运行**：未验证；状态有保存但未做三次进程恢复。
- 不宣称主观意识或真实情感。

## 13. 结论

D 盘知识库、六分类目录、持久化环境变量、增量文档摄取、概念/缺口隔离和
统一服务都已实际落地。  
但资料目录为空，Qwen 未调用，所以本轮**没有新知识学习成功**，也没有真实
视觉或稳定社会化自我模型。不能把接口、目录或 Qwen 文本等同于主体已经
掌握知识。
