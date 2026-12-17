# CHRISTUS 研究档案 · 2026 年 12 月 17 日

本次归档从 E001 网格世界实验开始，覆盖 WPHR、CHRISTUS 整合工程和 CIRP10 分支。7 个压缩包里共有 **24,732 个文件路径**。不同阶段保留了相同实现，按脱敏后的 SHA-256 去重共 **3,490 份不同内容**。文件数不代表独立实验数。

## 从哪里开始

- 想了解最近的实验，先读 [CIRP10 研究记录](browse/05-VM/CIRP10/REPORT.md) 和 [架构说明](browse/05-VM/CIRP10/ARCHITECTURE.md)，再对照 [实验协议](browse/05-VM/CIRP10/protocol10.json)、[配对数据](browse/05-VM/CIRP10/data/paired.json) 与 [离线测量](browse/05-VM/CIRP10/data/offline.json)。
- 想追踪学习机制的演变，可从 [E001](browse/00-Embodied/reports/E001_report.md)、[E010 预注册](browse/01-WPHR/WPHR2/docs/E010_PRE_REGISTRATION.md)、[E010 结果](browse/01-WPHR/WPHR2/docs/E010_FORMAL_RESULTS.md) 和 [WORLD03 长期记忆评估](browse/02-Experiments/WPHR_WORLD03_LTM_20261116/WORLD03_LTM_FINAL_SCIENTIFIC_ASSESSMENT.md) 读起。
- 想核对机制如何影响行为，可查看 [统一主体设计](browse/03-Cognition/CHRISTUS-INTEGRATION-01/CHRISTUS_P0_UNIFIED_SUBJECT_DESIGN.md)、[现实接地实验](browse/04-Development/Ground04/匹配实践与迁移.md)、[双分支整合](browse/04-Development/Synthesis08/整合研究报告.md) 和 [Continuity08](browse/05-VM/Continuity08/REPORT.md)。
- 想读实现，可对照 [SM-CTRN](browse/01-WPHR/WPHR/wphr/cognition/smctrn.py)、[CIRP10 数值核心](browse/05-VM/CIRP10/brain10.py)、[运行循环](browse/05-VM/CIRP10/runtime10.py) 和 [评估程序](browse/05-VM/CIRP10/evaluate10.py)。

## 一项可以直接复核的结果

CIRP10 的 E06 采用四组配对种子。按每组等权计算，主动实践在共同留出集上的平均预测误差最高。数值越低，预测越准。

| 条件 | 平均误差 |
| --- | ---: |
| 主动实践 | 0.16471 |
| 被动观察 | 0.15917 |
| 随机实践 | 0.16084 |

各组起始画面存在差异，评测时也没有向预测器提供测试动作。结果不能单独说明主动实践导致性能下降。E09 在 20 次决策中复算出 20 次相同选择，这支持已记录算法的可复核性。现有证据不能据此确认主观体验、意识或某种特定情绪。

## 下载各阶段档案

[在线浏览目录](browse/) 提供精选报告、数据和代码。下表的压缩包保留各版本的相对路径。同一实验编号可能出现在不同系列中，引用时请标明系列和版本。

| 下载 | 收录范围 | 路径数 |
| --- | --- | ---: |
| [00 · 具身实验](bundles/00-Embodied.tar.xz) | 早期环境、实验设计、统计复核与论文草稿 | 488 |
| [01 · WPHR](bundles/01-WPHR.tar.xz) | 核心实现、对照实验、测试与 Android 相关源码 | 616 |
| [02 · 专项实验](bundles/02-Experiments.tar.xz) | E010 扩展、情绪调节、镜像、WORLD 与 POST 系列 | 1,816 |
| [03 · 认知与整合](bundles/03-Cognition.tar.xz) | 认知模块、社会交互、身份连续性、工程审计 | 1,287 |
| [04 · 发育与实践](bundles/04-Development.tar.xz) | Closure01、Long02、Practice03、Ground04、Inquiry、Discovery、Meta、Synthesis、Affect、OpenWorld 等 | 10,800 |
| [05 · 虚拟环境](bundles/05-VM.tar.xz) | Hands、Sight、Continuity08、Inquiry09、Inquiry09B 与 CIRP10 | 4,403 |
| [06 · 历史版本](bundles/06-History.tar.xz) | 旧快照中可公开的源码、报告和实验结果 | 5,322 |

## 核验与使用

在本目录执行 `python verify.py`。使用 Python 3.10 或更高版本的标准库即可。程序读取 [包校验表](bundles/SHA256SUMS) 和 [逐文件清单](bundles/FILES.sha256.xz)，逐项核对所有档案，并复算 E06 的均值。它不启动任何研究程序。按需解包的示例为 `tar -xf bundles/05-VM.tar.xz`。

公开版去除了原始记忆数据库、会话日志、屏幕与音视频记录、私人档案、账号凭据、模型权重和第三方数据集。账号、机器路径和主体标识经过替换，结果文件中的部分自由文本和识别字段被遮蔽。三个历史 JSON 结果中的非有限数值在公开版中以 `null` 表示。两个无法通过语法解析的旧 Python 文件未收录。

原始报告中出现的本机路径、校验值、独立恢复卷或附录可能只适用于原实验环境。归档保留研究过程和负结果，不提供可恢复私人主体的完整运行环境。不同分支的步数分别记录，不应相加。历史报告中的解释应结合相应对照、限制和后续修正阅读。
