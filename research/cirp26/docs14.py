from pathlib import Path
import json,statistics as st,gzip
from collections import Counter
def doc(k,s):
 with open(k+'_XIV.md','x',encoding='utf8') as f:f.write(s.strip()+'\n')
def load(k):return json.loads(Path(k).read_bytes())
def gz(k):return json.load(gzip.open(k))
def design():
 doc('ARCHITECTURE','''# 静默认知的评价与实践
## 继承与隔离
CIRP20 cb0fdee98d9b2326425327abcc92b19d268afabc。源目录完整复制到 D 盘，3286 条校验与 Git 历史保留。CIRP19 的96支已在5061步形成不同状态。CIRP20 后25支从5253恢复，71支从自选实践后5254恢复。保留静默线索、疑问和上一阶段事件计数，实践后不重复注入未消费的静默驱动。只读拆出 p.npz、bank、预测器、路由器，未打开历史生产数据库执行在线循环。
## 接口修复
上一阶段 QUERY 既激活寄存器又改变以后所有原型得分，直至被替换。请求只留下记录，独立窗口结束后兑现首项。没有等待队列互斥锁。本轮分离问题地址与原型加分，增加分支内递增 ID。SHELVE 和 RELEASE 原型由当前线索减、加对比向量构造。挂起保留 ID，再次选择相同问题可恢复。选择不同问题会替换当前项，旧项只在轨迹保存。结束不等于解决。发出请求才返回同槽离线后果，静默不推送画面。
## 学习机制
继承 SM-CTRN、当前 W、P 及三种数值预测方法。采用 CIRP20 竞争分数，各保留最高分的回忆、重估、问题候选，所有实践动作均参与。核心活动与线索持续更新，记忆反馈经过 U 转置。计算接口和原型含义来自研究者。操作前的数值特征包括地址和来源的访问统计、方法差异、当前损失残差等。新实践以历史同动作的分歧作为代理，存在活跃疑问时改用对应方法对的历史绝对损失差。选择前不可见新场景。来源和地址统计是提供的能力，不能据此声称自行发现证据独立性。
评价器用继承历史顺序做局部影子回放，估计一次更新对下一次真实记录上三方法损失预测均方差的影响，不重训原主体。新结果到达后对每个待评价更新分别比较更新前后 W 对该结果的预测，递推最小二乘学习收益和方向。上一轮实践影响从下一条反馈开始估计。同一反馈可评价多个更改，不能当成多个独立验证。收益预测乘当前候选分数标准差加入选择。没有固定正负奖励、重复上限或强制纠偏。统计特征有饱和、预热只含首次记录、训练后果与隐藏集目标可能不一致，均限制辨识。
## 研究范围
只让可选认知改写和评价通路在线改变，固定世界预测库与自我预测器，实践改变路由和内部线索，新画面不扩展静默检索字典。沿用上一阶段末次清醒观察的调节向量及存档上下文，重算画面矩、运动与分支初始核心编码。并非全部中枢在线感知。实验只涉及离线模拟，没有互联网、真实摄像头或虚拟机。''')
 doc('EXPERIMENT_DESIGN','''# 实验与轨迹
X1 对应 original、randomReplay、clock、frequency、meta、full、noSource、shuffleSource、shuffleTime。meta 只为评价器保留来源次数和记录渠道，核心仍读取原来的数值内容。clock 是外部调度比较。X2 评估器只在全体运行封存后生成测试。X3 A0–A6 依次是 noWrite、full、randomPolicy、repeat、new、assigned、noEval。repeat 固定最后使用的地址但不强迫每槽回放；new 每槽用独立新样本进行指定实践。X4 A–G 依次为 original、decouple、lifecycle、randomQ、randomRequest、noQ、full。original 保留原选择接口，使用统一的即时实践后果；并非再次运行上一阶段。随机疑问和请求仅随机替换内容，保持发起机会。X5、X6 使用同一批预注册轨迹，禁止将六项分析当作独立复现。
## 数据字典
runs14/n-i.gz 按臂保存 events、各槽更新后 W 和 end。events 顺序为操作、地址、前问题、后问题、记忆计数与来源、实践反馈、延迟学习记录、评价预报、特征、所选分数、原始提议、W 变化范数、评价器样本数。反馈顺序为来源、路由输入、三方法预测、实际位移、三项损失、事前风险估计、所选方法。npz 为每槽200维神经态与64维概念态，终点另存双精度。end 连同最后 W、冻结父档、操作日志和种子构成差量检查点，挂起评价保留。初始状态可从相应 traces13 和 phaseXII 恢复。
评价数据 evaluation14/n-i.gz 包含分支摘要、各臂测试轨迹、来源、疑问、收益预报与隐藏结果。源画面依照 inherit14.scenes、world2.Bench、种子与槽号确定性重建。RESULTS_XIV.json 为32组三支均值、配对差和统计汇总，统计单位是历史组。所有臂匹配机会与计算上限，实际实践量不匹配。''')
 doc('REPRODUCIBILITY','''# Windows 本机重演
双击 START_XIV.bat 或在 D 盘本目录使用 python -B launch14.py 161004 2 full。取值161000–161031、0–2和协议臂名。只读运行60槽并核对原始记录，不接通生产，不启动常驻任务。使用本机 Python 3.12 及 WPHR 依赖路径，版本记录见 PROTOCOL_XIII.json。必须在当前副本目录内运行。旧版本在线入口仅归档，数据库存有旧路径，勿启动。
完整交付校验用 python -B seal14.py verify。完整复算只在另一独立副本执行，保留原封存输入，排除新结果文件与 runs14、evaluation14 两个输出目录。保留 PROTOCOL_XIV.json，无需再次 freeze。按序运行 python -B formal14.py、python -B replay14.py、python -B analysis14.py、python -B independent14.py、python -B test14.py。验证程序写入新报告，拒绝覆盖。已完成组检查索引后跳过，未完成组保留现场，另复制重算。重演程序封存组读锁独立于训练写锁。STOP、PAUSE14 在组界检查，7 GiB、900 MiB 及1.5 GiB轨迹软上限，CPU单线程数值计算。
大文件和分支原始状态只在本地保存，Git 记录代码、报告、摘要及数据哈希。独立复算读取存档预测与真实后果重算，不是独立新样本复现。''')
if __name__=='__main__':design()
