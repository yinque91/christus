# 实验与轨迹
X1 对应 original、randomReplay、clock、frequency、meta、full、noSource、shuffleSource、shuffleTime。meta 只为评价器保留来源次数和记录渠道，核心仍读取原来的数值内容。clock 是外部调度比较。X2 评估器只在全体运行封存后生成测试。X3 A0–A6 依次是 noWrite、full、randomPolicy、repeat、new、assigned、noEval。repeat 固定最后使用的地址但不强迫每槽回放；new 每槽用独立新样本进行指定实践。X4 A–G 依次为 original、decouple、lifecycle、randomQ、randomRequest、noQ、full。original 保留原选择接口，使用统一的即时实践后果；并非再次运行上一阶段。随机疑问和请求仅随机替换内容，保持发起机会。X5、X6 使用同一批预注册轨迹，禁止将六项分析当作独立复现。
## 数据字典
runs14/n-i.gz 按臂保存 events、各槽更新后 W 和 end。events 顺序为操作、地址、前问题、后问题、记忆计数与来源、实践反馈、延迟学习记录、评价预报、特征、所选分数、原始提议、W 变化范数、评价器样本数。反馈顺序为来源、路由输入、三方法预测、实际位移、三项损失、事前风险估计、所选方法。npz 为每槽200维神经态与64维概念态，终点另存双精度。end 连同最后 W、冻结父档、操作日志和种子构成差量检查点，挂起评价保留。初始状态可从相应 traces13 和 phaseXII 恢复。
评价数据 evaluation14/n-i.gz 包含分支摘要、各臂测试轨迹、来源、疑问、收益预报与隐藏结果。源画面依照 inherit14.scenes、world2.Bench、种子与槽号确定性重建。RESULTS_XIV.json 为32组三支均值、配对差和统计汇总，统计单位是历史组。所有臂匹配机会与计算上限，实际实践量不匹配。
