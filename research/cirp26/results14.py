from docs14 import *
d=load('RESULTS_XIV.json');a=load('DETAIL_XIV.json');m=d['estimates'];g=load('PROTOCOL_XIV.json')['arms']
def val(k,x,t='60'):return m[k][t][x]['mean']
def fmt(v):return f"{v['mean']:.6g} ± {v['sd']:.5g} [{v['ci'][0]:.5g}, {v['ci'][1]:.5g}]"
def table():
 return '|条件|隐藏损失|镜像损失|退化支|改选择支|实践变化支|实践次数|持疑实践|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'+''.join(f"|{k}|{val(k,'loss'):.6f}|{val(k,'transfer'):.6f}|{round(val(k,'decline')*96)}|{sum(r['decisions'][k][0]>0 for r in a)}|{sum(r['decisions'][k][1]>0 for r in a)}|{round(val(k,'practice')*96)}|{round(val(k,'linked','final')*96)}|\n" for k in g)
doc('STATISTICAL_REPORT','''# 正式统计
96支来自32个历史组三支配对。每支一次正式随机流，每臂60槽。正数表示有利于完整机制。均差 ± 样本标准差 [均值描述性95% t 区间]，dz 为标准化配对差，双侧符号检验以组为单位，六重校正。区间与符号检验回答不同问题。无一达到双重通过标准。
|比较|估计|dz|正/负/平|校正p|
|---|---|---:|---|---:|
'''+''.join(f"|{k}|{fmt(v)}|{v['dz']:.4g}|{v['w']}/{v['l']}/{v['ties']}|{v['p']:.6g}|\n" for k,v in zip(['移除来源−完整','中性−收益方向 Brier','不改写−完整','断开疑问−完整','关闭评价−完整','原接口−完整镜像'],d['primary']))+'\n每组原始值、效应量与分臂描述统计见 RESULTS_XIV.json。其他对照仅用于机制诊断，不作为新的成功判据。独立复算最大差 '+str(load('INDEPENDENT_XIV.json')['maxgap'])+'。共同祖先、有限模拟机制及稀少的疑问干预差异限制外推。')
doc('CAUSAL_ABLATION','# 消融结果\n\n'+table()+'''
改选择指操作或地址和完整臂不同，实践变化仅看有无实践与动作号。持疑不意味着由疑问导致。noEval 关闭评价对竞争的贡献，保留被动记录。noRecord 关闭新增学习，不关闭审计日志。swap 轮换同组三支的初始效果评价器。noLong 阻断评价器历史预热及初始访问统计，保留已学核心与检索库。noFeedback 仅断记忆回注，freeze 冻结核心，保留外围操作。shuffleTime 打乱转移拟合及预热顺序，shuffleSource 置换历史段标识。noSource 只屏蔽评价器的来源计数。noLink 只切断活跃问题对动作特征的调制。noQ 禁用问题。randomPolicy 在当前候选中均匀选取。实践总量因选择而异，不能将总效应解释成单位实践收益。''')
src=[x for r in a for x in r['src']];reviews=[x for r in a for x in r['ratings']]
def category(k):
 v=[x for x in src if x[1]==k]
 return f"|{k}|{len(v)}|{st.mean(x[5] for x in v):.6g}|{st.mean(x[4] for x in v):.6g}|"
doc('EVIDENCE_PROVENANCE','''# 证据与来源
历史地址以分支和时间索引定位，0–183、184–219、220–243 分别来自 X、XI、XII；若有，244 来自 XIII 自选实践。编号0–3表示这些采集段。新环境4–7为不同随机流，各自重复采样。同一段不保证同源，跨流也共享模拟器。类别由评估器事后构造，未输入主体。repeat 使用历史计数，same 为本窗已见流不同记录，first 为本窗首条此前未访问且没有对比前项的记录，agree/conflict 比较新流与前一项的最低损失方法。它们只反映方法排序，不能证明命题支持或反驳。
|分层|事件数|预报收益|隐藏均方差降低|
|---|---:|---:|---:|
'''+'\n'.join(category(k) for k in ['first','repeat','same','agree','conflict'])+f'''
仅记忆读写的重复事件中，{sum(x[1]=='repeat' and x[6]>1e-12 for x in src)} 次所访问输入的最优与次优预测风险差增大。差值不能直接作为合理置信度。移除来源使78支改变选择。来源计数会影响竞争，但没有学得证据独立性的充分证据。预热的历史事件没有重复地址训练样本，只有后续实践可校正重复特征。
''')
def rating(v):
 return f"{len(v)} 项，预报平均 {st.mean(x[3] for x in v):.6g}，实际 {st.mean(x[4] for x in v):.6g}，方向正确 {sum((x[1]>.5)==bool(x[2]) for x in v if x[2]!=.5 and x[1]!=.5)}/{sum(x[2]!=.5 for x in v)}"
doc('METACOGNITIVE_EVALUATION',f'''# 对认知操作的事前评价
完整臂按事件合并，{rating(reviews)}。重复改写为 {rating([x for x in reviews if x[6]=='repeat'])}。新实践为 {rating([x for r in a for x in r['ratings'] if x[0] in {t for t,_,_,_,_,_,gap,_ in r['src'] if gap is None}])}。
正式按分支及谱系等权，方向 Brier 为 {val('full','brier','final'):.6f}，中性0.25更低。2000次使隐藏风险估计更差的操作中，仅872次事前预报恶化，1128次预报改善。预测对象是方法风险估计，不等于最终动作损失。评价器能输出前瞻量，未可靠识别自身判断受损。无后续实践的待评价记录不作已学习处理。''')
doc('COGNITIVE_IMPROVEMENT',f'''# 独立情境判断
起点平均 {st.mean(r['start'] for r in a):.6f}，终点 {st.mean(r['finish'] for r in a):.6f}。35支改善、37支退化、24支持平。平均最长持续退化 {val('full','worstRun'):.2f} 槽。旧输入平均改判 {val('full','change','final'):.2f} 条，终点历史风险 {val('full','oldRisk'):.6f}。更改不等于进步。随机回放、随机策略和强制新经历的描述性损失均低于完整臂，后者每槽实践，暴露量不匹配。
## 退化样本
'''+'\n'.join(f"- {r['n']}/{r['i']}　{r['start']:.6f} → {r['finish']:.6f}" for r in a if r['finish']>r['start']+1e-12))
doc('INQUIRY_ACTION_BRIDGE','''# 接口与实际选择
上一阶段4条首次 QUERY 后始终只在同一 QUERY 和 RECALL 之间竞争，先前操作与 noQ 一致，关闭后共76个请求槽。旧寄存器影响字典得分且重复回注，noQ 同时移除两个影响，不能把全部差异归因于一个环节。
本轮原4支分别请求0、5、16、0次。26支新建34个比较 ID，其中19个随后伴随实践。计入继承项后21支有197个持疑实践槽。关闭疑问到实践特征连接仅9支产生行为差异。首处分歧如下，槽号从0开始。
|分支|槽|完整|断开|断开减完整终点损失|
|---|---:|---|---|---:|
'''+''.join(f"|{r['n']}/{r['i']}|{r['first'][0]}|{r['first'][1][:2]}|{r['first'][2][:2]}|{r['decisions']['noLink'][2]-r['finish']:.7f}|\n" for r in a if r['first'])+'\n2次促进实践，7次转向旧经历重估。只有161022/2改变最终隐藏损失。不能声称自主设计了鉴别实验。逐次引用、分歧和反馈见 DETAIL_XIV.json 与 runs14。')
doc('AUTONOMOUS_STRATEGY','''# 行为受什么影响
关闭效果评价后79支改变选择，交换同组三支的评价状态后82支改变。关闭后续评价学习后61支改变，实际至少收到一次延迟评价的有67支。移除结果学习后实践请求从525增至966，说明反馈可以抑制活动。不能从次数推断其适应性。完整条件69支实际实践，27支没有。9支选择释放共11次，主动挂起0次。释放无法证明已解决。选择菜单、来源计数和学习算法由工程提供，未观察到主体创造新策略或自主解释偏见来源。''')
doc('LONGITUDINAL_DEVELOPMENT','# 三个累积观察窗口\n\n|槽数|隐藏损失|镜像损失|实践/支|重估/支|退化支|\n|---|---:|---:|---:|---:|---:|\n'+''.join(f"|{t}|{val('full','loss',t):.6f}|{val('full','transfer',t):.6f}|{val('full','practice',t):.3f}|{val('full','REEVALUATE',t):.3f}|{round(val('full','decline',t)*96)}|\n" for t in ('12','30','60'))+'\nDETAIL_XIV.json 的 strategy 保存分支各非重叠时段的操作分布。60槽为本试验最长窗口，无法推断跨日稳定性。环境流交错但没有对主体认知习惯成因的自我报告或独立归因检验。')

