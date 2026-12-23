import json,statistics as st
from pathlib import Path
def load(s):return json.loads(Path(s).read_bytes())
d=load('RESULTS_XIII.json');rows=d['rows'];a=[r['m']['A'] for r in rows];g=d['byArm'];t=[r['t'] for r in rows if r['t']]
def num(k):return sum(x[k]>0 for x in a)
def total(k):return sum(x[k] for x in a)
def mean(k,v='A'):return g[v][k]['mean']
def fmt(x):return f"{x['mean']:.6g} ± {x['sd']:.5g} [{x['ci'][0]:.5g}, {x['ci'][1]:.5g}]"
def doc(k,s):
 with open(k+'_XIII.md','x',encoding='utf8') as f:f.write(s.strip()+'\n')
def section(title,cols):
 return title+'\n\n|条件|'+ '|'.join(cols)+'|\n|---|'+'---:|'*len(cols)+'\n'+''.join('|'+k+'|'+'|'.join(f'{mean(c,k):.5g}' for c in cols)+'|\n' for k in g)
doc('STATISTICAL_REPORT','# 统计汇总\n\n每行32个三支组，组内差取平均。均值 ± 样本标准差 [描述性95%区间]，dz为均差除以差值标准差，p为六项校正后双侧符号检验。符号检验针对方向，区间针对均值，不能互相替代。\n\n|差值|估计|dz|正/负/平|p|\n|---|---|---:|---|---:|\n'+''.join(f"|{k}|{fmt(x)}|{x['dz']:.4g}|{x['w']}/{x['l']}/{x['ties']}|{x['p']:.6g}|\n" for k,x in zip(['活动 A−B','恢复 A−B','历史改判 A−I','历史损失 E−A','延迟访问 A−F','未见损失 随机−自主'],d['primary']))+'\nRESULTS_XIII.json 保存单支 rows、组均值 groups、逐组 contrasts 和各臂 byArm。仅 primary 为正式检验。共同祖先及先导复用限制外推。')
doc('CAUSAL_ABLATION',section('# 干预比较 · 组均值',['active','resume','distinct','late','revision','risk','request','diff'])+'''
diff 计相对 A 操作或地址不同的槽。risk 越低越好，revision 为改变选择的历史输入数。B 冻结时初始线索精确匹配暂停原型，不能由 B 单独证明意向。C 冻结线索但留下问题寄存器。D 抑制读取，字典仍有历史。E 均匀改址，F 只重排拟合转移时的历史顺序，G 在同组三支间轮换 h,c。H 为原保守外围方法。I 阻断所有回注，noReturn 仅阻断记忆回注。J 等间距安排活跃槽，randomPause 随机，outside 集中前段，均匹配 A 的活跃槽数，不能匹配每种计算的实际成本。
recent 取末项，freq 按本次累计次数选取，同频取首，易锁死。error 取历史三方法平均损失最高。noQ 封闭问题端口。core 只演化核心，off 全冻，legacy 为原 Recall，noise 逐步随机置换状态分量，decay 按原时间常数向静息参照回落。''')
doc('CORE_DYNAMICS',section('# 核心轨迹 · 组均值',['path','movement','jump','tail','alignment','switch'])+'''
path 为 264 维欧氏总路程，movement 为首尾距离，jump 为最大单步，tail 为末32槽平均速度，alignment 为相邻增量内积和除以模长乘积和，switch 为操作变更次数。计算使用单精度轨迹转双精度，另存双精度终点。noise 保留各向量即时范数，破坏其方向。''')
doc('ENDOGENOUS_ACTIVITY',f'''# 静默内部活动
96支 × 192槽，共18432槽。A 主动比例 {fmt(g['A']['active'])}。末段平均速度 {mean('tail'):.6g}，相邻方向一致性 {mean('alignment'):.5f}。关闭记忆回注后 {sum(x['m']['noReturn']['diff']>0 for x in rows)} 支改变操作或地址，终点距离均值 {mean('distancenoReturn'):.6g}。交换同组三支的核心后 {sum(x['m']['G']['diff']>0 for x in rows)} 支改变选择。可复现的状态依赖存在。衰减对照也产生选择，不能据此认定持续自发思考。
''')
doc('AUTONOMOUS_PAUSE',f'''# 暂停和再激活
{num('PAUSE')} 支有 PAUSE，{num('REST')} 支有 REST，{num('resume')} 支从非主动转主动，共 {total('resume')} 次，{num('longResume')} 支在至少8槽后恢复。单支最长非主动段范围 {min(x['maxPause'] for x in a)}–{max(x['maxPause'] for x in a)}。恢复首槽直接读取上次地址 {total('same')} 次，其他地址 {total('other')} 次，其余包含继续、申请或无先前地址。仅衰减平均恢复 {mean('resume','decay'):.2f} 次，冻结线索 {mean('resume','C'):.2f} 次。核心参与了选择时机，尚无证据表明学会了评价暂停是否值得。''')
doc('INTERNAL_INQUIRY',f'''# 问题与验证之间的断点
{num('QUERY')} 支产生 {total('QUERY')} 个 QUERY 槽。它们是三种既有数值方法之间的比较地址，重复占用不能算新问题。地址持续由寄存器设计保证，没有主动解除机制。持有地址后读取该对历史损失不相等的记录 {total('related')} 次，这个宽松标准不能验证相关性。带问题地址的请求 {total('queryLink')} 次。未见问题引导验证，也无法检验问题解决后主动搁置。对照 noQ 见消融表。''')
doc('AUTONOMOUS_PROBING',f'''# 一步离线验证
{num('request')} 支提出请求，共 {total('request')} 个请求槽。25支未触发，未向其提供环境。每支兑现首个请求。熟悉的模拟器产生未见样本，四种物理条件各两例，全部五个动作评分。没有真实虚拟机交互。自选动作在观察新画面前已决定。以下是请求者描述统计，正式检验见统计报告。\n\n起始平均损失 {st.mean(v['before'] for v in t):.6f}。\n\n|条件|终末损失|改善/退化支数|三预测分歧|改变方法的测试输入数|\n|---|---:|---|---:|---:|\n'''+''.join(f"|{k}|{st.mean(v[k] for v in t):.6f}|{sum(v[k+'Gain']>1e-12 for v in t)}/{sum(v[k+'Gain']< -1e-12 for v in t)}|{st.mean(v[k+'Disagreement'] for v in t):.5g}|{sum(v[k+'Change'] for v in t)}|\n" for k in ['own','random','fixed','assigned'])+'\n分歧为三方法预测位移的分量方差之和。请求未与疑问相连。未证实反例搜索、自选优势或跨全新机制迁移。单步无法检验多轮修正后再次退化。')
doc('INDIVIDUALITY',f'''# 历史依赖与稳定性
A 无随机选择。每支前96槽八操作频率向量对后96槽计算欧氏距离，同组另两支距离均值减本支距离为 {fmt(g['A']['individual'])}，正值 {num('individual')}/96。区间跨零。不同历史引起的参数和记忆变化仍然耦合。状态置换显示瞬态影响，未能证明稳定个体习惯或人格。''')
