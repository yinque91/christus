from pathlib import Path
from init6 import root,sha,read
import sys
def doc(k,s):
 with open(k+'_XIII.md','x',encoding='utf8') as f:f.write(s.strip()+'\n')
def release():
 doc('REPORT_PHASE','''# CHRISTUS-CIRP20 · Phase XIII
## 核心参与了静默选择，但没有形成可验证的自主探究闭环
从同一祖先下的32组三分支出发，完整运行22个条件，每支192槽。原始轨迹在 traces13，静默状态与外部模拟分开。主体从未收到研究问题。无生产连接、无语言模型调用。
|问题|本轮回答|
|---|---|
|1 无感知演化|可以，SM-CTRN 连续积分192步，后期趋缓。|
|2 超越噪声的历史依赖|状态和记忆反馈能改变选择，时间顺序对长间距回访的优势未通过。|
|3 暂停与恢复|95支出现恢复，冻结为0，但纯衰减也能恢复，不能认定学会了调节。|
|4 旧经历选择|96支读到历史，无外部指定地址。历史损失劣于随机改址。|
|5 内部认知需求|4支形成比较地址，不能证明产生新需求。|
|6 自主验证|71支提出请求并进入离线模拟，和4支比较地址完全不重合。未见问题驱动的验证。|
|7 主动搁置|没有可区分主动搁置与寄存器持续的证据。|
|8 延迟影响|17支长间距回访，跳过相关改写后11支判断不同。|
|9 稳定个体差异|跨半窗匹配优势区间跨零。|
|10 依赖核心|当前端口的选择依赖核心和线索，原外围算法也能活动。未证明核心独立发起并评价思考。|
## 最重要的反例
未见测试中自选与随机损失差的全体机会效应为0.00231，95%区间 −0.00115 至0.00576。自选实践后有21支退化。重复改写的旧证据可能放大偏差。新 W 未参与当窗下一次原型竞争，QUERY 可能长期占据选择空间。这两个具体断点比活动频数更值得研究。
## 证据入口
[架构](ARCHITECTURE_XIII.md) · [预注册](PRE_REGISTRATION_XIII.md) · [条件与日志](EXPERIMENT_DESIGN_XIII.md) · [统计](STATISTICAL_REPORT_XIII.md) · [干预](CAUSAL_ABLATION_XIII.md) · [科学评估](SCIENTIFIC_ASSESSMENT_XIII.md) · [复现](REPRODUCIBILITY_XIII.md) · [测试](TEST_REPORT_XIII.md)
''')
 doc('TEST_REPORT','''# 验证记录
1. 原 CIRP19 checkXII.py 检查2772个文件，六项端点最大复算偏差约2.6e−16。原始记录重算33、30、24、51、42、12。origin13.json 保存继承摘要。副本除数据库路径迁移及审计日志外与原清单相符。
2. smoke13.json 为初版21条件，pilot13.json 为加入纯衰减和更新频率对照后22条件，均3支128槽。正式冻结后未改协议或运行代码。
3. verify13.py 在独立进程从5061复算2112条轨迹，逐事件、终点及单精度轨迹通过。中点重新加载96支，284条实践重放并核对原始反馈、参数及独立评估，见 RECOVERY_XIII.json。阻断计数为0。
4. independent13.py 只用标准库从历史与原始日志复算192个组差，最大差7.11e−15，校正p一致，见 INDEPENDENT_XIII.json。相同机器独立计算，不是第三方新样本复现。
5. test13.py 通过96支只读加载、换种子一致性、冻结、暂停配额、禁止访问、禁止问题、请求门控断言。Windows 启动脚本调用的 launch13.py 已执行。本轮未重跑全部生产测试。
6. 首版中点校验变量被模型占用，出现 TypeError，失败版保留在 resume13_v1_failed.py。更名后全量通过。只读启动首测缺少导入，补齐后通过。两项均在正式记录以外。''')
 doc('REPRODUCIBILITY','''# 本机运行
保留当前目录结构。双击 START_XIII.bat，或在本目录执行 python -B launch13.py 161004 2，参数为161000–161031与0–2。默认首支。只读重演真实数值计算，打印变化槽并核对正式结果，不追加实践，不连接生产。Windows Python 3.12.10、NumPy 2.5.4。依赖继承的 runtime-source、本机 Affect09/deps、WPHR 环境与同级 Sight07 等，非独立安装包。
## 审核
执行 python -B release13.py verify 核对完整交付。git log -1 查看本地提交。大体积历史、轨迹、个人状态仅保存在本地，以清单绑定，不上传。清单不含自身、Git、锁和运行缓存。
## 从头复算
仅在另一空目录复制继承材料和代码，保留同级依赖，重定位新副本数据库的检查点引用。不要运行一次性 audit13core.py 或 freeze13.py 覆盖已有文件。保留 PROTOCOL_XIII.json，排除 traces13 和新增分析结果，按序 python -B 运行 run13.py、practice13.py、score13.py、independent13.py、verify13.py、resume13.py、diagnose13.py、test13.py。不得加 -O。verify13 生成中点，resume13 从中点恢复。各脚本写入采用独占创建，已完成组按索引查验跳过。部分组缺少完成索引时保留现场，在新副本重算，不覆盖。原始组时间、压缩头可能不同，比较数值内容。
运行器每组检查 STOP、PAUSE13 标志、单实例锁、7 GiB 磁盘余量、900 MiB 内存余量和850 MiB轨迹软上限。原样封存的副本只用只读入口，完整恢复脚本会产生副本审计写入。''')
def seal():
 dest=root/'SHA256SUMS_XIII.txt'
 paths=[p for p in root.rglob('*') if p.is_file() and not {'.git','__pycache__'}.intersection(p.parts) and p!=dest and not p.name.endswith(('.pyc','.lock','-shm','-wal'))]
 with dest.open('x',encoding='utf8') as f:
  for p in sorted(paths):f.write(sha(p)+'  '+p.relative_to(root).as_posix()+'\n')
def verify():
 assert __debug__
 for name,base in [('SHA256SUMS_XIII.txt',root),('SHA256SUMS_XII.txt',root.parent/'CIRP19')]:
  lines=(base/name).read_text('utf8').splitlines()
  for line in lines:
   h,k=line.split('  ',1);assert sha(base/k)==h,k
  print(name,len(lines),'OK')
if __name__=='__main__':
 if 'build' in sys.argv:release();seal()
 verify()
