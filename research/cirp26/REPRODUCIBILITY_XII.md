# Phase XII 文件与恢复

保留 CIRP18 与 CIRP19 的相对位置及既有本机依赖。Windows 目录 CIRP19 中只读运行以下命令，无需恢复生产主体。

```powershell
python -B checkXII.py
```

标准库复核父封存、快照、静默与后续进程的记录顺序、候选选择和六个正式指标，最大绝对差 2.59×10⁻¹⁶ 以下。SHA256SUMS_XII.txt 排除自身、锁、缓存和临时数据库文件。testXII.py 在独立可写副本运行，TESTS_XII.log 保存 8 项结果。继承的 XI 及更早文件保持原名。运行时按项目既有 Python 依赖路径加载，先导入 experimentXII。首次直接启动 restXII.py 缺少 NumPy 路径，在任何正式运行前退出，记录于 startXII.failure。未改冻结算法。

## 算法与偏好

- quietXII.py 初次校准用最早历史组的三个 184 步前缀，完全投影均不更新。naturalXII.py 改为原方法的单条递归最小二乘方向，三个都持续更新。两版均保留。restXII.py 含前后半历史分开估计、取较小增益的保守对照。校准历史与正式一组同源，未使用新场景结果。
- 每条记录有 24 维既往特征和三种预测方法在实际选定动作上的历史风险。方法为长期预测、近期八条重估、残差修订。没有向选择器输入偏见类型、分支 ID、世界机制或研究问题。以最后状态开始，依据标准化距离对历史前驱加权，取对应后继向量均值作为下一内部线索。估计各条记忆影响其他记录的误差变化，候选自身不参与其增益计算。历史数据也用于原拟合，不能算独立留出。
- 对第 j 条记忆，残差为 d=L[j]−U[j]W，拟议增量为 (P u)/(1+uᵀP u) 与 d 的外积，P 固定为 XI 精度逆阵。按加权预测平方误差的下降与零操作竞争，零收益优先不改写。没有固定反思频率奖励。但每轮都会对全部候选计算收益，缺乏完整的唤起、计算资源自主分配或自行生成问题的机制。回放未新增精度计数，重复更新仍可能重复利用同一证据。
- 主体参数变化只限方法选择器 W；底层 SM-CTRN、记忆和其他模型均保留。内部计算次数由实验者分配。无更新时线索仍演化。乱序条件保留配对，仅改变转移顺序，索引通过 permutation 恢复。随机对照匹配主机制更新时刻。

## 证据入口

- PROTOCOL_XII.json 以 161000–161031 为历史组、191100–191131 为正式环境种子。生成、评价代码与输入哈希提前锁定。运行序列为 freezeXII、restXII、wakeXII、reportXII。CPU 空闲优先级，单线程数值库，核心运行禁用语言模型和外网，未独立采集硬件遥测。主程序锁 XII.lock，组间检查 STOP、PAUSEXII，450 MiB 阶段目录、磁盘 7 GiB 与内存 900 MiB 保护。无常驻任务。
- phaseXII/quiet-组号.gz 记录三个兄弟分支的 U、L、全部权重序列和选择索引，主机制和保守机制另有完整线索、关联、增益。索引 0–183 指向 phaseX/组号.gz 的 log[分支]，184–219 指向 phaseXI/组号.gz 的 branches[分支].arms.full.rows，减去 184。−1 是无写入。wake-组号.gz 是只读探针和实际模拟四条件结果。每组 JSON 记录归档哈希与时间。end-组号-分支.zip 为主机制后续底层快照。未覆盖旧历史。
- RESULTS_XII.json 的 primary 是校正主指标。DYNAMICS_XII.json 为精度重建及冻结线索对照，diagnoseXII.py 生成。tempo_protocolXII.json 与 tempoXII.py 为事后时间诊断，192100–192131 为额外未见探针。TEMPO_XII.json、phaseXII/tempo-组号.gz、tempo_probes.gz 保存结果。evidenceXII.py 的 EPISODES_XII.json 和 pauseXII.py 的 PAUSE_XII.json 记录旧判断、停顿及恢复干预，均为探索性。补充组不并入主线。归档生成程序仅新建，勿在封存目录重新执行。

## 从档案读取

在独立副本保留旧依赖，若移动目录先重定位副本内 live/subject/storage/wphr.db 的 checkpoints.path。以下只读研究快照，不写生产。

```python
import experimentXII
from restXII import *
n, i = 161000, 0
d = get11(n)
p, m, r = restored(n, i, origin(), d)
record = load12('quiet', n)['rows'][i]
r.W = np.array(record['runs']['active']['W'][-1])
print(p.c.step_index, r.n)
after = reload9((DX/'end-161000-0.zip').read_bytes(), origin())
v = load12('wake', n)['trials'][i]['live']['active']
router = restoreRouter(v['router'])
predictor = recover(v['predictor'], 0)
print(after.c.step_index, len(after.bank.ids), router.n)
```

静默后应为 5037、220。恢复感知后为 5061、496、244。另起副本研究须另设输出及协议。
