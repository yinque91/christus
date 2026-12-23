# 实验档案与只读复算

Windows Python 3.12。保留本机相邻 CIRP15、CIRP16、Sight07 及已有本地 Python 依赖。在 CIRP17 目录运行，勿启用优化模式。

```powershell
python -B checkX.py
python -B checkFollowX.py
```

两者用标准库复核父清单、七项逐种子结果、新种子读出与简单计数。checkX.py 的盲配用未中心化距离，所有排列仅差相同常数。勿在封存目录重复生成。回归可在独立副本用 python -B offlineTestX.py 运行。初次 testX.py 为 7/8，测试比较库触发系统版本查询，离线策略拦截 3 次，不涉及语言推理；traceX.log 保留调用栈。改用不启动子进程的比较函数并设相对容差为零，8/8 通过，禁令保持。followX.py 导入同名函数失败于首次指标生成前，保留失败记录；follow2X.py 仅修复别名与版本引用，种子和判据未变。

## 档案索引

- ix 是 IX 逐组归档，原研究独立保留。inheritX.json 记录上游摘要。PROTOCOL_X.json 主协议对应 selfX.py 和 phaseX.py；运行前校准 pilotX.json。每种子同一旧祖先组编号 161000–161031，实际环境流 171104–171135。运行全离线、CPU 空闲优先级、数值库单线程，GPU 隐藏，未作设备级连续遥测。训练有单实例锁和逐组暂停、停止及内存磁盘门槛。没有常驻服务。
- phaseX 下以旧编号索引。每组 JSON 指向 gzip JSON 和主体 zip。主轨迹 log 为三条分支的 184 步，snap 是第 1、46、92、184 次更新之后的模型状态。probes 对应四次测量。画面由 world(s,t) 重建，反馈按 applied 取得。成本与延迟以源代码为准。初始帧、状态、估计、选择和后果可按顺序复算。子目录 fork 为六臂与静态干预、paths 为通路重放、challenge 为偏差探针、other 为公开观察、stats 为统计延续、follow 为新种子验证。每次补测有独立协议，主索引 stamp 为主协议。跟踪数据按关键时点保存，没有给每次一次性干预重复存整机快照。
- 用以下代码在独立副本中读取第一个研究分支及其末端预测器，切勿把研究快照写入生产数据库。若移至其他目录，先在副本里重定位 live/subject/storage/wphr.db 的 checkpoints.path。重新运行历史实验需新目录和单独协议，封存结果不覆盖。

```python
from causalX import X, origin, reload9, readX, recover
p = reload9((X/'161000-0.zip').read_bytes(), origin())
d = readX(X,161000)
m = recover(d['snap'][-1][0][0],0)
print(p.c.step_index, len(p.bank.ids), m.n)
```

- scoreX.py 汇总八个模块，RESULTS_X.json 的 p 已按七项校正。其余 summary 中的符号统计不作为正式阳性；盲配的成功数取 mean×32，非成功不是平局。diagnoseX.py 复核 IX、匹配预算池与行动频率，specificX.py 仅静态反事实，follow2X.py 为新种子独立运动模拟。SHA256SUMS_X.txt 排除自身、锁、缓存和临时数据库文件。
