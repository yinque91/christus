# Phase IX 复核说明

Windows 本机 Python 3.12。请在此目录运行，保留旁边的 CIRP15 和历史依赖。先导入本工程再加载 NumPy 2.5.4，路径由 branch.py 设置。仅需标准库即可进行以下只读校验。

```powershell
python -B verify9.py
```

verify9.py 核对冻结代码、原清单摘要、逐种子归档、首选动作约束和 5 项逐种子指标。主指标最大复算差 4.72×10⁻¹⁶。可在独立副本运行 python -B test9.py 校验七项回归，见 tests9.log。上游路径与检查点由本机目录定位，移动副本需先重定位副本内 live/subject/storage/wphr.db 的 checkpoints.path。禁止修改父工程。

## 实验记录

- protocol9.json 保存冻结协议、生成代码哈希、先导结果摘要和种子。evaluate9.py 与 verify9.py 按协议分别分析。前者输出 RESULTS_IX.json，只有 primary 五项 p 值按五重检验校正。其他指标描述性使用。先导与正式结果均保留。
- ix/种子.json 记录该组文件哈希、耗时、内存及指标。ix/种子.gz 是 gzip JSON，data 中三个分支的 log 按 t 排列，probes 对应 36、60、108，cuts 对应三个通路干预。通过 ix.scene 按种子、时刻和分支重建模拟画面，36 步以后 i 传 None。未重复保存确定性像素帧。复制对照逐条相等后记录 sham 标志，不重复存储相同轨迹。
- ix/种子-分支-时刻.zip 含 p.npz 和 bank。快照是研究用 Probe，保留核心与局部经历，不可替代生产数据库。用下列方式在副本内恢复，不推进主体。

```python
from ix import origin, reload9, out, probe9, panel
p = origin()
q = reload9((out/'161000-0-108.zip').read_bytes(), p)
print(q.c.step_index, len(q.bank.ids))
print(probe9(q, list(panel(161000)))[0]['pred'])
```

- audit9.py 读取所有快照并做相同历史后缀复算，matched9.gz 与 matched9.json 保存原值与统计。blind_protocol9.json 单独冻结补充测试，blind9.gz 保存原始探针和排列代价，blind9.json 保存命中。explain9.py 与 formula9.json 为事后单模型解释。
- 执行顺序为 ix.py pilot、freeze9.py、ix.py、evaluate9.py、audit9.py、blind9.py freeze、blind9.py、explain9.py、test9.py、verify9.py。封存后不要重复生成。上游 VIII 文件沿用旧名，仅供追溯。所有新实验已结束，未注册后台任务。
- 训练运行具单实例锁、CPU 空闲优先级、单线程数值库、网络及 LLM 调用阻断。种子边界检查 STOP、PAUSE9、7 GiB 磁盘及 900 MiB 内存余量、420 MiB 结果配额。当前数据不扩展运行。SHA256SUMS_IX.txt 排除自身、缓存、运行锁及数据库临时文件。
