# 只读复核与恢复

在 CIRP18 内运行。历史源码与旧报告仍在独立目录，原始 CIRP17 保持封存。文件名的 X、IX 等后缀属于继承阶段，XI 才是本轮。父分支检查点路径只在副本数据库重定位。不要在存档中重跑生成命令。

```powershell
python -B verifyXI.py
```

标准库只读审计核对父清单、历史轨迹、代码、档案、跨条件选择及主效应。五项指标独立从逐动作结果复算。清单排除自身、运行锁、字节码与临时数据库侧文件。另在相同依赖的副本运行 python -B testXI.py 可复核九项测试。测试结果见 testsXI.log。

## 数据入口

- PROTOCOL_XI.json 包含生成代码与协议，先导种子 180001 只用于校准。正式流 181100–181131，逐组绑定旧编号 161000–161031。样本量取所有独立历史组，不以画面数扩样。本机 CPU 低优先级单线程，禁用语言模型及外网，未独立采集硬件遥测。单实例锁、STOP 和 PAUSEXI 在组间检查，可用空间 7 GiB、内存与提交余量各 900 MiB、阶段结果目录 420 MiB 软限制。
- phaseXI 的 json 索引每组 gzip 档案和 3 个完整组 zip。gzip 内 branches 依原顺序保存 3 个分支；training 是 184 条训练对，initial 为新选择器初值。arms 中每条件包含预测器、选路器终态和逐步输入、候选评分、选择、预测及所有模拟结果。由 stimuli(seed,36) 重建渲染刺激。一次性对照终态未重复保存整套底层快照，可从父快照和完整轨迹重放。
- EVENTS_XI.json 按旧编号、分支、零基步骤关联所有记录。首次命中仅是行为索引。TRANSFER_XI.json 对应 blindXI 的新画面、三个预测及实际结果，种子见 transfer_protocolXI.json。HISTORY_XI、PROCESS_XI 是离线对照。RESULTS_XI 中 summary 的 p 为校正后值，其他辅助聚合的符号统计只作描述。
- 生成次序为 runXI.py pilot、freezeXI.py、runXI.py、scoreXI.py、单独冻结的 transferXI.py、processXI.py。评分和补充诊断脚本后写，未伪称全部脚本事先冻结。verifyXI.py --seal 仅首次创建清单。

以下示例从完整组原始记录恢复第一个分支，调用本机既有依赖，建议在副本内操作。移动目录后需调整副本 live/subject/storage/wphr.db 中 checkpoints.path。不可指向生产数据库。

```python
from transferXI import *
p = reload9((D11/'161000-0.zip').read_bytes(), origin())
record = get11(161000)['branches'][0]['arms']['full']
router = restoreRouter(record['router'])
model = recover(record['predictor'], 0)
print(p.c.step_index, len(p.bank.ids), router.n)
```

核对值为 5037、472、220。恢复后新实验另建目录。
