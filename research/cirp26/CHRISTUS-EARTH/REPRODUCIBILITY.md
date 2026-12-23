# Windows 本机使用

保留 RESEARCH_ROOT/CHRISTUS-CIRP23 整个目录。Git 只存代码、文档、摘要与清单，二进制和原始轨迹在本机。Python 3.12.10、NumPy 2.5.4，base.py 引用父级 runtime-source，并回退至本机 WPHR 虚拟环境的库目录。图形面板需 Tk。不要使用 -O。原始系统不需启动。

- CONTINUE_1120.bat 从修订16体第1120模拟步分出新会话，默认再512步。加 --formal 读取原128体。测试分支已从1120续至1132，仍是世界步，绝非生产主体步号。
- RESUME_EARTH.bat 恢复当前会话。运行中暂停后继续剩余步数。进程已结束则校验最新快照，另续512步。PAUSE_EARTH.bat 暂停，STOP_EARTH.bat 正常停机。按本次交付，当前为修订16体1132步测试分支，已停机。
- DEVELOP_EARTH.bat 新世界用修订更新。START_EARTH.bat 新世界用原更新，后者有饱和风险。默认16体，延时0.04秒，512步。新建改变 sessions/current，旧目录仍保留。可在此目录执行 python -B earth.py develop --n 16 --steps 512 --seed 391001。调整节奏 python -B earth.py speed --delay 0.1。新建使用 --domain 0 至3，--capacity 0 至128。原方案 start 另可用 --mode frozen、weight、structure、noBody、cut、noMemory、noAudio。
- MONITOR_EARTH.bat 只读最近一块的世界图，绿色是主体，棕色是物体。画面对应最近保存的模拟步，静止也可能是已结束。STATUS_EARTH、CHECK_EARTH、EXPORT_EARTH 分别查看状态、检查当前日志与快照、导出当前分支 CSV。推荐停机后导出。
- 计算使用 CPU，限制 BLAS 线程，主循环单写者，压缩单独线程。每块前检查可用内存和提交余量950 MiB、盘余7 GiB、单会话2 GiB软限，最后一块可能越限。多个会话和导出会累计占用空间。无游戏自动检测，不建议后台无人值守长跑。若异常中断，只信任 latest.json 校验通过的状态。不要手改数据。
- 不要直接以 local.py 恢复修订版。earth.py 保存并选择更新类型，早期科研原始快照由 branch.py 根据已封存目录选择规则。

## 核验

在本目录依次运行 python -B seal.py、python -B tests.py -v、python -B validation.py、python -B recheck.py。后两项读取实验原件并核对结果。父目录 python -B check15.py 核验祖先。运行时 sessions 不纳入历史总清单，另验 CHECK_EARTH。控制测试 test_controls.py 为全新 sessions 设计，已有当前会话时不要直接运行。

## 独立重做

在另一副完整父目录中另建空实验目录，复制这里的 Python、批处理、Markdown 和 data/genesis.npz、data/stage1.json、data/stage7.json（标明为继承先导）。不要覆盖任何原数据。按 run8.py、transfer.py、interventions.py、assessment.py、verify.py、bounded.py、innovation.py、confirm.py、recheck.py、specificity.py 顺序用 python -B 各自运行。原始脚本以独占方式创建结果，封存工作目录不支持原地重跑。新增工具会让重新生成的源码清单多出文件，时间、资源和压缩字节不作为效果指标。只读复算已经执行，尚未在第二台机器完整重跑。
