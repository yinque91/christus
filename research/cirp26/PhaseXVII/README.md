# 本机复核与续接

在 RESEARCH_ROOT/CHRISTUS-CIRP24/PhaseXVII 使用本机 Python 3.12 运行，保留父级 CHRISTUS-EARTH、runtime-source 和原有 NumPy 路径。不要使用 -O。全程 CPU 离线，低优先级，计算库单线程。没有接入原主体进程。

- python -B check.py 检验本阶段清单、共同条件、样本数和主效应复核。父目录 check15.py 与 CHRISTUS-EARTH/seal.py 分别校验历史。Git 仅保存源文件、结果与指纹，原始二进制保存在本地副本。
- python -B analysis17.py、python -B trace17.py、python -B isolate.py 读取原件复算。python -B verify17.py 单独重放每组三支中轮换的一支，用对偶公式核对两个时间点、两种经历和六个测试带。主效应全组另按两方向分别复算。128次抽核最大偏差6.30e−15以内，主效应偏差2e−18以内，64个世界1536步恢复后四步逐项一致。原版 tests.py 七项回归通过。异机复现未测。
- data/00_-1 至 31_1 为源轨迹。k组对应 genesis 行 3k 至 3k+2。每384步一个状态和日志，共320对。extra 包含换边、接触与转移。data/probeXX 保存评估输入、各分支误差、干预行为及他组经历重放数据。data/equal 为事后探索。results.json delta 的 raw 为32个配对差，personal 为16对。p2 仅两个主检验用作验收，其余不作正式结论。
- 示例只读恢复命令为 python -B -c "from life import *; h=Life.restore(folder(0,-1)/'state1920.npz'); print(h.w.tick,h.w.spin,h.d.core.steps)"。第1536步快照还保存成长规律，若从该步复演共同期需先令 h.w.spin=0。恢复类必须用 Life。每条轨迹均已停止，无自动常驻。后续新实验另建目录。
- 全新复现实验在另一独立父目录下同级空文件夹拷入本阶段 py 和 PROTOCOL.md。依次执行 python -B 加以下参数，每项退出后再执行下一项。life.py seal，life.py 0，life.py 1，evaluate.py seal，evaluate.py evaluate，evaluate.py swap，analysis17.py，trace17.py，verify17.py，equal.py，isolate.py。按世界或块跳过已落盘结果。成长阶段检查本目录 PAUSE、STOP 标志，跨阶段默认不自动启动。不要在封存目录重建。
