# Phase XIX 本机恢复与复核

保留 RESEARCH_ROOT/CHRISTUS-CIRP26 整体目录。Windows 本机 Python 3.12，继承原 NumPy 库路径。低优先级、单线程数学库、无网络。奇偶分片各有互斥锁。每阶段边界检查 PAUSE、STOP 文件，按既有进程守卫检查内存和磁盘。研究进程已结束。无常驻服务。Git 只提交文本、协议和清单，二进制留在本机。

1. 在本目录运行 python -B seal19.py。再运行 python -B verify19.py、python -B summary19.py、python -B peers.py 和 python -B ../CHRISTUS-EARTH/tests.py -v。禁用 -O。汇总按本机浮点逐值比对。异机复现未测。
2. data/kk_i 为第k组和第i个历史，i为 XVII 方向、XVIII 推力、XVIII 外观的笛卡尔积，负后正。s_192、s_256 为正负门控下的世界状态，_log 是对应时间段，含感知、活动、执行、实际推力、接触与账本。每个192步检查点后，令 h.w.gate=0 再续64步。256步终态已在共同环境。历史世界步与继承的个体核心步不同。
3. 只读示例 python -B -c "from run19 import *; h=Env.restore(path(0,0)/'1_256.npz'); print(h.w.tick,h.w.gate,h.d.core.steps)"。续跑使用 Env.restore，输出放在新的独立目录。
4. probe.npz 的 A 轴依次为流场、时间、版本、个体、运动通道。版本0为共同前缀对照，此后按时点192/256、方向负正、完整/权重/端点排序。live.npz 为闭环；replace.npz 每种方向的反事实顺序为接通、接通反向、外控、外控反向。loss.npz 为控制权切换。results.json 中 fork 列依次为接通反向速度差、外控身体最大差、外控h最大差、接通末拍h差及运动差、接通最初两拍h最大差。disconnected/restored 三项为第二通道功率占比差、二通道一阶差分均方之差、两运动通道均方根差。
5. 原件上不要再封存。独立重做时在另一完整父副本的空同级目录拷入本轮 py、PROTOCOL.md。依次以 python -B 运行 run19.py seal、run19.py 0、run19.py 1、test19.py seal、test19.py 0、test19.py 1、loss2.py seal、loss2.py run、summary19.py、peers.py。旧 loss.py 为保留的失败诊断，不是正式入口；verify19.py 同时读取历史 extra.json 以核验其原件，重做时一同保留。中断后检查临时文件和已写完的完整单元，解除暂停或停止标记再继续同一分片。不要混用不同世代的结果。
