# CHRISTUS-CIRP25 · Phase XVIII

本地目录 RESEARCH_ROOT/CHRISTUS-CIRP25/PhaseXVIII。保留完整父目录与上轮依赖。Windows Python 3.12、NumPy 本机环境，继承 CPU 低优先级、单线程数学库与离线审计钩子。实验结束，无常驻程序。计算线程按奇偶分片，分片互斥，不影响父目录的运行锁。硬件共享仍可能有短时负载。没有修改生产配置。

## 复核
先 python -B seal18.py。再依次执行 python -B verify.py growing、python -B score.py、python -B verify.py evaluation、python -B controls.py report、python -B balance.py report。既有结果严格比较，异机浮点差异可能导致逐值校验失败。基础回归为 python -B ../CHRISTUS-EARTH/tests.py -v。seal18.py 校验新证据，父级原件另用 PhaseXVII/check.py、check15.py、CHRISTUS-EARTH/seal.py。Git 提交源码、协议、摘要及清单，原始数组保存在本地。

## 追溯
data/kk_r 为祖先世界 k 与上轮环境方向 r。L 为推力旋转方向，V 为表面，均取 ±1。每一条件的384、512文件为状态，同名 _log 为1–384、385–512的轨迹，含感知 z、身体 body、执行 a、潜变量 h 与 c、通讯、成本及 extra 事件。每体按 genesis 第3k至3k+2行继承。读取举例：
 
    python -B -c "from grow import *; h=Scene.restore(loc(0,-1)/'L1V1_512.npz');print(h.w.tick,h.w.law,h.w.skin,h.d.core.steps)"

用 Scene.restore 保留动力学和更新类型。512时刻物理与外观已归零。续接384时必须按协议将 h.w.law 与 h.w.skin 归零。另开目录保存后续状态。不得用原版 Habitat 恢复。bank.npz 为统一测试带及逐次反事实速度，features.npz 为完整、仅槽位权重、仅连线三种条件下活动均值。behavior.npz 轴序为时间点、成长规律、成长外观、流场、测试规律、步、个体、变量。controls.npz 包含打乱、纯感官与重放，equal.npz 为配平后活动。data/readout.npz 记录干预真值和逐折解码。结果 JSON 中 raw 保留32组差值。

## 独立重做
在另一个完整父副本的空同级目录放入本轮 py 与 PROTOCOL.md。每条命令使用 python -B 前缀，按序执行 grow.py seal、grow.py 0、grow.py 1、measure.py seal、measure.py 0、measure.py 1、score.py、controls.py 0、controls.py 1、controls.py report、verify.py growing、verify.py evaluation、balance.py seal、balance.py 0、balance.py 1、balance.py report。上一次结束再开始。0/1可并行。PAUSE 和 STOP 标记在安全边界检查，恢复需解除标记后重新执行对应分片。输出会跳过已保存单元，异常中断先核验文件。不要在已封存目录重启生成。score_first_attempt.py 仅保存历史失败算法，不是运行入口。
