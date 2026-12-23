# Windows 本机重演
双击 START_XIV.bat 或在 D 盘本目录使用 python -B launch14.py 161004 2 full。取值161000–161031、0–2和协议臂名。只读运行60槽并核对原始记录，不接通生产，不启动常驻任务。使用本机 Python 3.12 及 WPHR 依赖路径，版本记录见 PROTOCOL_XIII.json。必须在当前副本目录内运行。旧版本在线入口仅归档，数据库存有旧路径，勿启动。
完整交付校验用 python -B seal14.py verify。完整复算只在另一独立副本执行，保留原封存输入，排除新结果文件与 runs14、evaluation14 两个输出目录。保留 PROTOCOL_XIV.json，无需再次 freeze。按序运行 python -B formal14.py、python -B replay14.py、python -B analysis14.py、python -B independent14.py、python -B test14.py。验证程序写入新报告，拒绝覆盖。已完成组检查索引后跳过，未完成组保留现场，另复制重算。重演程序封存组读锁独立于训练写锁。STOP、PAUSE14 在组界检查，7 GiB、900 MiB 及1.5 GiB轨迹软上限，CPU单线程数值计算。
大文件和分支原始状态只在本地保存，Git 记录代码、报告、摘要及数据哈希。独立复算读取存档预测与真实后果重算，不是独立新样本复现。
