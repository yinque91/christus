# 本机运行
保留当前目录结构。双击 START_XIII.bat，或在本目录执行 python -B launch13.py 161004 2，参数为161000–161031与0–2。默认首支。只读重演真实数值计算，打印变化槽并核对正式结果，不追加实践，不连接生产。Windows Python 3.12.10、NumPy 2.5.4。依赖继承的 runtime-source、本机 Affect09/deps、WPHR 环境与同级 Sight07 等，非独立安装包。
## 审核
执行 python -B release13.py verify 核对完整交付。git log -1 查看本地提交。大体积历史、轨迹、个人状态仅保存在本地，以清单绑定，不上传。清单不含自身、Git、锁和运行缓存。
## 从头复算
仅在另一空目录复制继承材料和代码，保留同级依赖，重定位新副本数据库的检查点引用。不要运行一次性 audit13core.py 或 freeze13.py 覆盖已有文件。保留 PROTOCOL_XIII.json，排除 traces13 和新增分析结果，按序 python -B 运行 run13.py、practice13.py、score13.py、independent13.py、verify13.py、resume13.py、diagnose13.py、test13.py。不得加 -O。verify13 生成中点，resume13 从中点恢复。各脚本写入采用独占创建，已完成组按索引查验跳过。部分组缺少完成索引时保留现场，在新副本重算，不覆盖。原始组时间、压缩头可能不同，比较数值内容。
运行器每组检查 STOP、PAUSE13 标志、单实例锁、7 GiB 磁盘余量、900 MiB 内存余量和850 MiB轨迹软上限。原样封存的副本只用只读入口，完整恢复脚本会产生副本审计写入。
