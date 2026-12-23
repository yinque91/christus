# 设计与数据字典
冻结依据见 PRE_REGISTRATION_XIII.md、PROTOCOL_XIII.json。先导与正式分开。C1 的 A0–A5 依次是 legacy、H、core、A、F、off。C2 比较 A/B/J/randomPause/outside。C3 比较 A/E/recent/freq/error。C4 对照 noQ。C5 只兑现 A 的第一次申请，统一延至静默窗结束，以相同终点运行四个克隆。继承更新的两个延迟收益通道用零占位。C6 比较同地址间距和中点跨进程恢复。C7 比较同组三支。A–J 干预定义见 CAUSAL_ABLATION_XIII.md。
traces13 中 rest-n.gz 的 logs[i][臂].events 逐槽保存操作、地址、问题寄存器、干预前操作与地址、最高分及改写范数。requests 为槽号、操作、动作号、挂起地址。track-n-i.npz 按臂存第0至192步 h,c 及双精度终点。通过初态、种子和源码重建逐项竞争值。rest-n-i.zip 加同臂日志 W、trace、query、drive 及原预测器构成静默终点。对照臂共享原库和原权重，用终点数组与日志作为差量检查点。mid-n.gz 为精确重演重建的中点。probe-n.gz 含四条件原感知、预测、实际反馈、更新、独立测试，practice-n-i.zip 保存自选实践后状态。每组配套 JSON 校验文件。原始实验无任务、无新感知仅指静默窗，实践阶段另计。
记忆地址为分支内序号，0–183 对应 phaseX 的历史训练段，184–219 为 phaseXI 的 full.rows，220–243 为 phaseXII 的 live.active.rows。对应 bank.ids 末244个。激活用相同分支同一索引，不能在不同分支间直接等同。
