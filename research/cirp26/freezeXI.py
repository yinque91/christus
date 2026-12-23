from init6 import *
import time
ps=[*root.rglob('*.py'),root/'SHA256SUMS_X.txt',root/'pilotXI.json',root/'CHRISTUS长期研究总纲.md',root/'live/long02.db']
put('PROTOCOL_XI.json',dict(time=time.time(),hash={p.relative_to(root).as_posix():sha(p) for p in ps},parents=list(range(161000,161032)),seeds=list(range(181100,181132)),pilot=180001,
 design='32 environment blocks x3 historical branches, 36 new steps x5 arms. Identical initial state per arm. Pilot shared one ancestor but novel stream excluded. Only current chosen feedback drives updating. 184 prior outcomes fit new router. Before action choose by learned conditional loss among inherited long memory, short retrieval and residual prediction. No reward or trigger. Passive predicts but uses native action. Frozen only freezes router. Full has extra observer-only donor router (frozen at entry).',
 primary=['correct','retain','agency','context','online'],
 endpoints='Per seed average across branches, scenes and five candidate actions of risk=MSE/(1+MSE), differences reference minus full. correct=native changed, retain=native stable, agency=passive all, context=mean all, online=frozen all. Outliers included only in all. Require all 5 positive adjusted tests for joint performance. No consciousness criterion. Choice, routing, uncertainty and regret exploratory only.',
 stats='two sided exact sign omit ties 1e-12. family .05/5. t descriptive intervals df31 2.04. At 32 inherited unique blocks 24 wins sufficient without ties. Detect large .8 win probability ~.825 power. No exclusions. No post-hoc sample expansion.',
 limits='one idle CPU process, no LLM, no network; 7GiB disk,900MiB RAM,420MiB phase cap, STOP/PAUSEXI at boundaries. No production write.'))

