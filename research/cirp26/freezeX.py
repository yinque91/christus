from init6 import *
import time
p=dict(time=time.time(),hash={k.relative_to(root).as_posix():sha(k) for k in [*root.rglob('*.py'),*root.glob('ix/*'),root/'pilotX.json',root/'inheritX.json',root/'live/long02.db']},
 parents=list(range(161000,161032)),seeds=list(range(171104,171136)),pilot=170001,
 design='Offline, one historical origin 4709, 32 paired historical blocks. Calibration excludes all new evaluation streams. Native 184 extra steps after 72, 8 x 23 blocks. Prior IX tests excluded. Blind six permutations minimum centered squared error, unique assignment of five-action mean residual against IX early probes, fresh held domain 2/3. Ties failures. Statistical-only suffix to 1024/4096. No pooling branches.',
 x02='Before outcome forecast squared position error <=1 (Brier), bounded error, action Brier, gain of previous event on current chosen action and improvement probability excluding first event. Arms own, external only, three-branch pool, peer, shuffle, own average, frozen, same-size nonlinear. Also compare global 96 historical pooled predictor post hoc separately. Testing prequential. No access to primary scores.',
 primary=['blind256','env','pool','peer','social','regulate','nonTie'],
 direction='blind256 unique successes upper tail p=1/6. env pool peer = accuracy Brier control minus self all 184 steps, require all. social = own action likelihood among shuffled actual triplets minus chance, ties proportional. regulate = no model minus learned same-cost 12-step all-action MSE on independent forks from 256. nonTie = fraction decisions changed by regulation swap on strictly untied native choices (descriptive only if no eligible, assign zero).',
 statistics='32 unique parents, fixed maximal N. 7 comparisons Bonferroni, two-sided exact sign on seed means ignoring 1e-12 ties except blind. 95% descriptive t intervals 2.04. 24+ wins needed without ties, power ~.825 at .8. null results not equivalence. No exclusions. All subsidiary probes exploratory. Freeze each separate intervention generator before use. Stop on STOP, PAUSEX, 7GiB free disk, 900MiB RAM, 600MiB output soft cap; CPU idle one thread; no network/LLM.',
 gate='No production change. No inference of consciousness. No endogenous self-model claim unless history beats controls and improves actionable held choices beyond simple learning.')
put('PROTOCOL_X.json',p)

