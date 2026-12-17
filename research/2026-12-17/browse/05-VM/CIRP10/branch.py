from pathlib import Path
import sys,os,time,json,hashlib,sqlite3,uuid
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
STATE=ROOT/'live'
Q=Path('D:/CHRISTUS_Sight02')
CODE=Q/'runtime/CHRISTUS'
sys.path[1:1]=map(str,[CODE,CODE/'CHRISTUS-DATA-01',Q/'runtime/deps',Path.home()/'Documents/deepseek-harness/default-workspace/WPHR/.venv/Lib/site-packages'])
os.environ.update(CHRISTUS_QWEN="0",CHRISTUS_EXTERNAL_LLM="0",OPENBLAS_NUM_THREADS="1")
from christus_hybrid_local.unified_state import UnifiedSubjectState
from cognition_adapter.adapter import DataAdapter
from world01 import LearningGoal,imagine,finish,sense,ActionArbitrator,space,proposals
from network01 import log
def load():
 u=UnifiedSubjectState.load(STATE/'unified_subject.json')
 u._ledger02=str(STATE/'long02.db')
 with sqlite3.connect(u._ledger02) as db:
  last=json.loads(db.execute('select data from observed order by seq desc limit 1').fetchone()[0])
  if 'routes03' not in space(u):
   from effects03 import observe
   book=space(u).setdefault('routes03',{})
   for raw, in db.execute("select data from observed where kind='READ' order by seq"):
    exp=json.loads(raw).get('web_experience')
    if exp:observe(book,exp)
 assert last['step']==u.step
 return u
def restore():
 u=load();a=DataAdapter(STATE/'subject',persist=True)
 a.world.unified_mode=True
 ck=a.subject.restore()
 assert a.subject.clock.step==u.step and str(a.subject.subject_state.subject_id)==u.subject_id
 assert Path(ck.path).resolve().is_relative_to(STATE)
 print('restored',u.step,u.subject_id,ck.path)
 return SimpleNamespace(unified=u,state_root=STATE,runtime=SimpleNamespace(adapter=a),memory=None)
def save(s):
 ck=s.runtime.adapter.subject.save_checkpoint('CIRP10')
 s.unified.save(STATE/'unified_subject.json')
 return ck.sha256
if __name__=='__main__':
 s=restore();print(len(proposals(s.unified)));s.runtime.adapter.close()






