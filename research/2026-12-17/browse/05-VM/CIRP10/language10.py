"""Detached expression only. This module does not instantiate a subject or access actions."""
from branch import ROOT
from brain10 import *
from christus_hybrid_local.engine import DEFAULT_MODEL,DEFAULT_SERVER,LocalCognitiveEngine,parse_json_object
from migrate10 import sha
import re,time
def express(b):
 i=int(np.argmax(b.eye.counts));count=int(b.eye.counts[i])
 if not count:raise ValueError('no learned prototype')
 v=b.eye.protos[i]
 b.linguistic=b.net.event({C:np.r_[v,b.eye.pairs[i]],L:v,M:b.net.z[M]})[L].copy()
 return dict(id=i,count=count,mean_gray=round(float(v.mean()),4),contrast=round(float(v.std()),4),grid3x3=v.round(3).tolist())
def check(obj,code):
 return isinstance(obj,dict) and obj.get('id')==code['id'] and obj.get('count')==code['count'] and bool(re.search('[一-鿿]',str(obj.get('description',''))))
def test():
 start=time.monotonic();b=Cortex.restore(ROOT/'data/offline.npz')
 record=dict(source='local_Qwen_expression_only',model=str(DEFAULT_MODEL),model_hash=sha(DEFAULT_MODEL),
   binary_hash=sha(DEFAULT_SERVER),authority=False,input=express(b),outcome='NOT TESTED')
 engine=LocalCognitiveEngine(context=1536,n_gpu_layers=99,log_path=ROOT/'data/qwen.log')
 try:
  engine.start()
  resp=engine.complete_meta([dict(role='system',content='只输出 JSON 对象，原样保留数字 id 和 count，description 用中文描述这个无名视觉原型的亮度及空间变化。count 是更新次数，灰度 0 黑 1 白。不要猜测现实物体或意图。/no_think'),dict(role='user',content=json.dumps(record['input']))],temperature=0,seed=61993,max_tokens=200,timeout=65)
  record.update(response=resp,outcome='FAIL')
  record['parsed']=parse_json_object(resp['content'])
  if check(record['parsed'],record['input']):record['outcome']='PASS'
 except Exception as exc:record['error']=repr(exc)
 finally:
  engine.close();record.update(seconds=time.monotonic()-start,calls=engine.requests)
  with (ROOT/'data/E08.json').open('x',encoding='utf8') as f:json.dump(record,f,ensure_ascii=False,indent=1)
 print(record['outcome'],record.get('parsed',record.get('error')))
if __name__=='__main__':test()
