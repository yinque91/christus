from verify_amd import *
def main():
 integrity()
 for name in ('results4','independent4','confirmed4','novelty4','alternative4','retention4'):
  assert (DST/f'{name}.json').exists()
 folder=DST/'transfer4'
 assert read4(folder/'scope.json')['script']==sha4(ROOT4/'transfer4.py')
 assert read4(DST/'confirm4_plan.json')['script']==sha4(ROOT4/'confirm4.py')
 for n in read4(ROOT4/'protocol4.json')['seeds']:
  meta=read4(folder/f'{n}.json')
  assert sha4(folder/meta['file'])==meta['sha']
 a=read4(DST/'results4.json');confirmed=read4(DST/'confirmed4.json')
 assert len(confirmed)==read4(DST/'novelty4.json')['summary']['novel_occurrences']
 assert len(read4(DST/'independent4.json')['seedwise'])==32
 assert (DST/'regression4.log').read_text('utf-8-sig').find('Ran 10 tests')>=0
 record=dict(frozen=sha4(ROOT4/'seal4.json'),verified_archives=96,all_primary=all(q['pass_test'] for q in a['comparisons'].values()),
  full_replay_branches=32,directional_rechecks=sum(q['reproduced'] for q in confirmed),genuine_open_creation='NOT ESTABLISHED',production_upgrade=False)
 print(record)
 if '--record' in sys.argv:write4(DST/'admission4.json',record)
if __name__=='__main__':main()

