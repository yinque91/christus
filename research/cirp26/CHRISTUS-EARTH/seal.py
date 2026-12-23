from base import *
target=ROOT/'SHA256SUMS_XVI.txt'
if __name__=='__main__':
 paths=[parent/'SHA256SUMS_XV.txt']+[p for p in ROOT.iterdir() if p.suffix in ('.md','.py','.bat')]+[p for p in DATA.rglob('*') if p.is_file() and p.suffix!='.lock']
 def build():
  return ''.join(digest(p)+'  '+p.relative_to(parent).as_posix()+'\n' for p in sorted(paths))
 if '--seal' in sys.argv:
  with target.open('x',encoding='utf8',newline='\n') as f:f.write(build())
 assert build()==target.read_text('utf8')
 print('PASS',len(paths),sum(f.stat().st_size for f in paths),'bytes',digest(target))
