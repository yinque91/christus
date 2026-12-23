from fork import *
dest=V/'MFSC11_Observe'
dest.mkdir()
lock=read(P/'lock11.json')
assert all(sha(P/k)==h for k,h in lock.items())
assert [k for k,h in lock.items() if sha(R/k)!=h]==['branch.py']
for p in [*R.glob('*.py'), R/'live',R/'runtime-source',R/'christus_hybrid_local',R/'runs',R/'protocol10.json',R/'design11.json',R/'lock10.json',R/'access_restrictions.json',R/'parent.json']:
 if p.is_dir():shutil.copytree(p,dest/p.name)
 else:shutil.copyfile(p,dest/p.name)
(dest/'data').mkdir()
shutil.copyfile(P/'data/effects11.json',dest/'data/effects11.json')
lock['branch.py']=sha(dest/'branch.py')
for f in (dest/'runtime-source').rglob('*'):
 if f.is_file():lock[f.relative_to(dest).as_posix()]=sha(f)
write(dest/'lock11.json',lock)
for p in (dest/'live').rglob('*.db'):
 with sqlite3.connect(p) as con:
  if con.execute("select 1 from sqlite_master where name='checkpoints'").fetchone():
   con.execute('update checkpoints set path=replace(path,?,?)',(str(R),str(dest)))
print(dest)
