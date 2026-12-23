from run13 import *
assert __debug__ and not list(Z13.iterdir())
files=list(root.glob('*.py'))+list((root/'runtime-source').rglob('*.py'))+[root/f for f in ('origin13.json','pilot13.json','PRE_REGISTRATION_XIII.md','SHA256SUMS_XII.txt')]
put('PROTOCOL_XIII.json',dict(at=time.time(),slots=192,modes=modes,parents=list(range(161000,161032)),seeds=list(range(201100,201132)),python=sys.version,numpy=np.__version__,code={f.relative_to(root).as_posix():sha(f) for f in files}))
print(sha(root/'PROTOCOL_XIII.json'))
