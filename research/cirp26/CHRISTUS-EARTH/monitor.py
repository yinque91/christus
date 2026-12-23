"""Passive Tk view. Controls are single-use local signals, never passed to cognition."""
from pathlib import Path
import tkinter as tk
import json,time,math
root=Path(__file__).resolve().parent
def latest():
 f=root/'sessions/current'
 if not f.exists():return root/'data/colony'
 k=f.read_text().strip();assert k.isdigit()
 return f.parent/k
def screen():
 app=tk.Tk();app.title('CHRISTUS EARTH   /   XVI')
 app.configure(bg='#0b1c24');app.geometry('880x682')
 status=tk.StringVar();title=tk.StringVar()
 tk.Label(app,textvariable=title,bg='#0b1c24',fg='#81e5c3',font=('Microsoft YaHei',16)).pack(pady=12)
 cv=tk.Canvas(app,width=540,height=540,bg='#0e2631',highlightthickness=0);cv.pack()
 tk.Label(app,textvariable=status,bg='#0b1c24',fg='#d1e5ed',font=('Microsoft YaHei',10)).pack(pady=6)
 def render():
  try:
   folder=latest();m=json.loads((folder/'monitor.json').read_bytes())
   n=m['n'];s=540/(max(3,math.ceil(math.sqrt((2*n+6)/4)))*3)
   cv.delete('all');title.set(f"EARTH   /   {n} 个体     ·     {m['tick']} 步     ·     模拟 {m['seconds']:.1f} 秒")
   for i in reversed(range(len(m['positions']))):
    x,y=m['positions'][i];x*=s;y*=s;r=.37*s
    if i<n:
     u=math.hypot(*m['signals'][i]);q=r*(1+u)
     cv.create_oval(x-q,y-q,x+q,y+q,outline='#338d89')
    cv.create_oval(x-r,y-r,x+r,y+r,fill='#82e7c1' if i<n else '#c59962',outline='')
   state='已封存' if folder.name=='colony' else '暂停请求' if (folder/'PAUSE').exists() else '停止请求' if (folder/'STOP').exists() else '最近保存'
   status.set(f"{state}    绿点为主体 · 棕点为物体    平均能量 {m['energy']:.4f}    接触 {m['contacts']}    内存 {m['ramMiB']} MiB    换边 {m['edits']}")
  except (ValueError,FileNotFoundError,PermissionError,AssertionError):status.set('等待第一批记录')
  app.after(650,render)
 render();app.mainloop()
if __name__=='__main__':screen()
