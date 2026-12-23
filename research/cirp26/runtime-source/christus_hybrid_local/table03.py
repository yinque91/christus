"""Deterministic rail table. The actuator changes a local environment, not hardware."""
from dataclasses import dataclass,asdict
import random,math

SEED=105603
ACTIONS=(-.45,.38,.7,1.)

@dataclass
class Table:
    uid:str
    x:float
    peer:float
    r:float
    width:float
    aperture:float
    depth:float
    anchored:bool
    mass:float
    shape:int
    screen:float
    drift:float
    velocity:float=0.
    other_velocity:float=0.

    def visible(self):
        return dict(id=self.uid,x=self.x,peer=self.peer,r=self.r,width=self.width,
                    opening=self.aperture,depth=self.depth,shape=self.shape,
                    screen=self.screen,velocity=self.drift)

    def run(self,impulse):
        a,b=self.x,self.peer
        self.velocity=self.drift+impulse
        path=[]
        for tick in range(60):
            old=self.x
            self.x+=self.velocity/60
            self.peer+=self.other_velocity/60
            self.velocity*=.988
            self.other_velocity*=.988
            hit=False
            enter=self.aperture>=2*self.r
            limit=self.peer+(self.depth if enter else 0)-self.r
            if self.x>=limit:
                hit=True
                self.x=limit
                if not self.anchored:
                    self.other_velocity=(self.velocity+self.mass*self.other_velocity)/(1+self.mass)
                self.velocity=self.other_velocity
            self.x=max(self.r,self.x)
            if self.x==self.r:self.velocity=0.
            if self.peer+self.depth>1.:
                self.peer=1.-self.depth
                self.x=min(self.x,self.peer+(self.depth if enter else 0)-self.r)
                self.other_velocity=self.velocity=0.
            occluded=abs(self.x-self.screen)<.032
            inside=enter and self.peer+self.r<=self.x<=self.peer+self.depth-self.r+1e-9
            path.append(dict(t=tick+1,x=self.x,peer=self.peer,visible=not occluded,
                contact=hit,inside=inside,observed_x=None if occluded else self.x))
        # Endpoints measured by the local actuator encoder, including under cover.
        return path,[self.x-a,self.peer-b,float(any(p["contact"] for p in path)),
                     float(path[-1]["inside"]),float(any(not p["visible"] for p in path))]

def make(i):
    rng=random.Random(SEED+i//6)
    modes=list(range(6))
    rng.shuffle(modes)
    mode=modes[i%6]
    r=random.Random(SEED*1000+i)
    x=r.uniform(.12,.22)
    size=r.uniform(.026,.046) if i<48 else r.uniform(.021,.052)
    peer=x+r.uniform(.15,.29) if i<48 else x+r.uniform(.12,.34)
    obj=Table(f"table-{i:03}",x,peer,size,r.uniform(.05,.12),
        [0,0,.14,.14,.065,.065][mode],r.uniform(.135,.19),
        mode%2==0,r.uniform(.6,2.),(i//6+mode)%3 if i<48 else 3+i%2,
        x+r.uniform(.075,.38),r.uniform(-.025,.045))

    if i>=72:
        # Reuse the focal body but change the peer. No test labels in cues.
        identity=(i-72)%6
        obj.uid=f"body-{identity}"
        obj.r=.026+identity*.003
        obj.shape=identity%3
        obj.aperture=0 if ((i-72)//6+identity)%2 else .14
    return obj

def cues(obs,a):
    return [a,obs["peer"]-obs["x"],obs["opening"]-2*obs["r"],obs["depth"],
            obs["screen"]-obs["x"],obs["velocity"],obs["r"],obs["width"],obs["shape"]/4]


