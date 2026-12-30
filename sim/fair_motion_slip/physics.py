"""Finite-force grasp disturbance. This module runs only in the simulator environment."""
import os
from pathlib import Path
import sys

import numpy as np

base=Path("/workspace/fair_reference/sim_server.py")
sys.path.insert(0,str(base.parent))
sys.argv=[sys.argv[0],str(base.parent)]
from native_probe import Recorder


class Pulse:
    def __init__(self,env):
        self.rec=Recorder(env)
        self.trigger=None
        self.tick=0
        self.index=None
        self.sign=0
        self.geoms=None
        self.body=None
        self.original_force=None
        self.original_friction=None
        self.steps_forced=[]
        self.steps_slick=[]

    def restore(self):
        if self.geoms is not None:
            self.rec.m.geom_friction[self.geoms]=self.original_friction
            self.rec.d.xfrc_applied[self.body]=self.original_force

    def before(self):
        r=self.rec
        if self.trigger is None:
            for i in r.terms:
                if r.data["grasp"][-1][i] and r.data["rise"][-1][i]>=.025:
                    self.trigger=self.tick
                    self.index=i
                    self.body=int(r.m.geom_bodyid[r.geoms[i][0]])
                    self.geoms=np.array(sorted(set(r.geoms[i].tolist())|r.fingers[0]|r.fingers[1]),int)
                    self.original_friction=r.m.geom_friction[self.geoms].copy()
                    self.original_force=r.d.xfrc_applied[self.body].copy()
                    break
        if self.trigger is None or self.sign==0:
            return
        age=self.tick-self.trigger
        if 0<=age<6:
            r.m.geom_friction[self.geoms]=.02*self.original_friction
            self.steps_slick.append(self.tick)
        if 0<=age<4:
            r.d.xfrc_applied[self.body]=self.original_force
            r.d.xfrc_applied[self.body,1]+=self.sign*4.9*float(r.m.body_mass[self.body])
            self.steps_forced.append(self.tick)
        if age==4:
            r.d.xfrc_applied[self.body]=self.original_force
        if age==6:
            self.restore()

    def receipt(self):
        r=self.rec;self.restore()
        return dict(trigger=self.trigger,index=self.index,sign=self.sign,targets=r.terms,names=r.names,
                    applied=self.steps_forced,friction=self.steps_slick,
                    mass=None if self.body is None else float(r.m.body_mass[self.body]),
                    force_restored=self.body is None or bool(np.array_equal(r.d.xfrc_applied[self.body],self.original_force)),
                    friction_restored=self.geoms is None or bool(np.array_equal(r.m.geom_friction[self.geoms],self.original_friction)),
                    rise=np.asarray(r.data["rise"]),grasp=np.asarray(r.data["grasp"]),finger=np.asarray(r.data["finger"]),
                    pos=np.asarray(r.data["pos"]),clauses=np.asarray(r.data["clauses"]))


src=base.read_text()
needle="bench = benchmark.get_benchmark_dict()"
inject='''original_send=send
pulse=None
def send(conn,obj):
    global pulse
    if isinstance(obj,dict) and "img" in obj and "state" in obj:
        if m["cmd"]=="reset":pulse=Pulse(env)
        elif m["cmd"]=="step":pulse.tick+=1
        pulse.rec.record(obj["state"])
    return original_send(conn,obj)
'''
cmd='    elif m["cmd"] == "fingerprint":'
add='''    elif m["cmd"]=="set_pulse":
        assert pulse.tick==0 and m["sign"] in (-1,0,1)
        pulse.sign=m["sign"];send(conn,True)
    elif m["cmd"]=="pulse_receipt":
        send(conn,pulse.receipt())
'''
step='    elif m["cmd"] == "step":\n'
for n in (needle,cmd,step):
    assert src.count(n)==1
src=src.replace(needle,inject+needle).replace(cmd,add+cmd).replace(step,step+"        pulse.before()\n")
exec(compile(src,str(base),"exec"),dict(__name__="__main__",Pulse=Pulse))

