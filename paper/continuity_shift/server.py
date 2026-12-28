"""Private reset perturbation: only ordinary observations return to the acting process."""
from pathlib import Path
import json,sys
import numpy as np
R=Path("/tmp/continuity_shift");A=Path("/tmp/continuity_acquisition")
sys.path.insert(0,str(R/"code"))
from physics import apply
sys.argv=[sys.argv[0],str(A)];sys.path.insert(0,str(A))
from native_probe import Recorder
p=json.loads((R/"protocol.json").read_text());cases={c["suite"]+"_"+str(c["task"]):c for c in p["cases"]}
frozen=json.loads((R/"calibration.json").read_text())["cases"]
def layout(env,m):
    tag=m["suite"]+"_"+str(m["task_id"]);direction=np.array(frozen[tag]["direction"])
    status=m["layout"];mult={"sham":0,"plus":1,"minus":-1}[status]
    obs,audit=apply(env,cases[tag]["target"],mult*direction)
    dst=R/"reset_audits"/(tag+"_"+str(m["init_id"])+"_"+status+".json")
    if dst.exists():assert json.loads(dst.read_text())==audit
    else:dst.write_text(json.dumps(audit,indent=2)+"\n")
    return obs
base=A/"sim_server.py";text=base.read_text();key='        initial = free_objects(env.env) if os.environ.get("GRIP_PAIRS") else {}'
assert text.count(key)==1
text=text.replace(key,'        obs = layout(env,m)\n'+key)
source=Path("/tmp/continuity_grip/code/server.py").read_text()
hooks=source[source.index('needle="bench ='):source.index('exec(compile(')]
ns={"base":base,"text":text,"np":np};exec(hooks,ns)
text=text.replace(ns["needle"],ns["inject"]+ns["needle"]).replace(ns["hook"],ns["opcode"]+ns["hook"])
exec(compile(text,str(base),"exec"),dict(__name__="__main__",Recorder=Recorder,layout=layout))
