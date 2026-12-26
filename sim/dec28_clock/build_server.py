"""Add two benchmark-only operations to the fingerprinted native LIBERO server."""
from pathlib import Path
import sys
src=Path(sys.argv[1]).read_text()
begin="    elif m[\"cmd\"] == \"fingerprint\":"
if src.count(begin)!=1:raise ValueError('Unknown native server')
extra='''    elif m["cmd"] == "target_origin":
        from world import target
        send(conn,float(target(env.env)[2][2]))
    elif m["cmd"] == "approach_probe":
        from world import probe
        send(conn,probe(env.env,obs,m["z"]))
    elif m["cmd"] == "move_subject":
        from world import move
        obs,meta=move(env,obs,m["amount"],m["seed"])
        img,state,wrist=obs_pack(obs)
        send(conn,dict(img=img,state=state,wrist=wrist,intervention=meta))
'''
Path(sys.argv[2]).write_text(src.replace(begin,extra+begin))
