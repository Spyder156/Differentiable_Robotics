"""Recover raw per-control camera history for previously successful source demonstrations."""
import hashlib
import json
import os
import subprocess
import sys
import live
from pathlib import Path
import numpy as np
from driver import ROOT,Camera,h,fields
from live import vector
from stream import save,finish

class CoverageEngine(live.Engine):
    def __init__(self,index):
        self.socket=ROOT/f"coverage_{os.getpid()}_{index}.sock"
        env=dict(os.environ,MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",LIBERO_CONFIG_PATH="/workspace/sim/cfg",
                 ACQUISITION_ROOT=str(ROOT/"reference"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        self.proc=subprocess.Popen(["/workspace/sim/venv/bin/python","-u",str(ROOT/"study/coverage_env.py"),str(self.socket)],
                                   env=env,stdout=sys.stderr,stderr=sys.stderr,stdin=subprocess.DEVNULL)

def main():
    live.Engine=CoverageEngine
    spec=json.loads((ROOT/"coverage_protocol.json").read_text())
    cam=Camera(ROOT/"inputs",Path(os.environ["INERTIA_V1C"]));vector.camera=cam
    with np.load(ROOT/"coverage_source.npz") as archive:
        def case(row):
            rid=row["id"];get=lambda k:archive[rid+"__"+k]
            actions=get("a");poses=get("q");fork=int(get("fork"));front=get("front");wrist=get("wrist")
            snaps={int(t):i for i,t in enumerate(get("frames"))}
            obs=yield("reset",dict(cmd="reset",row=dict(row,coverage_resolution=128)))
            assert str(get("initial"))==obs["initial"],(rid,"archive initial")
            archive_initial=obs["initial"];states=[];prefix=hashlib.sha256();differences=[0,0];previous=np.zeros(7,"f")
            for t in range(len(actions)+1):
                im,w,q=obs["img"],obs["wrist"],obs["q"];states.append(obs["physics"])
                assert np.array_equal(q,poses[t]),(rid,t,"archive q")
                if t<=fork:
                    for item in (im,w,q,previous):prefix.update(np.ascontiguousarray(item).tobytes())
                if t in snaps:
                    i=snaps[t];differences[0]+=int(h(im[::2,::2])!=front[i]);differences[1]+=int(h(w[::2,::2])!=wrist[i])
                if t==len(actions):
                    assert obs["done"],(rid,"archive terminal")
                    break
                obs=yield("step",dict(cmd="step",a=actions[t].tolist()));previous=obs["applied"]
            obs=yield("reset",dict(cmd="reset",row=row))
            language=obs["instruction"];idx=cam.ids[cam.clean(language)];policy_initial=obs["initial"]
            trace=fields("z q prev ticks a");previous=np.zeros(7,"f")
            for t in range(len(actions)+1):
                im,w,q=obs["img"],obs["wrist"],obs["q"]
                assert np.array_equal(q,poses[t]) and obs["physics"]==states[t],(rid,t,"256px state")
                assert im.shape[:2]==(256,256)
                if t==len(actions):
                    assert obs["done"],(rid,t,"terminal")
                    break
                assert not obs["done"],(rid,t,"unexpected terminal")
                z=yield("encode",im)
                for k,v in (("z",z.copy()),("q",q.copy()),("prev",previous.copy()),("ticks",t),("a",actions[t])):trace[k].append(v)
                obs=yield("step",dict(cmd="step",a=actions[t].tolist()));previous=obs["applied"];assert np.array_equal(previous,actions[t])
            save("coverage/observations/"+rid+".npz",dict(**{k:np.asarray(v) for k,v in trace.items()},id=rid,arm="early_retry",
                success=True,fork=fork,task_index=idx,prefix_match=prefix.hexdigest()==str(get("prefix")),camera_differences=differences,
                source_frames=len(snaps),initial=archive_initial,policy_initial=policy_initial))
        resume=ROOT/"coverage_observed.txt"
        done=set(resume.read_text().splitlines()) if resume.exists() else set()
        pending=[r["row"] for r in spec["sources"] if r["row"]["id"] not in done]
        if pending:vector(pending,1,case)

if __name__=="__main__":
    try:main()
    finally:finish()
