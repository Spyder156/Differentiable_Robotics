"""Independent pose-free policy audit: rerender labelled first images only after all trajectories are final."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
S=Path("/tmp/continuity_shift");B=Path("/tmp/continuity_reference")
sys.path.insert(0,str(B/"code"));sys.path.insert(0,str(S/"code"))
from capture import open_env,sim,IMAGE_CONVENTION_MAPPING,macros
from physics import apply
P=S/"pixel_audit"


def Capture(c,ini,condition,v):
    key=c["suite"]+"_"+str(c["task"])+"_"+str(ini)+"_"+condition
    d=P/(key+".npz")
    if d.exists():return
    e,o=open_env(dict(suite=c["suite"],task=c["task"],init=ini))
    try:
        if condition in ("sham","plus","minus"):o,_=apply(e,c["target"],v)
        im,q,_=sim.pack(o);camera=hashlib.sha256(im.tobytes()+q.tobytes()).hexdigest();physical=sim.seal(e,o)
        n=e.env;m=n.sim.model;scene=n.sim.render(width=256,height=256,camera_name="agentview",segmentation=True)
        scene=scene[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1,::-1];ids=scene[:,:,1];kind=scene[:,:,0]
        lookup={}
        for group in (getattr(n,"fixtures_dict",{}),getattr(n,"objects_dict",{})):
            for name,obj in group.items():
                for g in set(getattr(obj,"contact_geoms",()))|set(getattr(obj,"visual_geoms",())):lookup[m.geom_name2id(g)]=name
        for a in np.unique(ids[kind==5]):
            if int(a) not in lookup:lookup[int(a)]=str(m.geom_id2name(int(a)) or ("geometry_"+str(a)))
        labels=["background"]+sorted(set(lookup.values()))
        indexed=np.zeros(ids.shape,np.uint16)
        for gid,name in lookup.items():indexed[(ids==gid)&(kind==5)]=labels.index(name)
        assert c["target"] in labels
        with d.with_suffix(".part").open("wb") as f:np.savez_compressed(f,rgb=im,labels=labels,index=indexed,camera=camera,initial=physical,target=c["target"])
        d.with_suffix(".part").replace(d)
        print(key,flush=True)
    finally:e.close()


def main():
    assert (S/"COMPLETE").is_file() and (B/"COMPLETE").is_file();P.mkdir(exist_ok=True)
    proto=json.loads((S/"protocol.json").read_text());cases=json.loads((S/"calibration.json").read_text())["cases"]
    for c in proto["cases"]:
        for i in proto["source_only_inits"]:Capture(c,i,"calibration",None)
        for i in (23,46):Capture(c,i,"ordinary",None)
        row=cases[c["suite"]+"_"+str(c["task"])]
        if row:
            for name,sign in (("sham",0),("plus",1),("minus",-1)):
                Capture(c,proto["fresh_init"],name,sign*np.array(row["direction"]))
    (P/"COMPLETE").write_text(str(time.time()))
if __name__=="__main__":main()
