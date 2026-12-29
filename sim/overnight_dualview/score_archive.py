"""Independently verify a complete paired camera archive and render its native replay."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
from PIL import Image
from motor_design import sha, write
from native_reader import build


def check(root,arm):
    assert root.name==arm
    base=root/"outputs"/arm
    files={}
    for line in (base/"producer.sha256").read_text().splitlines():
        value,path=line.split("  ",1)
        assert path not in files and sha(root/path)==value,path
        files[path]=value
    samples=[p for p in files if p.startswith(f"source/data/{arm}/episodes/")]
    assert len(samples)==1314
    source={k:json.loads((base/f"source_{k}.json").read_text())["source"] for k in ("repeat","dual")}
    for split in ("train","validation"):
        for attr in ("target","ticks","episodes"):assert source["dual"][split][attr]==source["repeat"][split][attr]
    early=json.loads((base/"early_control_parity.json").read_text())
    assert early["early_and_synchronized_split_digests"]==source["repeat"]
    assert early["old_front_file_manifest"]==sha(root/"early_proof/front_digests.json")
    result=json.loads((base/"scores.json").read_text());assert result["complete"] and result["matched_starts"]==240
    starts=collections.defaultdict(dict);groups=collections.defaultdict(lambda:[0,0,0,0])
    for path in files:
        if not path.startswith(f"outputs/{arm}/native/")or not path.endswith(".npz"):continue
        with np.load(root/path)as data:
            tag=str(data["actor"]);view,sd=tag.split("_");seed=int(sd)
            assert files[f"outputs/{arm}/models/{tag}.pt"]==str(data["checkpoint"])
            assert files[f"outputs/{arm}/locks/{tag}.json"]==str(data["lock"])
            ticks=int(data["steps"]);assert len(data["wrist_img"])==len(data["img"])==ticks
            cmd=data["a"];launch=data["launch"];props=data["proposal"];assert np.array_equal(launch,np.arange(0,ticks,10))
            assert np.array_equal(cmd,np.concatenate([p[:10]for p in props])[:ticks])
            key=(str(data["suite"]),int(data["task"]),int(data["init"]),seed)
            assert view not in starts[key];starts[key][view]=data["start"].tolist()
            counts=groups[str(data["exposure"]),view];sub=data["terminals"]
            counts[0]+=1;counts[1]+=int(data["success"]);counts[2]+=bool(len(sub))
            counts[3]+=bool(((data["rise"][:,sub]>=.025)&data["grasp"][:,sub]).any())
    assert len(starts)==240 and sum(len(v)for v in starts.values())==480
    for (exp,v),c in groups.items():
        g=result["groups"][exp]["rates"][v]
        assert c==[g[k]for k in ("trials","successes","eligible","held_lift_25mm")]
    out=dict(arm=arm,physical_rollouts=480,paired_cases=240,match_digests=len(files),source_episodes=1314,
             same_initials=sum(v["repeat"]==v["dual"]for v in starts.values()),prefix_exceptions=len(result["prefix_exceptions"]),
             producer=sha(base/"producer.sha256"),protocol=sha(root/"motor_protocol.json"),
             native_scores=sha(base/"scores.json"),groups={"/".join(k):v for k,v in groups.items()})
    write(root/"verified.json",out);return out


def contact_sheet(root,arm):
    """Use one preselected instruction in each suite, with complete real views for both policies."""
    base=root/"outputs"/arm;dest=root/"native_panels";dest.mkdir(exist_ok=True)
    for suite in ("spatial","object","goal","10"):
        paths={mode:base/"native"/f"{suite}_t00_i14_{mode}_11.npz"for mode in ("repeat","dual")}
        rows=[];labels=[]
        for mode,p in paths.items():
            with np.load(p)as f:
                ts=f["frames"];end=ts[-1];idx=np.searchsorted(ts,np.linspace(0,end,7),side="left").clip(0,len(ts)-1)
                for channel in ("rgb","wrist_rgb"):
                    rows.append(f[channel][idx]);labels.append(f"{mode} / {channel}, goal {int(f['success'])}, ticks {ts[idx].tolist()}")
        h,w=rows[0][0].shape[:2];from PIL import ImageDraw
        sheet=Image.new("RGB",(7*w,4*(h+24)),(29,35,38));draw=ImageDraw.Draw(sheet)
        for i,(r,name)in enumerate(zip(rows,labels)):
            y=i*(h+24);draw.text((4,y+4),name,fill=(230,233,231))
            for j,rgb in enumerate(r):sheet.paste(Image.fromarray(rgb),(j*w,y+24))
        sheet.save(dest/f"{suite}.jpg",quality=92)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("arm",choices=("ordered","static"))
    a=p.parse_args();print(check(a.root,a.arm));contact_sheet(a.root,a.arm);build(a.root,a.arm)
