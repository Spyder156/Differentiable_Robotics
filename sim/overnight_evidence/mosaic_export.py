"""Lossless full-control-rate eight-observation archive ending at the registered acquisition decision."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()

def main(root):
    rosters=[json.loads(s) for s in (root/"manifest.jsonl").read_text().splitlines()]
    truth={r["id"]:bool(r["held_by_decision"]) for r in json.loads((root/"physics_inventory.json").read_text())["episodes"]}
    dest=root/"mosaic_transfer";dest.mkdir(exist_ok=True)
    meta=[];excluded=[];pack={};stats={}
    for split in ("newtask","newlayout","train","validation"):
        group=[r for r in rosters if r["split"]==split];counts={k:0 for k in ("included","terminated_before_decision","insufficient_past")}
        for b in range(0,len(group),50):
            data=[];observed=[]
            for r in group[b:b+50]:
                uid=r["id"]
                with np.load(root/"data"/split/(uid+".npz")) as f:
                    ticks=f["ticks"];decision=int(f["decision"]);exact=np.arange(decision-7,decision+1,dtype=np.int64);ix=np.searchsorted(ticks,exact)
                    target=int(f["truth_target"]);lang=str(f["language"]);name=str(f["truth_objects"][target]);g=f["truth_grasp"][:,target]
                    z=f["truth_positions"][:,target,2]-f["truth_z0"][target];h=g&(z>=.025);st=np.zeros_like(h)
                    st[2:]=h[2:]&h[1:-1]&h[:-2];available=(ticks>=int(f["ref_grasp"])-20)&(ticks<=decision)
                    y=bool(st[available].any());assert y==truth[uid]
                    description=dict(id=uid,split=split,task_name=r["task_name"],instruction=lang,source_tape=r["case"],target_index=r["target_idx"],target_object=name,
                        group=r["group"],init=r["init"],condition=r["mode"],decision=decision,held_by_decision=y)
                    if ix.max()>=len(ticks) or ix.min()<0 or not np.array_equal(ticks[ix],exact):
                        reason="terminated_before_decision" if ticks[-1]<decision else "insufficient_past"
                        counts[reason]+=1;excluded.append(dict(**description,reason=reason,first_observed=int(ticks[0]),last_observed=int(ticks[-1])));continue
                    prev=np.concatenate([f["previous"][None],f["actions"]],axis=0)
                    record=dict(rgb=f["rgb"][ix],q=f["q"][ix],prev=prev[ix],ticks=ticks[ix],id=uid,task_name=r["task_name"],instruction=lang,
                        group=r["group"],source_tape=r["case"],target_index=r["target_idx"],target_object=name,init=r["init"],split=split,
                        condition=r["mode"],held_by_decision=y,initial_digest=str(f["start"]),decision=decision)
                    observed.append(description);data.append(record)
            file=dest/(split+"_"+str(b//50).zfill(3)+".npz")
            if not data:continue
            arrays={k:np.stack([v[k] for v in data]) for k in data[0]}
            assert arrays["rgb"].shape==(len(data),8,128,128,3) and arrays["rgb"].dtype==np.uint8
            assert arrays["q"].shape==(len(data),8,8) and arrays["prev"].shape==(len(data),8,7)
            if not file.exists():
                tmp=file.with_suffix(".part")
                with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
                tmp.replace(file)
            else:
                with np.load(file) as f:assert all(np.array_equal(arrays[k],f[k]) for k in arrays)
            pack[file.name]=dict(n=len(data),bytes=file.stat().st_size,sha256=sha(file))
            for i,rec in enumerate(observed):meta.append(dict(**rec,file=file.name,row=i))
            counts["included"]+=len(data)
            print(split,b+len(group[b:b+50]),len(group),len(data),file.stat().st_size,flush=True)
        stats[split]=counts
        sp=dest/(split+"_receipt.json");tmp=sp.with_suffix(".part")
        tmp.write_text(json.dumps(dict(counts=counts,files={k:v for k,v in pack.items() if k.startswith(split+"_")}),indent=2)+"\n");tmp.replace(sp)
    for name,items in (("rows.jsonl",meta),("excluded.jsonl",excluded)):
        target=dest/name;tmp=target.with_suffix(".part")
        tmp.write_text("".join(json.dumps(v,sort_keys=True)+"\n" for v in items));tmp.replace(target)
    summary=dict(splits=stats,total=len(meta),excluded=len(excluded),files=pack,payload_bytes=sum(v["bytes"] for v in pack.values()),source_roster_sha256=sha(root/"manifest.jsonl"),
                 physical_inventory_sha256=sha(root/"physics_inventory.json"),rows_sha256=sha(dest/"rows.jsonl"),excluded_sha256=sha(dest/"excluded.jsonl"),
                 control_frequency_hz=20,native_tick_stride=1,prefix="Eight real ordinary exterior RGBs, measured 8D state and previously applied native command, inclusive from registered decision-7 through decision. No extra resampling or endpoint padding. JPEG-free lossless original orientation and resolution.",
                 contact_label="Originally registered historical acquisition: intended object had bilateral pad contact at least 25 mm above its starting height for three successive physics-control ticks from reference grasp-20 through the decision inclusive. No post-decision information.")
    assert len(meta)+len(excluded)==len(rosters)
    target=dest/"complete.json";tmp=target.with_suffix(".part");tmp.write_text(json.dumps(summary,indent=2)+"\n");tmp.replace(target)
    print("COMPLETE",stats,summary["payload_bytes"],flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path);main(parser.parse_args().root)
