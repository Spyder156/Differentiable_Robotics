"""Pair each supplementary intervention within its own registered starts, seed and native inputs."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json
import numpy as np
from measure import one,paired,rates
from prefixes import compare,digest


def cached(study,file):
    memo=study/"score_cache";memo.mkdir(exist_ok=True);p=memo/(file.stem+".json")
    if not p.exists():p.write_text(json.dumps(one(file)))
    return json.loads(p.read_text())


def analyze(root,group,partial):
    if group=="camera":
        original=root/"camera_study";secondary=root/"ordinary_camera/camera_study";p=original/"protocol.json";packs=[(original,None),(secondary,"ordinary_attention")]
        stages=("frozen_full","original_cells","learned_cells","ordinary_attention")
        pairs=(("original_cells","learned_cells"),("ordinary_attention","learned_cells"),("frozen_full","learned_cells"),("frozen_full","original_cells"))
    elif group=="fragments":
        original=root/"fragments";p=original/"protocol.json";packs=[(original,None)];stages=("frozen_full","paired_memory","shuffled_memory")
        pairs=(("shuffled_memory","paired_memory"),("frozen_full","paired_memory"),("frozen_full","shuffled_memory"))
    else:
        original=root/"revision";p=original/"protocol.json";packs=[(original,None)];stages=("causal_revised","causal_prefix_only","bidi_revised","bidi_prefix_only")
        pairs=(("bidi_prefix_only","bidi_revised"),("causal_prefix_only","causal_revised"),("causal_revised","bidi_revised"))
    if not p.exists():
        if partial:return
        raise FileNotFoundError(p)
    spec=json.loads(p.read_text());paths={};rows=[];extra=defaultdict(list);receipts={};lock_hash={}
    for study,alias in packs:
        for f in (study/"native").glob("*.npz"):
            row=cached(study,f);orig=row["kind"];s=row["seed"];kind=alias or orig;tag=f"{kind}_{s}"
            if alias and orig!="learned_cells":continue
            key=row["suite"],row["task"],row["init"],s
            if group=="camera":parent=study/"locks"/f"seed{s}.json";registered=orig
            elif group=="fragments":parent=study/"locks"/f"s{s}.json";registered=orig
            else:parent=study/"locks"/f"s{s}.json";registered=orig.split("_")[0]
            if str(parent)not in receipts:receipts[str(parent)]=json.loads(parent.read_text());lock_hash[str(parent)]=digest(parent)
            cert=receipts[str(parent)];assert row["weight"]==cert["weights"][registered]and row["lock"]==lock_hash[str(parent)]
            assert (kind,key)not in paths;paths[(kind,key)]=f;row["kind"]=kind;row["tag"]=tag;rows.append(row)
            if group=="fragments"and kind!="frozen_full":
                with np.load(f)as z:
                    gates=z["arm_jaw_recall"];top=z["support_weights"];keyrows=z["support_key_rows"];valuerows=z["support_value_rows"]
                    extra[kind].append(dict(mean_arm=float(gates[:,0].mean()),mean_jaw=float(gates[:,1].mean()),top1=float(top[:,0].mean()),key_value_same=float((keyrows==valuerows).mean()),calls=len(gates),suite=key[0]))
            elif group=="revision":
                with np.load(f)as z:extra[kind].append(dict(rms=float(z["revision_rms"].mean()),max=float(z["revision_rms"].max()),suite=key[0]))
    keys={(c["suite"],c["task"],c["init"],s)for c in spec["cases"]for s in spec["seeds"]};required=len(keys)*len(stages)
    assert all(k in keys and kind in stages for kind,k in paths)
    if not partial:assert len(rows)==required,(group,len(rows),required)
    audits=[];bygroup={}
    for key in sorted(keys):
        arrays={}
        for k in stages:
            if(k,key)in paths:
                with np.load(paths[k,key])as z:arrays[k]={v:z[v]for v in("a","q","img","start")}
        for a,b in pairs:
            if a in arrays and b in arrays:audits.append(dict(suite=key[0],task=key[1],init=key[2],seed=key[3],a=a,b=b,**compare(arrays[a],arrays[b])))
    for dom in ("all","familiar","unseen","spatial","object","goal","10"):
        subset=[r for r in rows if dom=="all"or dom in(r["suite"],r["exposure"])];effects=[]
        for a,b in pairs:
            exact={(v["suite"],v["task"],v["init"],v["seed"])for v in audits if v["a"]==a and v["b"]==b and v["start_equal"]and v["shared_prefix_front_equal"]and v["shared_prefix_q_equal"]}
            clean=[r for r in subset if (r["suite"],r["task"],r["init"],r["seed"])in exact]
            for measure in ("success","lift"):
                val=paired(subset,a,b,measure,measure=="lift")
                if val:effects.append(dict(all=val,strict=paired(clean,a,b,measure,measure=="lift")))
        bygroup[dom]=dict(rates={k:rates([r for r in subset if r["kind"]==k])for k in stages},effects=effects)
    disagreements=[x for x in audits if not(x["start_equal"]and x["shared_prefix_front_equal"]and x["shared_prefix_q_equal"])]
    out=dict(group=group,required=required,observed=len(rows),complete=len(rows)==required,score=bygroup,prefix_comparisons=len(audits),prefix_failures=disagreements,rows=rows,diagnostics=extra,protocol=digest(p))
    dest=original/"scores.json";tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(out,indent=2));tmp.replace(dest)
    print(group,len(rows),"/",required,"native runs,",len(disagreements),"prefix mismatches")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args()
    for g in ("camera","fragments","revision"):analyze(a.root,g,a.partial)
