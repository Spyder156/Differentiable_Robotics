"""Combine the predeclared late-disturbance trees with the original timing panel."""
from pathlib import Path
import hashlib,json,sys
import numpy as np


def stage(base,part):
    native=base/"recovery_surprise";study=base/"sensor_readout";out=study/"timing_union"/("package_"+part);out.mkdir(exist_ok=True)
    roster=[json.loads(line) for line in (native/"cases.jsonl").read_text().splitlines()]
    rows=[r for r in roster if r["split"]==("cal" if part=="source" else "test")]
    assert len(rows)==(24 if part=="source"else 36)
    known=json.loads((study/"rows.json").read_text())
    with np.load(study/"inputs.npz")as sensor:language={r["instruction"]:v for r,v in zip(known,sensor["language"])}
    images=[];seen={};lookup=[];fingers=[];texts=[];ids=[]
    for r in rows:
        per=[];q=[];l=[]
        for t in ("early","late"):
            with np.load(native/t/"exposed"/(r["id"]+".npz"))as f:
                assert str(f["id"])==r["id"] and set(f)=={"rgb","wrist","q","prev","ticks","instruction","id","decision"}
                assert np.array_equal(f["ticks"],np.arange(int(f["decision"])-19,int(f["decision"])+1))
                q.append(f["q"][:,-2:]);l.append(language[str(f["instruction"])]);views=[]
                for view in ("rgb","wrist"):
                    ix=[]
                    for img in f[view]:
                        h=hashlib.sha256(img.tobytes()).digest()
                        if h not in seen:seen[h]=len(images);images.append(img.copy())
                        ix.append(seen[h])
                    views.append(ix)
                per.append(views)
        lookup.append(per);fingers.append(q);texts.append(l);ids.append(r["id"])
    batches=out/"batches";batches.mkdir(exist_ok=True)
    for i in range(0,len(images),64):np.savez_compressed(batches/f"{i//64:04d}.npz",rgb=np.stack(images[i:i+64]))
    np.savez_compressed(out/"extra_inputs.npz",lookup=lookup,fingers=fingers,language=texts,ids=ids)


def join(base,part):
    p=base/"sensor_readout";folder=p/"timing_union"/("package_"+part)
    x=np.concatenate([np.load(f)for f in sorted((folder/"features").glob("*.npy"))])
    with np.load(folder/"extra_inputs.npz")as d:
        ix=d["lookup"];assert ix.shape==((24 if part=="source"else 36),2,2,20)and ix.max()+1==len(x)
        extra=dict(fingers=d["fingers"],language=d["language"],ids=d["ids"],exterior=x[ix[:,:,0]],wrist=x[ix[:,:,1]])
    with np.load(p/"timing"/(part+".npz"))as orig:
        pack={k:np.concatenate((orig[k],v))for k,v in extra.items()}
        assert len(set(pack["ids"]))==len(pack["ids"])
        if part=="source":
            g=json.loads((base/"recovery_surprise/calibration_goals.json").read_text());assert set(g)==set(extra["ids"])
            r=np.array([[g[k][b] for b in ("early_retry","late_retry","carry")]for k in extra["ids"]],"f")
            pack["returns"]=np.concatenate((orig["returns"],r))
    np.savez_compressed(folder.parent/(part+".npz"),**pack)


if __name__=="__main__":{"stage":stage,"join":join}[sys.argv[2]](Path(sys.argv[1]),sys.argv[3])
