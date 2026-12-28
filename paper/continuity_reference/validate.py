"""Recover the fixed RGB camera convention on references, then evaluate untouched validation states."""
from pathlib import Path
import argparse,hashlib,json,itertools
import numpy as np
from matcher import estimate,pixel

def loaded(p):
    with np.load(p) as f:return {k:f[k] for k in f.files}

def main(root):
    p=json.loads((root/"protocol.json").read_text());cases=p["cases"]
    ds={c["suite"]+"_"+str(c["task"]):loaded(root/"refs"/(c["suite"]+"_"+str(c["task"])+".npz")) for c in cases}
    calibr=[]
    for flip in itertools.product([False,True],repeat=2):
        errs=[]
        for s in ds.values():
            y,x=np.where(s["mask"]);pos=pixel(s["center"],s["K"],s["E"],flip);errs.append(np.linalg.norm(pos-[x.mean(),y.mean()]))
        calibr.append((float(np.median(errs)),flip))
    flip=min(calibr)[1];records=[]
    for name,s in ds.items():
        identity=estimate(s,s["img"],flip);assert np.linalg.norm(identity["delta"])<.003
        for ini in p["validation_inits"]:
            d=loaded(root/"val"/(name+"_"+str(ini)+".npz"));pred=estimate(s,d["img"],flip)
            real=d["center"]-s["center"];y,x=np.where(d["mask"]);uv=[x.mean(),y.mean()]
            v=dict(case=name,init=ini,true_delta_mm=(real[:2]*1000).tolist(),pred_delta_mm=(pred["delta"][:2]*1000).tolist(),
              zero_error_mm=float(1000*np.linalg.norm(real[:2])),visual_error_mm=float(1000*np.linalg.norm(real[:2]-pred["delta"][:2])),
              pixel_error=float(np.linalg.norm(np.asarray(uv)-pred["current_pixel"])))
            records.append(v)
    def med(k):return float(np.median([r[k] for r in records]))
    write=dict(flip=flip,original_projection_median_pixel=min(calibr)[0],n=len(records),zero_error_mm=med("zero_error_mm"),visual_error_mm=med("visual_error_mm"),pixel_error=med("pixel_error"),cases=records)
    (root/"validation.json").write_text(json.dumps(write,indent=2)+"\n")
    print({k:v for k,v in write.items() if k!="cases"},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
