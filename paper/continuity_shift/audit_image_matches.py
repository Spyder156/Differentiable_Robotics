"""Use native masks released after final actions to identify the photographed object the matcher chose."""
import argparse,collections,hashlib,json,sys,zipfile
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"continuity_reference"))
from analyze import loadjson,sha
from matcher import estimate
from viewer import point,embed


def explain(root):
    B=root.parent/"continuity_reference";P=root/"pixel_audit";v=loadjson(B/"validation.json");p=loadjson(root/"protocol.json");cases={c["suite"]+"_"+str(c["task"]):c for c in p["cases"]}
    original=loadjson(B/"results.json");shift=loadjson(root/"results.json")
    vals={(z["case"],z["init"]):z for z in v["cases"]}
    a={(z["task"],int(z["scene"].rsplit("_",1)[1])):z for z in original["localization"]};b={(z["task"],z["layout"]):z for z in shift["localization"]}
    raw=[];cards=[]
    for f in sorted(P.glob("*.npz")):
        ids=f.stem.split("_");name="_".join(ids[:-2]);ini=int(ids[-2]);lay=ids[-1];case=cases[name]
        with np.load(f) as aimg:d={k:aimg[k] for k in aimg.files}
        with np.load(B/"refs"/(name+".npz")) as s:ref={k:s[k] for k in s.files}
        pred=estimate(ref,d["rgb"],v["flip"]);ctr=pred["source_pixel"];est=pred["current_pixel"];scale=pred["scale"]
        if lay=="calibration":
            z=vals[name,ini];error=z["visual_error_mm"]
            with np.load(B/"val"/(name+"_"+str(ini)+".npz")) as old:assert np.array_equal(old["img"],d["rgb"])
            verified=True
        else:
            oldroot=B if lay=="ordinary" else root;z=a[name,ini] if lay=="ordinary" else b[name,lay];error=z["visual_mm"]
            fname=name+"_"+str(ini)+"_parent"+("" if lay=="ordinary" else "_"+lay)+".npz"
            with np.load(oldroot/"native"/fname) as old:
                verified=bool(str(d["camera"])==str(old["camera"]) and str(d["initial"])==str(old["initial"]) and np.array_equal(d["rgb"][::2,::2],old["rgb"][0]))
                assert np.allclose(old["match_pixel"],est)
            assert verified,(f,fname)
        labels=d["labels"].tolist();lm=d["index"];target=labels.index(case["target"]);actual=lm==target;yy,xx=np.indices(lm.shape)
        ux=np.rint((xx-est[0])/scale+ctr[0]).astype(int);uy=np.rint((yy-est[1])/scale+ctr[1]).astype(int)
        inside=(ux>=0)&(ux<256)&(uy>=0)&(uy<256);predicted=np.zeros_like(actual);predicted[inside]=ref["mask"][uy[inside],ux[inside]]
        cnt=np.bincount(lm[predicted].ravel(),minlength=len(labels));i=int(cnt.argmax());overlap=float(np.count_nonzero(actual&predicted)/max(1,np.count_nonzero(actual|predicted)))
        ov={labels[j]:round(float(cnt[j])/max(1,cnt.sum()),4) for j in np.argsort(cnt)[::-1][:4] if cnt[j]}
        geom=labels[int(lm[int(round(est[1])),int(round(est[0]))])]
        rr=dict(task=name,init=ini,layout=lay,intended=case["target"],error_mm=error,inside_true_target=bool(geom==case["target"]),
                geometry_at_centroid=geom,dominant_instance=labels[i],overlap_fractions=ov,iou=overlap,initial_camera_verified=verified,source_trace=f.name,
                reference_checksum=sha(B/"refs"/(name+".npz")),fresh_checksum=sha(f))
        raw.append(rr)
        canvas=d["rgb"].copy()
        canvas[actual&~binary_erosion(actual,iterations=2)]=[32,249,178]
        canvas[predicted&~binary_erosion(predicted,iterations=1)]=[255,189,27]
        im=Image.fromarray(canvas);point(im,est)
        refim=ref["img"].copy();refim[ref["mask"]&~binary_erosion(ref["mask"],iterations=2)]=[255,189,27]
        cards.append((rr,f'<article><h3>{escape(case["instruction"])}</h3><p>{escape(name)} · init {ini} · {lay}</p><img alt="Source demonstration object" src="data:image/jpeg;base64,{embed(refim)}"><img alt="Actual mask and visual match" src="data:image/jpeg;base64,{embed(im)}"><p>True target <strong>{escape(case["target"])}</strong>. Dominant matched instance <strong>{escape(labels[i])}</strong>. Error {error:.1f} mm. Mask IoU {overlap:.2f}.</p></article>'))
    assert len(raw)==len(vals)+len(a)+len(b)
    out=dict(n=len(raw),all_verified=all(q["initial_camera_verified"] for q in raw),records=raw)
    (P/"audit.json").write_text(json.dumps(out,indent=2)+"\n")
    cards.sort(key=lambda q:-q[0]["error_mm"])
    (P/"index.html").write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which object did the camera select?</title><style>body{font:16px/1.48 system-ui;max-width:1050px;background:#f6f7f4;color:#203637;margin:36px auto;padding:0 16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}article{border:1px solid #c1d1c6;background:white;padding:10px}img{width:49%}h3{margin:0}</style><h1>Which object did the camera select?</h1><p>The left image shows the annotated demonstration object. In each right image, gold marks the reference mask translated and scaled by the acting camera matcher. Green marks the actual intended object’s pixels in an independent native rerender after all control trials finished. Each prospective rerender reproduces the original initial camera, robot state and complete reset digest. Cards are ordered by physical target-estimation error. The dominant matched instance is the geometry with the most pixels under the gold mask.</p><a href="audit.json">Every measured correspondence</a><div class="grid">'+''.join(x[1] for x in cards)+'</div>')
    checks=P/"files.sha256";files=sorted(P.glob("*.npz"))+[P/"audit.json",P/"index.html"];checks.write_text("".join(sha(x)+"  "+x.name+"\n" for x in files))
    pack=P/"named-matches.zip"
    with zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files+[checks]:z.write(f,f.name)
    with zipfile.ZipFile(pack) as z:assert z.testzip() is None
    (P/"verified.json").write_text(json.dumps(dict(n=len(raw),archive=sha(pack),index=sha(checks)),indent=2)+"\n")
    return raw

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);r=explain(p.parse_args().root)
    for v in r:
        if v["error_mm"]>=50:print(v["task"],v["init"],v["layout"],v["dominant_instance"],v["overlap_fractions"],v["error_mm"])
