"""Exercise the complete native branch program on one registered calibration start before the larger run."""
import json,numpy as np
from recovery_native import R,S,trajectory
def main():
    doc=json.loads((S/"protocol.json").read_text())
    src={s["key"]:s for s in json.loads((R/"protocol.json").read_text())["sources"]}
    chosen=next(json.loads(v) for v in (S/"manifest.jsonl").read_text().splitlines() if json.loads(v)["split"]=="cal" and json.loads(v)["mode"]=="nominal")
    meta=doc["tasks"][chosen["task_name"]];c=src[chosen["case"]]["targets"][chosen["target_idx"]]
    with np.load(S/"refs"/(chosen["task_name"]+".npz")) as file:ref={k:file[k] for k in file.files}
    target=S/"smoke"
    p=target/"prefix.npz"
    if not p.exists():trajectory(chosen,meta,ref,c,"prefix",p)
    with np.load(p) as file:expected=json.loads(str(file["prefix_hash"]))
    info={}
    for arm in doc["native_branches"]:
        out=target/(arm+".npz")
        if not out.exists():trajectory(chosen,meta,ref,c,arm,out,expected)
        with np.load(out) as f:info[arm]=dict(steps=int(f["terminal_tick"]),goal=bool(f["goal"]),started=int(f["started"]),position_estimate=f["correction_xy"].tolist() if int(f["started"])>=0 else None)
    (target/"control_receipt.json").write_text(json.dumps(dict(case=chosen["id"],calibration_only=True,branches=info),indent=2))
    print("OK",chosen["id"],flush=True)
if __name__=="__main__":main()
