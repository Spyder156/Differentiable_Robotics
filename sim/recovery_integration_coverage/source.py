"""Stage only archived actions, robot state and image hashes on the original worker."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
SSH=["bash",str(HERE.parent/"recovery_integration_model/remote.sh")]
BASE="/tmp/aktok_recovery_integration"
ENV=f"cd {BASE} && env RECOVERY_INTEGRATION={BASE} INERTIA_V1C=/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt PYTHONPATH={BASE}/gates OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "

def put(p,name):
    with p.open("rb") as f:subprocess.run([*SSH,"cat > "+BASE+"/"+name],stdin=f,check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def collect(root):
    dest=root/"coverage";spec=read(dest/"protocol.json");values={}
    if (dest/"observations_lock.json").exists():
        complete=read(dest/"observations_lock.json")
        assert set(complete)=={r["row"]["id"] for r in spec["sources"]}
        assert all(sha(dest/"observations"/(rid+".npz"))==details["sha"] for rid,details in complete.items())
        return
    for entry in spec["sources"]:
        r=entry["row"];rid=r["id"];p=root/"alignment/train"/(rid+"_annotated.npz");assert sha(p)==entry["archived"]
        with np.load(p) as z:
            for key,original in (("a","actions"),("q","q"),("fork","decision"),("frames","ticks"),("initial","initial"),("prefix","prefix")):
                values[rid+"__"+key]=z[original]
            for key,image in (("front","rgb"),("wrist","wrist")):
                values[rid+"__"+key]=np.array([hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() for im in z[image]])
    p=dest/"source_controls.npz";np.savez_compressed(p,**values)
    put(p,"coverage_source.npz");put(dest/"protocol.json","coverage_protocol.json");put(HERE/"observe.py","study/coverage_observe.py");put(HERE/"environment.py","study/coverage_env.py")
    done_ids=[]
    for entry in spec["sources"]:
        rid=entry["row"]["id"];existing=dest/"observations"/(rid+".npz")
        if existing.exists():
            with np.load(existing) as z:
                assert str(z["id"])==rid and np.array_equal(z["a"],values[rid+"__a"]) and bool(z["success"])
            done_ids.append(rid)
    resume=dest/"observed.txt";resume.write_text("\n".join(done_ids));put(resume,"coverage_observed.txt")
    subprocess.run([sys.executable,str(HERE.parent/"recovery_integration_native/relay.py"),str(root),*SSH,
                    ENV+"python -u study/coverage_observe.py"],check=True)
    done=list((dest/"observations").glob("*.npz"));assert len(done)==50
    audit={}
    for p in done:
        with np.load(p) as z:
            audit[p.stem]=dict(sha=sha(p),controls=len(z["a"]),prefix=bool(z["prefix_match"]),
                               camera_differences=z["camera_differences"].tolist(),validated_frames=int(z["source_frames"]))
    (dest/"observations_lock.json").write_text(json.dumps(audit,indent=2)+"\n")

if __name__=="__main__":collect(Path(sys.argv[1]))
