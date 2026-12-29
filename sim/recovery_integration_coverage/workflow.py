"""Hold the model and optimization budget fixed while varying coverage of recovery examples."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
import numpy as np
from source import BASE,ENV,HERE,SSH,put,read,sha

def wait(p):
    while not p.exists():time.sleep(5)

def get_remote(name,dest):
    tmp=dest.with_suffix(".part")
    with tmp.open("wb") as f:subprocess.run([*SSH,"cat "+BASE+"/"+name],stdout=f,check=True)
    assert sha(tmp)==subprocess.check_output([*SSH,"sha256sum "+BASE+"/"+name],text=True).split()[0]
    tmp.replace(dest)

def fit(root,group):
    dest=root/"coverage";work=dest/group;work.mkdir(exist_ok=True)
    if (work/"weights_lock.json").exists():return
    spec=read(dest/"protocol.json");archive=root/"native/intent/source_teaching.tar";old=read(root/"native/intent/source_teaching.json")
    assert spec["old_teaching"]==sha(root/"native/intent/source_teaching.json")
    names=spec["old_only" if group=="supported" else "expanded"];assert len(names)==36
    provenance=read(dest/"observations_lock.json")
    roster=[];bundle=work/"training.tar"
    with tarfile.open(bundle,"w") as out:
        def emit(name,payload):
            with np.load(io.BytesIO(payload)) as z:
                assert bool(z["success"])
                roster.append(dict(id=str(z["id"]),arm=str(z["arm"]),sha=hashlib.sha256(payload).hexdigest()))
            entry=tarfile.TarInfo(name);entry.size=len(payload);out.addfile(entry,io.BytesIO(payload))
        with tarfile.open(archive) as orig:
            for entry in orig:
                if entry.isfile():emit(entry.name,orig.extractfile(entry).read())
        assert len(roster)==55 and {r["sha"] for r in roster}=={r["teaching_arrays"] for r in old}
        for rid in names:
            p=dest/"observations"/(rid+".npz");assert sha(p)==provenance[rid]["sha"]
            emit("extended_"+rid+".npz",p.read_bytes())
    assert len(roster)==91 and len({(r["id"],r["arm"]) for r in roster})==91
    manifest=work/"roster.json";manifest.write_text(json.dumps(roster,indent=2)+"\n")
    put(manifest,f"coverage_{group}.json")
    cmd=f"cd {BASE} && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u study/train_coverage_intention.py . --source-roster coverage_{group}.json --output {BASE}/coverage_{group}"
    with bundle.open("rb") as inp,(work/"train.log").open("wb") as log:
        subprocess.run([*SSH,cmd],stdin=inp,stdout=log,stderr=log,check=True)
    for name in ("option11.pt","option11.json"):get_remote("coverage_"+group+"/"+name,work/name)
    info=read(work/"option11.json");assert sha(work/"option11.pt")==info["weights"] and info["steps"]==2600 and info["success_suffixes"]==91
    (work/"weights_lock.json").write_text(json.dumps(dict(weights=info["weights"],training=sha(bundle),roster=sha(manifest),
          protocol=sha(dest/"protocol.json"),applied_transitions=info["applied_transitions"],parameters=info["params"]),indent=2)+"\n")

def main(root):
    dest=root/"coverage";wait(dest/"observations_lock.json")
    fit(root,"supported");fit(root,"expanded")
    locks={"late_original":sha(root/"native/intent/models/option11.pt")}
    for tag in ("supported","expanded"):locks["late_"+tag]=read(dest/tag/"weights_lock.json")["weights"]
    out=dest/"weights_lock.json";out.write_text(json.dumps(locks,indent=2)+"\n");put(out,"coverage_weights_lock.json")
    put(HERE/"rollout.py","study/coverage_rollout.py")
    if (dest/"native.complete").exists():
        subprocess.run([sys.executable,str(HERE/"score.py"),str(root)],check=True)
        return
    done=[]
    for r in read(dest/"protocol.json")["target"]:
        rid=r["id"];paths={key:dest/"test"/key/(rid+".npz") for key in ("carry",*locks)}
        if all(p.exists() for p in paths.values()) and (dest/"test/features"/(rid+".npz")).exists():
            for key,p in paths.items():
                with np.load(p) as z:assert str(z["id"])==rid and str(z["actor_sha256"])==locks["late_original" if key=="carry" else key]
            done.append(rid)
    resume=dest/"testing_done.txt";resume.write_text("\n".join(done));put(resume,"coverage_testing_done.txt")
    wait(root/"handoff/native.complete")
    subprocess.run([sys.executable,str(HERE.parent/"recovery_integration_native/relay.py"),str(root),*SSH,
        ENV+"python -u study/coverage_rollout.py"],check=True)
    (dest/"native.complete").touch()
    subprocess.run([sys.executable,str(HERE/"score.py"),str(root)],check=True)

if __name__=="__main__":main(Path(sys.argv[1]))
