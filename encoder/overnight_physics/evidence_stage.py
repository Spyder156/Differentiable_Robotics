"""Prospectively choose complete matched groups and stream only their exterior camera observations."""
from collections import defaultdict
import hashlib,json,subprocess,time
from pathlib import Path
import numpy as np

H=Path("/media/raghav/HardDrive1/ActionTokenisation/overnight_physics")
w=H/"camera/worker";ip,port=(w/"address").read_text().split()
ssh=f"ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=8 -o ServerAliveCountMax=3 -o UserKnownHostsFile={w}/known_hosts -i {Path.home()}/.runpod/ssh/runpodctl-ssh-key -p {port}"
base=H/"camera/evidence";base.mkdir(exist_ok=True)
rows=[json.loads(t) for t in (H/"evidence/manifest.jsonl").read_text().splitlines()]
by=defaultdict(set)
for r in rows:by[r["split"],r["case"],r["target_idx"]].add(r["group"])
groups=set()
for (split,case,phase),g in by.items():
    ordered=sorted(g,key=lambda s:hashlib.sha256(("phys-camera-contact-20261228/"+s).encode()).digest())
    groups.update(ordered[:4])
chosen=[r for r in rows if r["group"] in groups]
manifest=base/"manifest.json"
meta=dict(rows=chosen,selection="up to four deterministic hash-ranked native initializations per split, original source tape and target phase; all five interventions",source=hashlib.sha256((H/"evidence/manifest.jsonl").read_bytes()).hexdigest(),outcome="Source-trained observation probe for any actual finger-object touch, bilateral grasp, and sustained object rise; group all intervention members and leave evaluation instructions untouched. No target identity, phase annotations or q enter a camera. Ordered frames are subsampled every two real control ticks, preserving actual controls.")
if manifest.exists():assert json.loads(manifest.read_text())==meta
else:manifest.write_text(json.dumps(meta,indent=1))
for p in {r["split"] for r in chosen}:(base/p).mkdir(exist_ok=True)
subprocess.run(["bash","encoder/overnight_physics/remote.sh","mkdir -p /workspace/nightcam/evidence"],check=True)
seen=set()
while len(seen)<len(chosen):
    for r in chosen:
        key=r["split"]+"/"+r["id"]+".npz";source=H/"evidence/data"/key;target=base/key
        if key in seen:continue
        if target.exists():seen.add(key);continue
        if not source.exists():continue
        with np.load(source) as f:
            ticks=f["ticks"];t=np.arange(0,len(ticks),2);g=f["truth_grasp"].any(1);c=f["truth_touch"].any((1,2))
            lift=(f["truth_positions"][:,:,2]-f["truth_z0"][None])>.02
            tmp=target.with_suffix(".partial");rgb=f["rgb"][t]
            with tmp.open("wb") as out:
                np.savez_compressed(out,rgb=rgb,ticks=ticks[t],idx=t,actions=f["actions"],q=f["q"][t],
                        # These three labels never enter a representation or its validation choice.
                        label=np.stack([c,g,(lift & f["truth_grasp"]).any(1)],1)[t],start=f["start"],command_hash=f["command_hash"])
            tmp.replace(target);seen.add(key)
    subprocess.run(["rsync","-rt","--exclude=*.partial","-e",ssh,str(base)+"/","root@"+ip+":/workspace/nightcam/evidence/"],check=True)
    print("verified compact exterior histories",len(seen),"/",len(chosen),flush=True)
    if len(seen)<len(chosen):time.sleep(45)
subprocess.run(["bash","encoder/overnight_physics/remote.sh","touch /workspace/nightcam/evidence/ready"],check=True)
