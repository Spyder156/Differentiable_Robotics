"""Provision one capped-rate worker with an independent activity monitor."""
import argparse,datetime,fcntl,json,os,subprocess,sys,time
from pathlib import Path
import runpy

REPO=Path(__file__).resolve().parents[2]
base=runpy.run_path(str(REPO/"artifacts/full_chunks/finish_worker.py"))
api=base["api"];ROOT=base["ROOT"]/"attention_resume_20270101";NAME="aktok-attention-resume-20270101"
TIMER="aktok-jan01-watch.timer"
if os.environ.get("AKTOK_WORKER_STUDY")=="intention":
    ROOT=base["ROOT"]/"intention_study"/"worker"
    NAME="aktok-intention-study-20270101"
    TIMER="aktok-intention-watch.timer"
CUTOFF=datetime.datetime(2027,1,1,7,30,tzinfo=datetime.timezone.utc)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def ledger(s):
    with (base["ROOT"]/"runpod_ledger.log").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.write(stamp()+" "+s+"\n")
def lookup(id):
    return api('{pod(input:{podId:'+json.dumps(id)+'}){id name costPerHr runtime{ports{privatePort publicPort ip isIpPublic} gpus{gpuUtilPercent memoryUtilPercent}}}}')["pod"]
def retire():
    receipt=ROOT/"receipt.json"
    if (ROOT/"retired.json").exists():return
    if receipt.exists():id=json.loads(receipt.read_text())["id"]
    else:
        # Covers loss of the create response before it can be written to disk.
        rows=[p for p in api("{myself{pods{id name}}}")["myself"]["pods"] if p["name"]==NAME]
        if not rows:return
        if len(rows)!=1:raise ValueError("Ambiguous identity")
        id=rows[0]["id"];save(receipt,rows[0]);ledger("CREATE "+id+" "+NAME+" recovered receipt")
    p=lookup(id)
    if p:
        if p["name"]!=NAME:raise ValueError("Wrong pod identity")
        api('mutation {podTerminate(input:{podId:'+json.dumps(id)+'})}')
    for i in range(12):
        if lookup(id) is None:
            save(ROOT/"retired.json",dict(id=id,utc=stamp()));ledger("TERMINATE "+id+" "+NAME+" verified absent");return
        time.sleep(2)
    raise RuntimeError("Termination unconfirmed")
def create(gpu,cloud="SECURE"):
    if (ROOT/"receipt.json").exists() or (ROOT/"retired.json").exists():raise ValueError("Receipt already exists")
    subprocess.run(["systemctl","--user","is-active","--quiet",TIMER],check=True)
    price_field={"SECURE":"securePrice","COMMUNITY":"communityPrice"}[cloud]
    quota=api('{gpuTypes(input:{id:'+json.dumps(gpu)+'}){'+price_field+'}}')["gpuTypes"][0][price_field]
    if quota is None or not 0<float(quota)<=1.10:raise ValueError("Invalid GPU quote")
    if any(p["name"]==NAME for p in api("{myself{pods{name}}}")["myself"]["pods"]):raise ValueError("Pod name already in use")
    public=(Path.home()/".runpod/ssh/runpodctl-ssh-key.pub").read_text().strip()
    q='mutation {podFindAndDeployOnDemand(input:{name:'+json.dumps(NAME)+',cloudType:'+cloud+',gpuCount:1,gpuTypeId:'+json.dumps(gpu)+',minMemoryInGb:64, imageName:"runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",containerDiskInGb:65,volumeInGb:50,volumeMountPath:"/workspace",ports:"22/tcp",startSsh:true,supportPublicIp:true,env:[{key:"PUBLIC_KEY",value:'+json.dumps(public)+'}]}){id name costPerHr}}'
    pod=api(q)["podFindAndDeployOnDemand"];save(ROOT/"receipt.json",pod);ledger("CREATE "+pod["id"]+" "+NAME+" hourly="+str(pod["costPerHr"]))
    rate=lookup(pod["id"])["costPerHr"] or pod.get("costPerHr")
    if TIMER=="aktok-intention-watch.timer" and not rate:
        # The allocation endpoint sometimes reports zero during startup. Keep the
        # contemporaneous on-demand quote and check the instance rate after boot.
        save(ROOT/"on_demand_quote.json",dict(gpu=gpu,cloud=cloud,rate=quota,utc=stamp(),id=pod["id"]))
        rate=quota
    if not rate or not 0<float(rate)<=1.10:retire();raise ValueError("Unverified hourly rate")
    print(pod,flush=True)
def create_available():
    candidates=(("SECURE","NVIDIA A40"),("SECURE","NVIDIA RTX A6000"),("SECURE","NVIDIA L40"),("COMMUNITY","NVIDIA L40S"),("COMMUNITY","NVIDIA RTX 6000 Ada Generation"))
    if os.environ.get("AKTOK_WORKER_STUDY")=="intention":
        candidates=(("COMMUNITY","NVIDIA GeForce RTX 4090"),("SECURE","NVIDIA GeForce RTX 4090"),("COMMUNITY","NVIDIA RTX A6000"),("SECURE","NVIDIA L40S"))+candidates
    for cloud,gpu in candidates:
        try:
            create(gpu,cloud)
            return
        except RuntimeError as error:
            if "SUPPLY_CONSTRAINT" not in str(error):raise
            print("Unavailable:",cloud,gpu,flush=True)
    raise RuntimeError("No suitable single-GPU instance available")
def replace_unstarted():
    receipt=ROOT/"receipt.json"
    if (ROOT/"address").exists() or (ROOT/"retired.json").exists():
        raise ValueError("Only a worker which never published SSH may be replaced")
    if time.time()-receipt.stat().st_mtime < 12*60:
        raise ValueError("Worker is still in its initial startup window")
    pod=lookup(json.loads(receipt.read_text())["id"])
    if not pod or pod["name"]!=NAME or pod["runtime"]:
        raise ValueError("Worker identity or startup state has changed")
    retire()
    archived=ROOT/"startup_attempts"/pod["id"]
    archived.mkdir(parents=True,exist_ok=False)
    for name in ("receipt.json","retired.json","progress_watch.json","shutdown_reason.json"):
        path=ROOT/name
        if path.exists():path.rename(archived/name)
    create_available()
def address():
    pod=lookup(json.loads((ROOT/"receipt.json").read_text())["id"])
    for row in (pod.get("runtime") or {}).get("ports",[]):
        if row["isIpPublic"] and row["privatePort"]==22:print(row["ip"],row["publicPort"]);return
    raise RuntimeError("SSH pending")
def archive_retired():
    old=json.loads((ROOT/"retired.json").read_text())["id"]
    if lookup(old) is not None or json.loads((ROOT/"receipt.json").read_text())["id"]!=old:
        raise ValueError("Cannot archive an active or mismatched allocation")
    dest=ROOT/"startup_attempts"/old
    dest.mkdir(parents=True,exist_ok=False)
    for name in ("receipt.json","retired.json","on_demand_quote.json","activity.json","shutdown_reason.json","address","known_hosts"):
        if (ROOT/name).exists():(ROOT/name).rename(dest/name)
if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"lifecycle.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        {"retire":retire,"create":create_available,"replace-unstarted":replace_unstarted,"address":address,"archive-retired":archive_retired}[sys.argv[1]]()
