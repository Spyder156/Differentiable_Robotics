"""One dedicated source-only ACT worker with an independent hard deadline and idle guard."""
from pathlib import Path
import sys,time,subprocess,importlib.util,json
project=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("lifecycle_shared",project/"sim/full_pi_pilot/worker.py")
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.STUDY=base.STUDY.parent/"stock_act_pair";base.STATE=base.STUDY/"worker";base.NAME="aktok-scratch-act-pair-20270102"
base.SKU="NVIDIA GeForce RTX 4090";base.SERVICE="aktok-stock-act-guard.service";base.HOURS=4;base.MAX_RATE=.90
def create():
    # Match the actual 24GB 4090 allocation rather than the upstream larger A100 host request.
    api=base.graphql
    def query(q):
        if 'podFindAndDeployOnDemand' in q:q=q.replace('minMemoryInGb:120','minMemoryInGb:40').replace('volumeInGb:310','volumeInGb:64')
        return api(q)
    base.graphql=query
    base.create()
    receipt=base.read("receipt.json");receipt["volume_gb"]=64;base.save("receipt.json",receipt)
def guard():
    while True:
        with base.lock():
            if (base.STATE/"retired.json").exists():return
            if (base.STATE/"clock.json").exists():
                clock=base.read("clock.json");left=clock["deadline_epoch"]-time.time()
                done=(base.STUDY/"verified.json").exists()
                idle=(base.STUDY/"reconciled_idle_failure.json").exists()
                if done or idle or left<=120:
                    base.close("completed and verified" if done else "hard deadline" if left<=120 else "safe idle release");return
                if left<800:
                    subprocess.run(["bash",str(project/"sim/stock_act_pair/host.sh"),"touch /workspace/stock_act_pair/stop_new_work"],timeout=30,check=False)
                age=4*3600-left
                pulse=base.STATE/"activity.json"
                if age>1200 and (not pulse.exists() or time.time()-pulse.stat().st_mtime>1200):
                    base.close("independent idle watchdog: no verified progress for 20 minutes");return
        time.sleep(15)
if __name__=="__main__":
    action=sys.argv[1]
    if action=="guard":guard()
    else:
        with base.lock():
            if action=="create":create()
            elif action=="address":base.address()
            elif action=="retire":base.close("explicit scoped owner release")
            else:raise ValueError(action)
