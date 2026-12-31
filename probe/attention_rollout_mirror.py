"""Continuously copy complete physical records, keeping blinded endpoint files remote."""
import json,shlex,subprocess,sys,time
from pathlib import Path
from attention_rollout_protocol import NATIVE
from attention_rollout_publication import fork_release,open_allowed

def copy(src,dest):
    address=(NATIVE/'worker/address').read_text().split();host,port=address;dest.mkdir(parents=True,exist_ok=True)
    ssh=shlex.join(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(NATIVE/'worker/known_hosts'),'-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p',port])
    args=['rsync','-az','--ignore-existing','--exclude','*.part*','-e',ssh,'root@'+host+':/workspace/attention_native/'+src+'/',str(dest)+'/']
    return subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode

def main():
    earlier={}
    while not(NATIVE/'stop_mirror').exists():
        for m in sorted((NATIVE/'manifests').glob('*.json')):
            stage=m.stem;dest=NATIVE/'raw'/stage;info=json.loads(m.read_text());n=len(info['jobs']);isfork=info['stage']=='fork'
            if isfork and len(list((NATIVE/'forks'/stage/'exposed').glob('*.npz')))<n//3:
                copy('exposed/'+stage,NATIVE/'forks'/stage/'exposed')
            if stage in ('test','disturbed') and not open_allowed(stage):continue
            if not isfork and info['stage']!='sentinel' and not open_allowed('test'):continue
            if len(list(dest.glob('*.npz')))<n:copy('outputs/'+stage,dest)
            count=len(list(dest.glob('*.npz')))
            if isfork and not(NATIVE/'forks'/stage/'verified.json').exists():
                if count==n:fork_release(stage)
                elif stage in ('fit','validation') and count//54>earlier.get(stage,0):
                    fork_release(stage,partial=True);earlier[stage]=count//54
        time.sleep(8)
if __name__=='__main__':main()
