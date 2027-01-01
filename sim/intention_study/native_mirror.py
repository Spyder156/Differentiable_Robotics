"""Mirror physical trace files atomically to the HDD, compare producer digests, and expose progress."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shlex,subprocess,time
from pathlib import Path
from native_roster import H


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp'+str(os.getpid()));tmp.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');tmp.replace(p)

def manifests(n):
    core=json.loads((n/'panels.json').read_text())['variants'];weight=json.loads((n/'secondary.json').read_text())['variants'];ret=json.loads((n/'return_panels.json').read_text())['variants'];return core,weight,ret

def main():
    n=H/'native';w=H/'worker';host,port=(w/'address').read_text().split();ssh=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=10','-o','StrictHostKeyChecking=yes','-o',f'UserKnownHostsFile={w}/known_hosts','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p',port];core,weight,ret=manifests(n);sup=json.loads((n/'supplement.json').read_text())['variants'];prior=json.loads((n/'no_prior/roster.json').read_text())['variants'];confirm=json.loads((n/'no_prior_confirmation/roster.json').read_text())['variants'];variants=core+weight+ret+sup+prior+confirm;expected={v['tag']:set(v['cases']) for v in variants};verified={t:{} for t in expected};mark=n/'physical.verified.json';since=time.monotonic()
    while not mark.exists():
        def copy(sub):
            d=n/sub;d.mkdir(exist_ok=True);result=subprocess.run(['rsync','-rt','--ignore-existing','--exclude=*.part*','--timeout=80','-e',shlex.join(ssh),f'root@{host}:/workspace/intention_study/native/{sub}/',str(d)+'/'],capture_output=True,text=True)
            if result.returncode and 'No such file or directory' not in result.stderr:print(sub,result.stderr[-300:],flush=True)
        with ThreadPoolExecutor(3) as ex:list(ex.map(copy,['trials','digests','sentinel']))
        paper=n/'producer';paper.mkdir(exist_ok=True)
        metadata=['bootstrap.sha256','parallel_assignment.json','weight_assignment.json','weight_drained.json','padding_parity.json','core.complete','direct.complete','return_external.complete','weight_external.complete','core_worker_released.json']
        subprocess.run(['rsync','-rt','--timeout=45',*['--include=/'+x for x in metadata],'--exclude=*','-e',shlex.join(ssh),f'root@{host}:/workspace/intention_study/native/',str(paper)+'/'],capture_output=True)
        for tag,ids in expected.items():
            for r in (n/'digests'/tag).glob('*.json'):
                cid=r.stem;assert cid in ids
                if cid in verified[tag]:continue
                p=n/'trials'/tag/(cid+'.npz');
                if p.exists():
                    receipt=json.loads(r.read_text());assert receipt['bytes']==p.stat().st_size and receipt['sha256']==sha(p),p;verified[tag][cid]=receipt['sha256']
        counts={k:len(v) for k,v in verified.items()};total=sum(counts.values());ts=time.time();p=n/'progress.json';previous=json.loads(p.read_text()) if p.is_file() else {};samples=previous.get('samples',[])
        if not samples or ts-samples[-1][0]>=55:samples.append([ts,total])
        recent=[x for x in samples if x[1]>0 and ts-x[0]<=15*60];rate=(total-recent[0][1])*60/max(1,ts-recent[0][0]) if len(recent)>1 else None
        save(p,dict(verified=total,expected=sum(map(len,expected.values())),by_variant=counts,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),last15_rate=rate,samples=samples))
        for label,items in [('core',core),('weight',weight),('return',ret),('supplement',sup),('no_prior',prior),('no_prior_confirmation',confirm)]:
            done=n/(label+'.verified.json');tags=[v['tag'] for v in items]
            if not done.exists() and all(set(verified[k])==expected[k] for k in tags):
                entries={k:verified[k] for k in tags};save(n/(label+'.manifest.json'),entries);save(done,dict(total=sum(counts[k] for k in tags),per_arm={k:counts[k] for k in tags},manifest_sha256=sha(n/(label+'.manifest.json'))))
        if (n/'no_prior.verified.json').is_file() and not (n/'no_prior/verified.json').is_file():
            save(n/'no_prior/verified.json',dict(**json.loads((n/'no_prior.verified.json').read_text()),roster_sha256=sha(n/'no_prior/roster.json')))
        if (n/'no_prior_confirmation.verified.json').is_file() and not (n/'no_prior_confirmation/verified.json').is_file():
            save(n/'no_prior_confirmation/verified.json',dict(**json.loads((n/'no_prior_confirmation.verified.json').read_text()),roster_sha256=sha(n/'no_prior_confirmation/roster.json')))
        if all(set(verified[k])==s for k,s in expected.items()) and all((paper/k).is_file() for k in metadata):
            save(mark,dict(physical_trials=total,producer_files={k:sha(paper/k) for k in metadata},receipts={k:sha(n/(k+'.verified.json')) for k in ('core','weight','return','supplement','no_prior','no_prior_confirmation')},worker=json.loads((w/'receipt.json').read_text())['id']));return
        time.sleep(11)

if __name__=='__main__':main()
