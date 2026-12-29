"""Make and install a versioned, outcome-blind correction of the prospective layout roster."""
import collections,hashlib,json,os,shutil,sys,time
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=1)+'\n')
def prepare(root):
    out=root/'amendment_inputs';out.mkdir(exist_ok=True);v1=load(root/'roster.json');check=load(root/'structured_exposure_check.json');assert check['original_roster_sha256']==sha(root/'roster.json')
    assert not list((root/'native').glob('*/*.npz'))
    exposure=collections.defaultdict(set);examples={};cases=[];detail=[]
    for n in ('prior_exposure.jsonl','structured_exposure.jsonl'):
        for line in (root/n).open():
            r=json.loads(line);k=(r['suite'],r['task'],r['init']);exposure[k].update(r['studies'])
            for st,v in r['example'].items():examples[k,st]=v
    for original in v1['cases']:
        s,t=original['suite'],original['task']
        valid=[i for i in range(50) if i not in (18,36) and 'overnight_physics/physical_time' not in exposure[s,t,i]]
        m=min(len(exposure[s,t,i]) for i in valid);pool=[i for i in valid if len(exposure[s,t,i])==m];no_prior=[i for i in valid if not exposure[s,t,i]]
        key=lambda i:hashlib.sha256(f'physical-time-fresh-replication-v1/{s}/{t}/{i}'.encode()).hexdigest()
        i=min(pool,key=key);studies=sorted(exposure[s,t,i]);cases.append(dict(suite=s,task=t,init=i))
        detail.append(dict(suite=s,task=t,chosen=i,earlier_selected=original['init'],hash=key(i),eligible_no_known_prior=no_prior,selected_prior_studies=studies,earlier_reference={v:examples[(s,t,i),v] for v in studies},fallback=bool(studies),tie_pool=pool))
    union=out/'prior_exposure.jsonl';union.write_text(''.join(json.dumps(dict(suite=k[0],task=k[1],init=k[2],studies=sorted(v),example={x:examples[k,x] for x in sorted(v)}),separators=(',',':'))+'\n' for k,v in sorted(exposure.items()) if v))
    new=dict(v1);new.update(version=2,cases=cases,detail=detail,prior_zero_count=sum(not x['fallback'] for x in detail),fallback_count=sum(x['fallback'] for x in detail),prior_exposure_sha256=sha(union),
        previous_roster=sha(root/'roster.json'),supplemental_inventory=check['additional_files'],amendment='Before ANY rollout on either roster, an independent structured-data audit exposed previously indexed initialization fields inside nested outcome records or CSV. Union both audits. Keep exactly the same hash ordering and the hard 18/36 exclusion. Where all official starts had some earlier metadata reference, use the minimum number of prior study namespaces, hash-break ties and separately index the strict-clean primary population. No outcome values were used to generate either version.')
    save(out/'roster.json',new)
    amend=dict(prior_sha256=sha(root/'roster.json'),new_sha256=sha(out/'roster.json'),utctime=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),native_outcomes=0,prior_exposures_discovered=check['selected_prior_hits'],changed=[r for r in detail if r['chosen']!=r['earlier_selected']],overlap=[r for r in detail if r['fallback']],strict=len(cases)-sum(r['fallback'] for r in detail),same_scientific_arms=True)
    save(out/'amendment.json',amend)
    for k in ('structured_exposure_check.json','structured_exposure.jsonl'):shutil.copy2(root/k,out/k)
    print('confirmed strict',amend['strict'],'changed',len(amend['changed']),'fallback',[(v['suite'],v['task'],v['chosen'],v['selected_prior_studies']) for v in amend['overlap']],flush=True)
def install(base):
    from fresh_native import register
    r=base/'fresh_replication';inp=r/'amendment_inputs';a=load(inp/'amendment.json');assert not list((r/'native').glob('*/*.npz'))
    if (r/'amendment_installed.json').is_file():
        assert sha(r/'roster.json')==a['new_sha256'];return
    old=r/'registration_v1';old.mkdir(exist_ok=True)
    assert sha(r/'roster.json')==a['prior_sha256'] and sha(inp/'roster.json')==a['new_sha256']
    for k in ('roster.json','prior_exposure.jsonl','protocol.json','locks','locked','protocol_inventory.txt'):(r/k).rename(old/k)
    for k in ('roster.json','prior_exposure.jsonl','amendment.json','structured_exposure_check.json','structured_exposure.jsonl'):
        shutil.copy2(inp/k,r/k)
    shutil.copy2(old/'protocol_inventory.txt',r/'protocol_inventory.txt');register(base)
    save(r/'amendment_installed.json',dict(original_protocol=sha(old/'protocol.json'),revised_protocol=sha(r/'protocol.json'),old_roster=a['prior_sha256'],new_roster=a['new_sha256'],new_locks=len(list((r/'locks').glob('*.json'))),native_outcomes=0,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':(prepare if sys.argv[1]=='prepare' else install)(Path(sys.argv[2]))
