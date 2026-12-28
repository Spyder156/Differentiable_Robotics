import hashlib,json,re,sys
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(v):return json.dumps(v,sort_keys=True,indent=2)
def clean(s):return re.sub('[^a-z0-9 ]','',s.lower()).strip()
def write(p,v):
    body=encode(v)
    if p.exists() and p.read_text()!=body:raise ValueError('Registration changed: '+p.name)
    p.write_text(body)
def main(root):
    base=root.parent;parent=json.loads((base/'protocol.json').read_text());design=json.loads((base/'inputs/design.json').read_text())
    catalog=json.loads((root/'tasks.json').read_text());official=json.loads((root/'native_language.json').read_text())
    id_by_name={clean(s):int(i) for i,s in catalog.items()};quarter=[];half=[];cases=[]
    for suite,k in [('spatial',3),('object',3),('goal',2)]:
        ids=[id_by_name[clean(n)] for n in official[suite]]
        ids=sorted(ids,key=lambda i:hashlib.sha256(f'path-actor-subsets-v1/{suite}/{i}'.encode()).hexdigest())
        quarter.extend(ids[:k]);half.extend(ids[:5])
        for group,i in [('seen',ids[0]),('omitted',ids[-1])]:
            native=next(j for j,n in enumerate(official[suite]) if clean(n)==clean(catalog[str(i)]))
            cases.append(dict(suite=suite,task=native,data_id=i,instruction=official[suite][native],family=group,order=True))
    for j,n in enumerate(official['10']):cases.append(dict(suite='10',task=j,data_id=id_by_name[clean(n)],instruction=n,family='withheld10',order=j==0))
    for x in json.loads((root/'new_words.json').read_text()):
        assert clean(x['instruction']) not in id_by_name
        cases.append(dict(suite='90',task=x['task'],data_id=None,instruction=x['instruction'],family='unseen90',order=x['task']==24))
    assert len(set(clean(x['instruction']) for x in cases))==len(cases)==18
    regimes={'quarter':sorted(quarter),'half':sorted(half),'full':sorted(half+list(set(range(10,40))-set(half)))}
    counts={};files={}
    for regime,allowed in regimes.items():
        sub={k:[r for r in rows if r['task'] in allowed] if k in ('validation','train') else rows for k,rows in design['splits'].items()}
        assert set(r['task'] for r in sub['train'])==set(allowed) and set(r['task'] for r in sub['validation'])<=set(allowed)
        counts[regime]={k:len(x) for k,x in sub.items()};counts[regime]['validation_absent_task_ids']=sorted(set(allowed)-{r['task'] for r in sub['validation']});folder=root/'regimes'/regime;folder.mkdir(parents=True,exist_ok=True)
        write(folder/'design.json',dict(splits=sub,continuation_source_task_ids=allowed,original_full_design=sha(base/'inputs/design.json')))
        files[regime]=sha(folder/'design.json')
    spec=dict(source_tasks=regimes,source_counts=counts,source_manifest=files,cohort=cases,inits=[18,43],seeds=[11,22,33],stress=['clean','pulse'],
              methods=['geometry','direct','fixed'],interventions=['order_reverse','order_roll'],native=2352,full_parent_registration=sha(base/'protocol.json'),
              parent_weights=parent['inputs'],full_weights={p.stem:sha(p) for p in sorted((base/'models').glob('*.pt'))},
              clipped_text=sha(root/'new_language.npz'),source_catalog=sha(root/'tasks.json'),native_catalog=sha(root/'native_language.json'),
              protocol=sha(Path(__file__).with_name('PROTOCOL.md')))
    assert len(spec['full_weights'])==9
    write(root/'protocol.json',spec);print(sha(root/'protocol.json'),counts,regimes)
if __name__=='__main__':main(Path(sys.argv[1]))
