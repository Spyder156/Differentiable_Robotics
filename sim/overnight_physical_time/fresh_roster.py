"""Choose untouched scene IDs using only historical filenames and protocol metadata, never outcomes."""
import collections,hashlib,json,os,re,sys
from pathlib import Path
import numpy as np

SUITES=('spatial','object','goal','10')
SU=re.compile(r'(?<![a-z0-9])(?:libero[_-]?)?(spatial|object|goal|10)[_-](?:t(?:ask)?[_-]?)?(\d{1,2})[_-](?:i(?:nit)?[_-]?)?(\d{1,2})(?!\d)',re.I)
AMB=re.compile(r'(?<![a-z0-9])t(?:ask)?[_-]?(\d{1,2})[_-]i(?:nit)?[_-]?(\d{1,2})(?!\d)',re.I)
SKIP={'data.libs','.git','__pycache__','.incomplete','site-packages','node_modules','huggingface','openpi_cache','venv','.cache','dino.libs','checkpoint','checkpoints','videos','reader','readers','local_qa','dino','hf','raw_parquet','fresh_replication'}
def canon(v):
    v=str(v).lower().replace('libero','').strip('/_- ')
    return v if v in SUITES else None
def integer(v):
    if isinstance(v,bool):return None
    try:
        i=int(v);return i if str(v).isdigit() else None
    except (TypeError,ValueError):return None
def study(rel):
    return '/'.join(rel.parts[:2]) if rel.parts[0] in {'overnight_physics','full_chunks_dec25'} and len(rel.parts)>1 else rel.parts[0]
def run(h,out):
    out.mkdir(parents=True,exist_ok=True);target=out/'roster.json'
    if target.exists():raise FileExistsError(target)
    seen=collections.defaultdict(set);methods=collections.Counter();files=collections.Counter();protocols=[];examples={}
    def add(s,t,i,src,how,example):
        if s not in SUITES or t is None or i is None or not 0<=t<10 or not 0<=i<50:return
        seen[s,t,i].add(src);methods[how]+=1;examples.setdefault((s,t,i,src),example)
    def structured(obj,src,ex):
        if isinstance(obj,list):
            for x in obj:structured(x,src,ex)
        elif isinstance(obj,dict):
            ss=canon(obj.get('suite',obj.get('benchmark','')))
            ti=integer(obj.get('task',obj.get('task_id',obj.get('task_number'))))
            it=integer(obj.get('init',obj.get('init_id',obj.get('init_index',obj.get('initial_state_id')))))
            if ss and ti is not None and it is not None:add(ss,ti,it,src,'structured_registered_case',ex)
            for x in obj.values():
                if isinstance(x,(dict,list)):structured(x,src,ex)
    for root,dirs,names in os.walk(h,followlinks=False):
        root=Path(root);relroot=root.relative_to(h)
        dirs[:]=[d for d in dirs if d not in SKIP and not (root/d).is_symlink()]
        if not relroot.parts:
            dirs[:]=[d for d in dirs if d not in {'data','recordings','checkpoints','walkthrough','openpi_cache'} and not d.endswith('workers')];continue
        src=study(relroot)
        for n in names:
            path=root/n;nl=n.lower();suffix=path.suffix.lower()
            if suffix not in {'.npz','.json','.jsonl'}:continue
            rel=str(path.relative_to(h));files[suffix]+=1
            # Prefer unambiguous task/initialization names; conservatively exclude across all suites if unspecified.
            hits=list(SU.finditer(nl));explicit=False
            for m in hits:
                s,t,i=m.groups();s=canon(s);t=int(t);i=int(i)
                if 0<=t<10 and 0<=i<50:add(s,t,i,src,'identified_suite_task_start',rel);explicit=True
            if not explicit:
                for m in AMB.finditer(nl):
                    t,i=map(int,m.groups())
                    for s in SUITES:add(s,t,i,src,'unspecified_suite_conservative',rel)
            # Only prospective protocol/manifests are consulted, and only metadata keys above.
            if suffix not in {'.json','.jsonl'} or not any(k in nl for k in ('protocol','roster','manifest','registered','cases','wave','cohort')):continue
            try:
                if path.stat().st_size>8*1024*1024:continue
                if suffix=='.json':data=json.loads(path.read_text());structured(data,src,rel)
                else:
                    for line in path.read_text().splitlines():
                        if line.strip():structured(json.loads(line),src,rel)
                protocols.append(rel)
            except (OSError,ValueError,RecursionError,UnicodeError):continue
    cases=[];detail=[];prior_primary='overnight_physics/physical_time'
    for suite in SUITES:
        for t in range(10):
            valid=[i for i in range(50) if i not in (18,36) and prior_primary not in seen[suite,t,i]]
            assert valid
            unm=[i for i in valid if not seen[suite,t,i]]
            pool=unm or [i for i in valid if len(seen[suite,t,i])==min(len(seen[suite,t,u]) for u in valid)]
            key=lambda i:hashlib.sha256(f'physical-time-fresh-replication-v1/{suite}/{t}/{i}'.encode()).hexdigest()
            choice=min(pool,key=key);cases.append(dict(suite=suite,task=t,init=choice))
            detail.append(dict(suite=suite,task=t,chosen=choice,hash=key(choice),eligible_no_known_prior=unm,selected_prior_studies=sorted(seen[suite,t,choice]),fallback=not bool(unm),tie_pool=pool))
    assert len(cases)==40 and len({(c['suite'],c['task']) for c in cases})==40
    archive=out/'prior_exposure.jsonl';archive.write_text(''.join(json.dumps(dict(suite=s,task=t,init=i,studies=sorted(studies),example={v:examples[s,t,i,v] for v in sorted(studies)}),separators=(',',':'))+'\n' for (s,t,i),studies in sorted(seen.items()) if studies))
    doc=dict(algorithm='One official state per each of 40 fixed instruction IDs. Exclude primary 18/36 and any state already found for that instruction in this physical-time study. Prefer no prior indexed study for the instruction. If all are exhausted, minimize prior indexed study namespaces. Among tied candidates choose lowest SHA-256 of physical-time-fresh-replication-v1/suite/task/init. Enumeration was blind to success and actions. Native filenames with tNN_iNN but no explicit suite are conservatively excluded across all four suites.',scope='Historical ActionTokenisation HDD NPZ names, named JSON/JSONL protocols and cohort records of up to 8 MiB. This metadata-only survey cannot establish absence from unpublished, unnamed, or otherwise unidentifiable traces or foundation pretraining. Records are counted conservatively, including many calibration/source branches. Original source demonstrations are distinct from scored or native selection starts and their layout identity is not asserted.',
             cases=cases,detail=detail,file_inventory=dict(files),hits=dict(methods),n_protocols=len(protocols),prior_exposure_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),prior_zero_count=sum(not x['selected_prior_studies'] for x in detail),fallback_count=sum(x['fallback'] for x in detail))
    target.write_text(json.dumps(doc,indent=1)+'\n');(out/'protocol_inventory.txt').write_text('\n'.join(sorted(protocols))+'\n')
    print('roster',doc['prior_zero_count'],doc['fallback_count'],dict(files),len(protocols),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
