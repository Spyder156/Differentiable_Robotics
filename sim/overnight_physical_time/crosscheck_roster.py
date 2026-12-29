"""Independently look for earlier exposures in structured results, including CSV and nested records."""
import collections,csv,hashlib,json,os,re,sys,time
from pathlib import Path
import numpy as np
from fresh_roster import SU,AMB,SUITES,SKIP,canon,integer,study

def main(home,out):
    prior=json.loads((out/'roster.json').read_text());chosen={(k['suite'],k['task'],k['init']) for k in prior['cases']}
    aliases={}
    clean=lambda s:re.sub('[^a-z0-9]','',str(s).lower())
    for p in (home/'overnight_physics/physical_time/legacy_tapes/native/fixed_11_fixed').glob('*.npz'):
        with np.load(p) as f:aliases[clean(str(f['task_name']))]=(str(f['suite']),int(f['task']))
    assert len(aliases)==40
    known=collections.defaultdict(set);first={};cnt=collections.Counter()
    def add(s,t,i,source,rel):
        if s in SUITES and t is not None and i is not None and 0<=t<10 and 0<=i<50:
            known[s,t,i].add(source);first.setdefault((s,t,i,source),rel)
    def string(v,source,rel):
        if not isinstance(v,str) or len(v)>500:return
        full=False
        for m in SU.finditer(v):
            s,t,i=m.groups();t,i=int(t),int(i)
            if 0<=t<10 and 0<=i<50:add(canon(s),t,i,source,rel);full=True
        if not full:
            for m in AMB.finditer(v):
                t,i=map(int,m.groups())
                for s in SUITES:add(s,t,i,source,rel)
    def walk(obj,src,rel,s=None,t=None,depth=0,label=''):
        if depth>10:return
        if isinstance(obj,dict):
            s0=canon(obj.get('suite',obj.get('benchmark',obj.get('suite_name',''))));s=s0 or s
            for v in ('instruction','task_name','task'):
                if isinstance(obj.get(v),str) and clean(obj[v]) in aliases:
                    s,t=aliases[clean(obj[v])];break
            for v in ('task','task_id','task_number','task_idx','task_index'):
                n=integer(obj.get(v))
                if n is not None and n<10:t=n;break
            for v in ('init','init_id','init_index','initial_state_id','initialization','initial','native_init','init_state_id'):
                n=integer(obj.get(v))
                if n is not None and t is not None:
                    for sk in ([s] if s else SUITES):add(sk,t,n,src,rel)
            inits=next((obj[x] for x in ('inits','initializations','native_inits','init_ids') if isinstance(obj.get(x),list)),None)
            if inits:
                tasks=[integer(x) for x in obj.get('tasks',[])] if isinstance(obj.get('tasks'),list) else [t]
                suites=[canon(x) for x in obj.get('suites',[])] if isinstance(obj.get('suites'),list) else ([s] if s else [])
                for sk in suites:
                    for tid in tasks:
                        for n in inits:add(sk,tid,integer(n),src,rel)
            for k,v in obj.items():
                string(k,src,rel)
                if k.lower() in ('id','case','trial','trial_id','uid','tag','scene','episode_id','path','case_id','key') and isinstance(v,str):string(v,src,rel)
                if isinstance(v,(dict,list)):walk(v,src,rel,s,t,depth+1,k)
        elif isinstance(obj,list):
            if len(obj)==3 and canon(obj[0]) and integer(obj[1]) is not None and integer(obj[2]) is not None:add(canon(obj[0]),integer(obj[1]),integer(obj[2]),src,rel)
            for v in obj:
                if isinstance(v,(dict,list)):walk(v,src,rel,s,t,depth+1,label)
                elif label in ('cases','case_ids','trial_ids','ids','files'):string(v,src,rel)
    for parent,dirs,files in os.walk(home,followlinks=False):
        d=Path(parent);r=d.relative_to(home);dirs[:]=[x for x in dirs if x not in SKIP and not x.endswith('workers') and not(d/x).is_symlink() and x not in ('worker','resources','credentials')]
        if not r.parts:
            dirs[:]=[x for x in dirs if x not in ('data','recordings','openpi_cache','checkpoints','walkthrough')];continue
        src=study(r)
        for name in files:
            p=d/name;ext=p.suffix.lower()
            if ext not in ('.csv','.json','.jsonl'):continue
            if name.lower() in ('prior_exposure.jsonl','remote_hashes.jsonl','local_hashes.jsonl','checksums.jsonl','native_scores.json','geometry.js'):continue
            try:
                if p.stat().st_size>12*1024*1024:cnt['over_size']+=1;continue
                rel=str(p.relative_to(home))
                if ext=='.csv':
                    with p.open(errors='replace') as f:
                        for rec in csv.DictReader(f):walk(rec,src,rel)
                elif ext=='.json':walk(json.loads(p.read_text()),src,rel)
                else:
                    with p.open() as f:
                        for line in f:
                            if line.strip():walk(json.loads(line),src,rel)
                cnt[ext]+=1
            except (OSError,ValueError,UnicodeError,RecursionError,csv.Error,TypeError):cnt['unavailable_or_unrecognized']+=1
    matches=[];rows=[]
    for (s,t,i),v in sorted(known.items()):
        if not v:continue
        row=dict(suite=s,task=t,init=i,studies=sorted(v),example={k:first[s,t,i,k] for k in sorted(v)});rows.append(row)
        if (s,t,i) in chosen:matches.append(row)
    p=out/'structured_exposure.jsonl';p.write_text(''.join(json.dumps(v,separators=(',',':'))+'\n' for v in rows))
    doc=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),original_roster_sha256=hashlib.sha256((out/'roster.json').read_bytes()).hexdigest(),additional_files=dict(cnt),structured_cases=len(rows),selected_prior_hits=matches,identified_instruction_names=len(aliases),scope='Current HDD metadata-only scan of readable historical JSON / JSONL / CSV, including nested records, instruction text matched to 40 official identities, case IDs and tuple/list cases. Size limit 12MiB. Earlier primary native NPZ filenames handled separately. No success fields used; ambiguous suite IDs conservatively expanded.')
    (out/'structured_exposure_check.json').write_text(json.dumps(doc,indent=2)+'\n');print('supplement',len(matches),dict(cnt),[(m['suite'],m['task'],m['init']) for m in matches],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
