"""Score newly executed native branch endpoints, matched opportunities and independent live probes."""
import csv,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
from PIL import Image

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def contrast(a,b,t):
    d=a.astype(int)-b.astype(int);names=sorted(set(t));means=np.array([np.mean(d[t==s]) for s in names]);rng=np.random.default_rng(221)
    ci=np.quantile(rng.choice(means,(10000,len(means))).mean(1),[.025,.975])
    return dict(n=len(a),left_goals=int(a.sum()),right_goals=int(b.sum()),wins=int((d>0).sum()),losses=int((d<0).sum()),task_macro_delta=float(means.mean()),task_interval=ci.tolist(),by_instruction={s:[int(a[t==s].sum()),int(b[t==s].sum()),int((t==s).sum())] for s in names})
def sprite(rgb,path):
    tape=Image.new('RGB',(len(rgb[:8])*64,((len(rgb)+7)//8)*64))
    for i,im in enumerate(rgb):tape.paste(Image.fromarray(im),(64*(i%8),64*(i//8)))
    tape.save(path,lossless=True)
def main(r):
    spec=read(r/'protocol.json');lock=read(r/'choice_lock.json');assert lock['physical_future_rows_at_lock']==0 and lock['choices']==sha(r/'choices.json')
    rows=[json.loads(s) for s in (r/'cases.jsonl').read_text().splitlines()];assert len(rows)==90 and len(list((r/'prefix').glob('*.npz')))==90 and len(list((r/'branches').glob('*.npz')))==180
    choices=read(r/'choices.json');gates=list(next(iter(choices.values())));raw=[];case_table=[];audits=[];phases=[]
    rd=r/'reader';rd.mkdir(exist_ok=True);(rd/'frames').mkdir(exist_ok=True)
    for entry in rows:
        key=entry['id']
        with np.load(r/'prefix'/(key+'.npz')) as pre,np.load(r/'branches'/(key+'_carry.npz')) as carry,np.load(r/'branches'/(key+'_decision.npz')) as retry:
            t=int(pre['decision']);p0=str(pre['initial']);digest=json.loads(str(pre['prefix_hash'])).get(str(t))
            assert str(carry['initial'])==str(retry['initial'])==p0
            assert json.loads(str(carry['prefix_hash'])).get(str(t))==json.loads(str(retry['prefix_hash'])).get(str(t))==digest
            n=min(t,len(carry['actions']),len(retry['actions']));assert n==t and digest
            for field,stop in [('actions',t),('q',t+1),('truth_positions',t+1),('truth_grasp',t+1),('truth_touch',t+1),('truth_clauses',t+1)]:
                assert np.array_equal(carry[field][:stop],retry[field][:stop]),(key,field)
            common=carry['frames']<=t;common_r=retry['frames']<=t
            assert np.array_equal(carry['frames'][common],retry['frames'][common_r]) and np.array_equal(carry['rgb'][common],retry['rgb'][common_r]) and np.array_equal(carry['wrist'][common],retry['wrist'][common_r])
            target=int(carry['truth_target']);held=bool(carry['truth_grasp'][t,target] and carry['truth_positions'][t,target,2]-carry['truth_z0'][target]>=.025)
            first,second=bool(carry['goal']),bool(retry['goal']);raw.append((first,second));info=dict(**entry,decision=t,carry_goal=first,retry_goal=second,physical_gain=int(second)-int(first),truth_held_at_decision=held,common_prefix_commands=t,common_prefix_film_frames=int(common.sum()),start_fingerprint=p0,decision_fingerprint=digest)
            row_view=dict(**info,instruction=str(pre['instruction']),target=str(pre['target']),gates=choices[key],futures={});case_table.append(row_view);audits.append(info)
            for name,z in [('carry',carry),('retry',retry)]:
                frames=z['frames'];filename=key+'_'+name+'.webp';sprite(z['rgb'],rd/'frames'/filename)
                wrist=key+'_'+name+'_wrist.webp';sprite(z['wrist'],rd/'frames'/wrist)
                row_view['futures'][name]=dict(steps=len(z['actions']),frames=frames.tolist(),file=filename,wrist=wrist,started=int(z['started']),goal=bool(z['goal']))
            phases.append(held)
    truth=np.asarray(raw,int);n=len(rows);index=np.arange(n);tasks=np.array([v['task_name'] for v in rows]);modes=np.array([v['mode'] for v in rows]);is_new=np.array([v['heldout'] for v in rows])
    calls={k:np.array([choices[v['id']][k]['retry'] for v in rows]) for k in gates}
    calls.update(carry=np.zeros(n,bool),retry=np.ones(n,bool))
    result={k:truth[index,sel.astype(int)] for k,sel in calls.items()}
    groups={}
    for name,mask in [('all',np.ones(n,bool)),('calibration_instructions',~is_new),('heldout_instructions',is_new)]:
        cells={(a,m):((tasks==a)&(modes==m)&mask) for a,m in zip(tasks[mask],modes[mask])};assert all(v.sum()==2 for v in cells.values())
        rates={}
        for k,sel in calls.items():
            expectation=0.
            for cell in cells.values():
                p=sel[cell].mean();expectation+=(truth[cell,0]*(1-p)+truth[cell,1]*p).sum()
            rates[k]=dict(contrast(result[k][mask],truth[mask,0],tasks[mask]),retries=int(sel[mask].sum()),stratified_budget_matched_expected_goals=float(expectation),
                measured_minus_budget_matched_expected_goals=float(result[k][mask].sum()-expectation),retried_held=int((np.array(phases)&sel&mask).sum()),held_at_decision=int((np.array(phases)&mask).sum()))
        contrasts={}
        for fit in ('frozen','adapted'):
            for threshold in ('positive','median'):
                a='turn/'+fit+'/'+threshold;b='direct/'+fit+'/'+threshold
                contrasts[fit+'/'+threshold]=dict(contrast(result[a][mask],result[b][mask],tasks[mask]),turn_retries=int(calls[a][mask].sum()),direct_retries=int(calls[b][mask].sum()),different_choices=int(((calls[a]!=calls[b])&mask).sum()))
        groups[name]=dict(n=int(mask.sum()),opportunities=int((truth[mask,0]!=truth[mask,1]).sum()),useful_retry=int((truth[mask,1]>truth[mask,0]).sum()),harmful_retry=int((truth[mask,1]<truth[mask,0]).sum()),oracle_goals=int(truth[mask].max(1).sum()),policies=rates,turn_minus_direct=contrasts)
    live=[];physical_min=0
    for key in spec['live_rows']:
        for name in spec['live_arms']:
            pred=choices[key][name];branch='decision' if pred['retry'] else 'carry';live_path=r/'live'/(key+'_'+name.replace('/','_')+'.npz')
            with np.load(live_path) as f,np.load(r/'branches'/(key+'_'+branch+'.npz')) as b:
                val=json.loads(str(f['online_score']));eq=bool(val['retry'])==bool(pred['retry']);assert eq,(key,name,val,pred)
                metrics={k:bool(np.array_equal(f[k],b[k])) for k in ['actions','q','frames','rgb','wrist','truth_positions','truth_grasp','truth_touch','truth_clauses','initial','goal']}
                live.append(dict(case=key,policy=name,retry=eq and bool(val['retry']),frozen_ensemble_score=pred['score'],live_ensemble_score=val['score'],score_error=abs(val['score']-pred['score']),max_seed_error=float(np.max(np.abs(np.array(val['per_seed'])-pred['per_seed']))),equal=metrics,steps=len(f['actions']),goal=bool(f['goal'])))
                physical_min+=len(f['actions'])
    assert len(live)==12
    totals=dict(prefix_replays=90,new_native_futures=180,new_live_trajectories=12,distinct_instruction_layouts=18,physics_conditions=90,
        full_branch_applied_commands=sum(sum(s['steps'] for s in c['futures'].values()) for c in case_table),live_applied_commands=physical_min,verified_common_prefix_controls=sum(v['common_prefix_commands'] for v in audits),both_branch_reset_and_prefix_matches=len(audits))
    data=dict(protocol=sha(r/'protocol.json'),choices_sha=sha(r/'choices.json'),totals=totals,groups=groups,live=live,source_parity=read(r/'source_parity.json'),
        scope='Two genuine native futures per condition. Ensemble decisions frozen before any new branch was executed. For all 90, reporting selects the actual recorded future; 12 separately rerun live sensor-to-policy-to-action episodes are verified against the selected full physical path. A single preannotated source demonstration defines the nominal and recovery motors, the supervised opportunity and auxiliary reference matching. Freshness is relative to the original reference and recovery-utility calibration/test panels.')
    dump(r/'scores.json',data);dump(r/'prefix_audit.json',audits);dump(r/'live_audit.json',live)
    dump(r/'native_goals.json',{v['id']:{'carry':int(v['carry_goal']),'decision':int(v['retry_goal'])} for v in audits})
    with (r/'episodes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(audits[0]));w.writeheader();w.writerows(audits)
    (rd/'data.js').write_text('window.recovery='+json.dumps(dict(scores=data,cases=case_table),allow_nan=False,separators=(',',':'))+';\n')
    import shutil
    shutil.copyfile(Path(__file__).with_name('reader.html'),rd/'index.html')
    for f in ['scores.json','protocol.json','prefix_audit.json','live_audit.json','episodes.csv']:shutil.copyfile(r/f,rd/f)
    packet=r/'recovery-replication-reader.zip'
    with zipfile.ZipFile(packet,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(x for x in rd.rglob('*') if x.is_file() and 'qa' not in x.parts):z.write(path,str(path.relative_to(rd)))
    with zipfile.ZipFile(packet) as z:assert z.testzip() is None
    dump(r/'reader_receipt.json',dict(bytes=packet.stat().st_size,sha256=sha(packet),filmstrips=360))
if __name__=='__main__':main(Path(sys.argv[1]))
