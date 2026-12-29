"""Recheck native branch transport, action selection, clocks, and paired physical prefixes."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from protocol import sha, write


def suite(root, weight):
    protocol_sha=sha(root/'protocol.json')
    spec=json.loads((root/'protocol.json').read_text())
    wire={}
    for line in (root/'transfer.jsonl').read_text().splitlines():
        r=json.loads(line);k=r['name']
        if k in wire:assert wire[k]==r,(k,'Nonidentical repeated transfer')
        wire[k]=r
    counts=Counter();digests=hashlib.sha256()
    rows={s['id']:s for s in spec['rows']}
    schedules={}
    prescored={r['id'] for r in json.loads((root/'available.json').read_text())} if (root/'available.json').is_file() else None
    omitted_differences={}
    for file in sorted((root/'branches').glob('*.npz')):
        key=str(file.relative_to(root));r=wire[key];digest=sha(file)
        assert digest==r['sha'] and file.stat().st_size==r['size']
        digests.update((key+' '+digest+'\n').encode())
        with np.load(file) as z:
            i=str(z['id']);arm=str(z['arm']);assert i in rows and arm in ('now','wait') and file.stem==i+'_'+arm
            assert str(z['protocol'])==protocol_sha and str(z['actor'])==weight
            n=int(z['steps']);a=z['a'];cuts=z['launch'];proposals=z['proposal'];fork=int(z['fork'])
            assert a.shape==(n,7) and proposals.shape==(len(cuts),20,7)
            idx=np.searchsorted(cuts,np.arange(n),side='right')-1
            assert np.array_equal(a,proposals[idx,np.arange(n)-cuts[idx]])
            fixed=(str(z['behavior'])=='fixed') if 'behavior' in z else spec.get('base_mode','fixed')=='fixed'
            for start in range(0,n,20):
                within=cuts[(cuts>=start)&(cuts<start+20)]-start
                assert within[0]==0 and len(within)<=2 and (len(within)==1 or 5<=within[1]<=15)
                if start+15<n:assert len(within)==2
                if (fixed and not (fork<0 and n<start+20 and str(z['cause']))) or (fork>=0 and start==fork//20*20):
                    t=(fork%20 if arm=='now' else 15) if fork>=0 and start==fork//20*20 else 10
                    assert np.array_equal(within,[j for j in (0,t) if start+j<n])
            schedules.setdefault(i,{})[arm]=(file,fork,n)
            counts.update(dict(paths=1,controls=n,queries=len(cuts),complete_blocks=n//20,complete_block_queries=2*(n//20),
                               tail_controls=n%20,tail_queries=int(np.sum(cuts>=n//20*20))))
    assert len(list((root/'branches').glob('*.npz')))==len(wire)
    for i,pair in schedules.items():
        if len(pair)!=2:counts['unmatched_paths']+=1;continue
        (fa,f,n),(fb,g,m)=pair['now'],pair['wait'];assert f==g
        t=f if f>=0 else min(n,m)
        with np.load(fa) as a,np.load(fb) as b:
            scored=prescored is None or i in prescored
            if f<0 and scored:assert n==m and int(a['goal'])==int(b['goal'])
            mismatch={'applied_action':int(np.any(a['a'][:t]!=b['a'][:t],axis=1).sum())}
            for k in ('front_hash','wrist_hash','physics','q_hash'):
                mismatch[k]=int(np.count_nonzero(a[k][:t+1]!=b[k][:t+1]))
            if f>=0:
                for k in ('front','wrist','q','prev','language','plan','age'):
                    mismatch['fork_'+k]=int(np.count_nonzero(a[k]!=b[k]))
            if scored:assert not any(mismatch.values()),(i,mismatch)
            elif any(mismatch.values()):omitted_differences[i]={k:n for k,n in mismatch.items() if n}
            counts['matched_pairs']+=1
            if scored:counts['scored_pairs']+=1
            else:counts['unscored_pairs']+=1
            if not any(mismatch.values()):
                counts['exact_prefix_controls']+=t;counts['exact_prefix_observations']+=t+1;counts['eligible']+=int(f>=0)
    return dict(sha256=digests.hexdigest(),protocol=protocol_sha,configured=len(rows),omitted_prefix_differences=omitted_differences,**counts)


def close(root,models):
    assert (root/'blind_extension/scores.json').is_file(), 'Both independent locks and true outcomes must be joined first.'
    sources={'source':(root,'fixed'), 'own_turn':(root/'own/turn','turn'),'own_direct':(root/'own/direct','direct'),
             'fresh_first':(root/'blind_forks','fixed'),'fresh_extension':(root/'blind_extension','fixed')}
    out={k:suite(p,sha(models/(parent+'_11.pt'))) for k,(p,parent) in sources.items()}
    files={k:sha(root/k) for k in ['headline.json','target_audit.json','own/state_parity.json','blind_forks/outcomes.json','blind_extension/outcomes.json','primary/models/decision_lock.json']}
    final=dict(trials=out,total_paths=sum(v['paths'] for v in out.values()),total_applied_controls=sum(v['controls'] for v in out.values()),files=files)
    write(root/'verified.json',final);print(final['total_paths'],final['total_applied_controls'],sha(root/'verified.json'),flush=True)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);p.add_argument('models',type=Path);a=p.parse_args();close(a.root,a.models)
