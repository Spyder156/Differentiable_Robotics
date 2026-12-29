"""Register the remaining instruction identities and release only complete balanced waves."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from blind import export
from protocol import sha, write


def register(root, independent):
    base=json.loads((root/'blind_forks/protocol.json').read_text())
    dest=root/'blind_extension'; rows=[]
    for wave, tasks in enumerate(((1,5),(2,6),(3,7),(8,9)),1):
        for task in tasks:
            for suite in ('spatial','object','goal','10'):
                key=f'{suite}_t{task:02d}_i23'
                n=int.from_bytes(hashlib.sha256(('matched-dual-fork-v1/'+key).encode()).digest()[:8],'big')
                rows.append(dict(id=key,suite=suite,task=task,init=23,split='blind',wave=wave,
                                 fallback_tick=(3+n%3)*20,fallback_age=5+(n//3)%10))
    assert len(rows)==32 and not {r['id'] for r in rows}&{r['id'] for r in base['rows']}
    output=dict(primary_protocol=sha(root/'protocol.json'),initial_8_protocol=sha(root/'blind_forks/protocol.json'),
                initial_observation='This expansion was registered after all eight original single timing forks tied. They are retained as a separate 8-case endpoint.',
                frozen_readout=sha(root/'primary/models/decision_lock.json'),frozen_observation_models=sha(independent/'weights_lock.json'),
                motor='Same seed-11 fixed parent; identical source rule, intervention, sensor extraction, clock weights, thresholds, cutoff and no fitting on any init23.',
                selection='The remaining 32 instruction identities, same fresh init23, in four waves each containing all four suites and two task identities per suite. Include unavailable decisions in the denominator. Freeze the largest complete wave prefix by 20:14:45 UTC. No outcome exposed before both independent prediction locks. Ends by 20:17 UTC.',
                outcomes='Native complete goal for now and wait; compare positive decisions, early-only vs later-only return, policy successes, as well as 24 familiar versus eight withheld long tasks when all complete. The combined 40 is reported descriptively with original eight and expansion disclosed.',
                rows=rows)
    write(dest/'protocol.json',output,True)
    if not (dest/'protocol_lock.json').is_file():
        write(dest/'protocol_lock.json',dict(protocol=sha(dest/'protocol.json'),at=datetime.now(timezone.utc).isoformat()),True)
    print(sha(dest/'protocol.json'),flush=True)


def release(root):
    dest=root/'blind_extension'
    rows=json.loads((dest/'protocol.json').read_text())['rows']
    present={r['id'] for r in rows if all((dest/'branches'/(r['id']+'_'+a+'.npz')).is_file() for a in ('now','wait'))}
    wave=max([0]+[w for w in range(1,5) if all(r['id'] in present for r in rows if r['wave']<=w)])
    cases=[r for r in rows if r['wave']<=wave]
    assert cases,'No complete roster wave; leave an explicit completion failure.'
    export(root,'blind_extension',cases)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['register','release']);p.add_argument('--independent',type=Path);a=p.parse_args()
    if a.action=='register':register(a.root,a.independent)
    else:release(a.root)
