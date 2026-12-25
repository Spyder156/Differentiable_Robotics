"""Create reproducible LIBERO scene cohorts before model evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

SUITES=('spatial','object','goal','10')
VAL=(2,15)
TEST=(8,21,34,47)


def rows(starts, split, pilot):
    result=[]
    for init in starts:
        for task in range(10):
            for suite in SUITES:
                if pilot and suite!='10' and task%2:continue
                result.append(dict(suite=suite,task=task,init=init,split=split,
                    task_exposure='heldout_instruction' if suite=='10' else 'training_instruction'))
    return result


def store(path, data):
    payload=''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in data).encode()
    if path.exists() and path.read_bytes()!=payload:raise ValueError(f'Existing cohort differs: {path}')
    path.write_bytes(payload)
    return dict(sha256=hashlib.sha256(payload).hexdigest(),rows=len(data),tasks=len({(r['suite'],r['task']) for r in data}))


def create(out):
    out.mkdir(exist_ok=True,parents=True)
    pilot=rows(TEST,'test',True)
    full=rows(TEST,'test',False)
    selected={(r['suite'],r['task'],r['init']) for r in pilot}
    banks={'validation':rows(VAL,'validation',False),'pilot':pilot,'test':full,
           'wave1':rows(TEST[:2],'test',True),'wave2':rows(TEST[2:],'test',True),
           'wave3':[r for r in full if (r['suite'],r['task'],r['init']) not in selected]}
    # Each task appears once per device in every two-start wave. All methods and
    # training seeds share the same device for any given native initialization.
    for name in ('wave1','wave2','wave3'):
        for b,device in enumerate(('a','b')):
            banks[name+'_'+device]=[r for r in banks[name]
                if (TEST.index(r['init'])+r['task']+SUITES.index(r['suite']))%2==b]
    banks['hardware_sentinel']=[dict(suite='object',task=0,init=2,split='validation',task_exposure='training_instruction'),
                              dict(suite='goal',task=0,init=15,split='validation',task_exposure='training_instruction')]
    summary={name:store(out/f'{name}.jsonl',bank) for name,bank in banks.items()}
    (out/'cohorts.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    print(json.dumps(create(p.parse_args().out),indent=2))
