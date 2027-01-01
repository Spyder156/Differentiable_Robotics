"""Assign disjoint existing cohorts to native clients without changing their physical enrollments."""
import json
import os
import signal
import time
from pathlib import Path

R=Path('/workspace/intention_study')
N=R/'native'


def read(p):return json.loads(p.read_text())
def save(p,value):
    t=p.with_suffix('.route-tmp')
    t.write_text(json.dumps(value,sort_keys=True)+'\n')
    t.replace(p)


def main():
    cut=N/'parallel_assignment.json'
    if cut.is_file():
        return
    weight=read(N/'weight_panels.json')['variants']
    returned=read(N/'return_panels.json')['variants']
    # Keep any already available or running weighting cohort on its original worker.
    # Only return-adapted treatments whose first sibling receipt does not yet exist may change driver.
    separate=[v for v in returned if v['tag']!='return_prior']
    own=[v for v in returned if v['tag']=='return_prior']
    assert len(separate)==6 and len(own)==1
    assert not any((R/v['model_path']).with_suffix('.json').exists() for v in separate)
    assert not any(any((N/'digests'/v['tag']).glob('*.json')) for v in separate)
    for p in Path('/proc').glob('[0-9]*'):
        try:
            args=(p/'cmdline').read_bytes().decode().strip('\0').split('\0')
            if (p/'cwd').resolve()==R and len(args) in (2,3) and args[0] in ('python','python3') and args[-1]=='code/native_qualify_extra.py':
                os.kill(int(p.name),signal.SIGTERM)
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    prior=own[0]
    while not (R/prior['model_path']).with_suffix('.json').is_file():
        time.sleep(3)
    save(N/'secondary.json',dict(variants=weight+own))
    save(N/'return_external.json',dict(variants=separate))
    save(cut,dict(primary=2640,external=480,real_padding=8,utc=time.time(),primary_tags=[v['tag'] for v in weight+own],external_tags=[v['tag'] for v in separate],protocol='Disjoint previously registered terminal-adaptation treatments, chosen before any adapted checkpoint or trajectory was available. A pair only deploys once both source receipts exist. Both runtimes use identical B8 vision padding and a unique simulator per physical path.'))


if __name__=='__main__':
    main()
