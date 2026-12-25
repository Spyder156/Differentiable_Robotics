"""Present paired native camera replays for the interventions affecting signal content."""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace
from analyze import read
from evidence import report

GALLERIES={
    'credit': [('gripper-clock','Learned versus previous-command clock','credit_credited_s11','credit_previous_command_s11')],
    'fusion': [('masked-channel','Native versus masked INERTIA input','inertia_geometry_s11_quota40','inertia_geometry_s11_quota40_masked')],
    'shadow/placement_three_seeds': [('zero-token','Predicted versus zero destination move','shadow_geometry_s11_fixed10','shadow_geometry_s11_fixed10_zero'),
                                   ('previous-token','Predicted versus previous destination move','shadow_geometry_s11_fixed10','shadow_geometry_s11_fixed10_previous')],
    'whole_control_panel': [('zero-token','Predicted versus zero destination move','geometry_s11_fixed10','geometry_s11_fixed10_zero'),
                            ('previous-token','Predicted versus previous destination move','geometry_s11_fixed10','geometry_s11_fixed10_previous')],
}


def main(root):
    count=0
    for sub,sets in GALLERIES.items():
        folder=root/'analysis'/sub
        if not (folder/'outcomes.json').exists():continue
        combined=sub=='whole_control_panel'
        first=root/'protocol/shadow/all.jsonl'
        manifest=root/'protocol'/('test.jsonl' if combined else 'wave1.jsonl') if not sub.startswith('shadow/') else first
        if sub=='credit':manifest=root/'protocol/credit/test.jsonl'
        old={f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}" for r in read(first)} if combined else set()
        for dir_name,_,left,right in sets:
            dst=folder/dir_name
            if not (dst/'native-rollouts.html').exists():
                report(SimpleNamespace(root=root,manifest=manifest,out=dst,first=left,second=right,shadow_ids=old))
        count+=1
    return count==len(GALLERIES)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--once',action='store_true')
    a=p.parse_args()
    while not main(a.root):
        if a.once:break
        time.sleep(90)
