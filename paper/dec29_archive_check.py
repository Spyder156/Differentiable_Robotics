"""Reconcile completed benchmarks and validate local references in the overview."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

class Files(HTMLParser):
    def __init__(self):
        super().__init__();self.paths=set()
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        for k in ('href','src'):
            value=d.get(k,'')
            if value and not value.startswith(('#','data:')):self.paths.add(value)

def check(root):
    def read(s):return json.loads((root/s).read_text())
    def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    panels={'ACT primary':('dec29_path_actor/verified.json','evaluations',504),
        'ACT data and task transfer':('dec29_path_actor/transfer/summary.json','n',2352),
        'INERTIA motor and token interventions':('dec29_path_demo/native_results.json','physical_runs',1440),
        'Shared fixed-duration motor':('dec29_path_demo/conditioned_native_results.json','rollouts',648),
        'Shared duration-covered motor':('dec29_path_demo/coverage_native_results.json','rollouts',648),
        'Released π0.5 motor':('dec29_path_clock/summary.json','verified_native_rollouts',192),
        'Joint camera':('dec29_joint_deployment/native_results.json','verified/native_episodes',576),
        'Expert correction':('dec29_corrective_actor/scores.json','native_rollouts',140),
        'Self-command training':('dec29_command_feedback/native_results.json','rollouts',432),
        'Dense opposite-order physical routes':('dec29_ordered_paths/scores.json','audit/rollouts',832),
        'Single-token physical routes':('dec29_ordered_paths/single_token/scores.json','audit/rollouts',352),
        'Measured placement branches':('dec29_path_recovery/verification.json','fresh_native_branches',960)}
    groups={}
    for name,(path,field,expected) in panels.items():
        value=read(path)
        for k in field.split('/'):value=value[k]
        assert value==expected,(name,value,expected)
        groups[name]=dict(n=value,file=path,sha256=sha(root/path))
    controls=sum(v['n'] for k,v in groups.items() if k in ('Dense opposite-order physical routes','Single-token physical routes','Measured placement branches'))
    total=sum(v['n'] for v in groups.values())
    info={}
    for name in ('dec29-study.html','dec29_joint_pixels/features.html'):
        p=root/name;links=Files();links.feed(p.read_text())
        assert all((p.parent/t).is_file() for t in links.paths),name
        info[name]=dict(sha256=sha(p),checked_references=len(links.paths))
    workers={k:read('dec29_workers/'+k+'/worker_retired.json') for k in ('vision','clock','recovery','policy')}
    receipt=dict(whole_task_evaluations=total-controls,controlled_routes_and_branch_executions=controls,total=total,
        counting_unit='One executed policy trajectory, route or fork. Arms share starts; totals do not count statistically independent episodes. Source training rollouts, repeated verification replays, historical forks and offline predictions are excluded.',panels=groups,reader=info,workers=workers)
    (root/'dec29-verification.json').write_text(json.dumps(receipt,indent=2))
    print('Verified',total-controls,'whole-task runs and',controls,'controlled physical executions')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);check(p.parse_args().root)
