"""Archive complete matched waves and publish only comparisons with every planned observation."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from analyze import analyze,read,unit
from mirror import main as mirror
from supervise import PRIMARY,SEEDS,condition


def write(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def arm_names(modes,seeds):
    return {label:{str(seed):condition(mode,seed,schedule,token) for seed in seeds}
                for label,(mode,schedule,token) in modes.items()}


def boundaries(root,arm,units):
    folder=root/'native/test'/arm/'rows'
    return {(r,k,i) for r,k,i in units if (folder/f'{r}_t{k:02d}_i{i:02d}.json').exists()}


def publish(root):
    from evidence import report as visualize
    status={};ready=[];finished=set()
    methods={x[0]:x for x in PRIMARY}
    controls={'adaptive':('geometry','quota40','normal'),'fixed':('geometry','fixed10','normal'),
              'exogenous':('geometry','phase_random','normal'),'natural':('geometry','native','normal'),
              'zero':('geometry','fixed10','zero'),'previous':('geometry','fixed10','previous')}
    for wave in ('wave1','pilot','test','shadow'):
        manifest=root/'protocol'/('shadow/all.jsonl' if wave=='shadow' else wave+'.jsonl')
        units={unit(r) for r in read(manifest)};packs={}
        for group,modes,comps in [('primary',methods,{'geometry_minus_fixed':['geometry','fixed'],'geometry_minus_free':['geometry','free']}),
                                  ('placement',controls,{'quota_minus_same_weight_fixed':['adaptive','fixed'],
                                    'natural_minus_exogenous':['natural','exogenous'],'fixed_normal_minus_zero':['fixed','zero'],
                                    'fixed_normal_minus_previous':['fixed','previous']})]:
            if (wave=='shadow')!=(group=='placement'):continue
            for seed_group,seeds in [('s11',(11,)),('three_seeds',SEEDS)]:
                arms=arm_names(modes,seeds);name=group+'_'+seed_group
                if group=='placement':arms={label:{s:'shadow_'+n for s,n in ds.items()} for label,ds in arms.items()}
                coverage={ident:len(boundaries(root,ident,units)) for bank in arms.values() for ident in bank.values()}
                packs[name]=dict(required_per_arm=len(units),achieved=coverage)
                if min(coverage.values())!=len(units):continue
                output=root/'analysis'/wave/name
                summary=output/'outcomes.json';plan=output/'comparison.json'
                if not summary.exists():
                    write(plan,dict(arms=arms,comparisons=comps))
                    analyze(SimpleNamespace(root=root,manifest=manifest,plan=plan,out=summary,verify_traces=True))
                if seed_group=='three_seeds':
                    compare=('geometry_s11_native','fixed_s11_native') if group=='primary' else ('shadow_geometry_s11_quota40','shadow_geometry_s11_fixed10')
                    if not (output/'native-rollouts.html').exists():
                        visualize(SimpleNamespace(root=root,manifest=manifest,out=output,first=compare[0],second=compare[1]))
                ready.append(str(summary.relative_to(root)))
                if seed_group=='three_seeds' and wave in ('test','shadow'):finished.add(group)
        status[wave]=packs
    for label,manifest,names,contrasts in [
        ('fusion',root/'protocol/wave1.jsonl',{'geometry':'inertia_geometry_s11_quota40','free':'inertia_free_s11_quota40','masked':'inertia_geometry_s11_quota40_masked'},
         {'geometry_minus_free':['geometry','free'],'geometry_minus_masked':['geometry','masked']}),
        ('pixel',root/'protocol/secondary/pixel_test.jsonl',{'frozen':'pixel_frozen_s11_quota40','adapted':'pixel_adapted_s11_quota40'},
         {'adapted_minus_frozen':['adapted','frozen']})]:
        keys={unit(r) for r in read(manifest)}
        coverage={n:len(boundaries(root,n,keys)) for n in names.values()}
        status[label]=dict(required_per_arm=len(keys),achieved=coverage)
        if min(coverage.values())==len(keys):
            dst=root/'analysis'/label;plan=dst/'comparison.json';summary=dst/'outcomes.json'
            if not summary.exists():
                write(plan,dict(arms={k:{'11':v} for k,v in names.items()},comparisons=contrasts))
                analyze(SimpleNamespace(root=root,manifest=manifest,plan=plan,out=summary,verify_traces=True))
                pair=list(contrasts.values())[0]
                visualize(SimpleNamespace(root=root,manifest=manifest,out=dst,first=names[pair[0]],second=names[pair[1]]))
            ready.append(str(summary.relative_to(root)))
            finished.add(label)
    write(root/'analysis/status.json',dict(coverage=status,completed_comparisons=ready))
    extended=('credit','frame_transfer','dense','metric','original_anchor','whole_control_panel')
    return len(finished)==4 and all((root/'analysis'/d/'outcomes.json').is_file() for d in extended)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',required=True);p.add_argument('--worker',required=True)
    p.add_argument('--shadow');p.add_argument('--supplement');p.add_argument('--key',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--every',type=int,default=180);p.add_argument('--once',action='store_true');a=p.parse_args();a.include_native=True
    while True:
        try:
            mirror(a);done=publish(a.archive)
            print(time.strftime('%FT%T%z'),'archive checked',flush=True)
            if done or a.once:break
        except Exception as e:
            print(time.strftime('%FT%T%z'),type(e).__name__,str(e),flush=True)
            if a.once:raise
        time.sleep(a.every)
