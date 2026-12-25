"""Render actual frontal and wrist-camera replays, paired by native task, state and motor."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from fork_actions import measure


MODE_NAMES={'geometry':'Geometric turn · trained camera','direct':'Direct gate · trained camera',
            'frozen_geometry':'Geometric turn · frozen camera','frozen_direct':'Direct gate · frozen camera',
            'fixed8':'Fixed eight actions'}


def strip(frames):
    # A single tiled WebP per camera keeps the entire native viewer portable.
    width=96;cols=8;tile=Image.new('RGB',(width*cols,width*((len(frames)+cols-1)//cols)))
    for i,f in enumerate(frames):tile.paste(Image.fromarray(f).resize((width,width),Image.Resampling.LANCZOS),(width*(i%cols),width*(i//cols)))
    buff=io.BytesIO();tile.save(buff,format='WEBP',quality=83);return 'data:image/webp;base64,'+base64.b64encode(buff.getvalue()).decode()


def build(root,original,out):
    protocol=json.loads((root/'protocol.json').read_text());modes=protocol['modes'];expected=protocol['native_panel']
    endpoint=json.loads((root/'outcomes.json').read_text())
    pairs=endpoint['paired_starts'];canonical=endpoint['canonical_fixed8']
    pair_count=len(expected)*len(modes)*(len(modes)-1)//2
    if endpoint['n']!=len(expected) or len(pairs)!=pair_count or len(canonical)!=len(expected):
        raise ValueError('Await the complete physical cohort and its repeatability audit')
    exceptions=[r for r in pairs if not all(r['same'].values())]
    exact_fixed=sum(all(r['same'].values()) for r in canonical)
    audit=(f'{exact_fixed}/{len(canonical)} fixed-eight reruns reproduced the previous official rollouts exactly. '
           f'{len(pairs)-len(exceptions)}/{len(pairs)} within-task controller pairs had identical motor plans, commands, '
           'states and observed camera frames up to their first scheduling difference or terminal action. ')
    if exceptions:
        names=', '.join(f"{r['case']} ({MODE_NAMES[r['mode']]} versus {MODE_NAMES[r['other']]})" for r in exceptions)
        audit+='The remaining comparisons showed motor or simulator repeatability differences before the two clocks diverged. '
        audit+='Their durations and outcomes are preserved. A timing-only causal interpretation needs exact shared-prefix replay. Affected comparisons: '+names+'.'
    forks=measure(root,endpoint)
    desc=f"{forks['exact_divergent_pairs']}/{len(expected)} geometric and fixed-eight task pairs reached a different query decision after a verified identical physical prefix."
    if forks['exact_divergent_pairs']:
        lo,hi=forks['translation_command_l2_range']
        desc+=(f" At that first disagreement, the two motor commands differed by a median of {forks['median_translation_command_l2']:.3f} "
               f"in the Euclidean norm of their three translation-control coordinates (range {lo:.3f}–{hi:.3f}). "
               f"The gripper command changed sign on {forks['opposite_gripper_signs']} of those pairs. "
               "These values measure applied commands in LIBERO control units. Endpoint success reflects the rest of the rollout.")
    rows=[];summary={m:dict(successes=0,steps=0,calls=0) for m in modes}
    for case in expected:
        task=case['task'];init=case['init'];uid=f't{task:02d}_i{init:02d}'
        reference=next((original/'native/test/geometry_s11_native/rows').glob(f'10_t{task:02d}_i*.json'));lang=json.loads(reference.read_text())['instruction']
        values={};worlds=set();cameras=set()
        for mode in modes:
            fn=uid+'_'+mode+'.npz';paths=list((root/'native').glob(fn))
            if len(paths)!=1:raise ValueError((fn,len(paths)))
            with np.load(paths[0],allow_pickle=False) as d:
                n=int(d['steps']);success=bool(d['success']);tt=d['frame_times'];cuts=d['cuts'];actions=d['action']
                if n!=len(actions) or tt[0]!=0 or tt[-1]!=n or len(d['rgb'])!=len(tt) or len(d['wrist'])!=len(tt):raise ValueError(fn)
                for b in range(n//16):
                    chunk=cuts[(cuts>=16*b)&(cuts<16*(b+1))]-16*b
                    if len(chunk)!=2 or chunk[0]!=0 or not 6<=chunk[1]<=10:raise ValueError(('Call quota',fn))
                worlds.add(str(d['sim_digest']));cameras.add(str(d['camera_digest']))
                values[mode]=dict(front=strip(d['rgb']),wrist=strip(d['wrist']),steps=n,cuts=cuts.tolist(),frames=tt.tolist(),
                    grip=np.round(actions[:,6],2).tolist(),success=success)
                summary[mode]['successes']+=success;summary[mode]['steps']+=n;summary[mode]['calls']+=len(cuts)
        if len(worlds)!=1 or len(cameras)!=1:raise ValueError('Physical initial states or actual starting cameras differ')
        rows.append(dict(task=task,init=init,instruction=lang,arms=values))
    table=''
    for m,total in summary.items():
        win=sum(r['arms'][m]['success'] and not r['arms']['fixed8']['success'] for r in rows)
        loss=sum(not r['arms'][m]['success'] and r['arms']['fixed8']['success'] for r in rows)
        table+=f'<tr><td>{MODE_NAMES[m]}</td><td>{total["successes"]}/{len(rows)}</td><td>{win} / {loss}</td><td>{100*total["calls"]/total["steps"]:.2f}</td></tr>'
    differences=''
    for name,stats in endpoint['contrasts'].items():
        l,r=name.split('_minus_');lo,hi=stats['task_bootstrap_ci']
        differences+=f'<tr><td>{MODE_NAMES[l]} versus {MODE_NAMES[r]}</td><td>{100*stats["delta"]:+.0f}</td><td>{stats["wins"]} / {stats["losses"]}</td><td>[{100*lo:+.0f}, {100*hi:+.0f}]</td><td>{stats["exact_p"]:.3g}</td></tr>'
    page=Path(__file__).with_name('native_visual.html').read_text().replace('@@TABLE@@',table).replace('@@LABELS@@',json.dumps(MODE_NAMES)).replace('@@AUDIT@@',audit).replace('@@CONTRASTS@@',differences).replace('@@FORKS@@',desc).replace('@@DATA@@',json.dumps(rows,separators=(',',':')).replace('</','<\\/'))
    dest=out/'native-rollouts.html';dest.write_text(page);print('Verified',len(rows)*len(modes),'native trajectories',summary,flush=True)
    (out/'native-summary.json').write_text(json.dumps(dict(arms=summary,physical_starts=len(rows),targets=expected,repeatability=audit,predecision_exceptions=exceptions,first_query_disagreement=forks),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('native_root',type=Path);p.add_argument('main_native_archive',type=Path);p.add_argument('display',type=Path);a=p.parse_args();build(a.native_root,a.main_native_archive,a.display)
