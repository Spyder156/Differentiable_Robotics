"""Build a portable scientific viewer from archived recordings and locked predictions."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from summarize import display_groups


def jpeg(x):
    b=io.BytesIO();Image.fromarray(x).save(b,format='JPEG',quality=91);return base64.b64encode(b.getvalue()).decode()


def planning_example(root,composed):
    folder=root/('composition' if composed else 'counterfactual')
    table=folder/('results.json' if composed else 'novel.json')
    if not table.exists():return None
    results=json.loads(table.read_text())['results']
    names=['hold','close','+x','−x','+y','−y','+z']
    labels=[a+' then '+b for a in names for b in names] if composed else names
    out={}
    for task in (0,4):
        key=f'composed_10_{task:02d}_19' if composed else f'novel_10_{task:02d}_07'
        with np.load(folder/'scenes'/(key+'.npz')) as f:
            ends=f['endpoints'] if composed else f['rgb'][:,1]
            q=f['state'] if composed else f['q'][:,-1]
            case=dict(start=jpeg(f['history'][-1]),end=[jpeg(v) for v in ends],eef=(1000*q[:,:3]).round(3).tolist(),jaw=(1000*(q[:,6]-q[:,7])).round(3).tolist(),worlds={})
        for arm in ('demo_only','factual','unpaired','paired'):
            rs=results[arm+'_11'] if composed else results[arm+'_11']['rows'];r=next(r for r in rs if r['key']==key)
            case['worlds'][arm]=r['choices' if composed else 'choice']
        reference=root/'counterfactual/templates'
        experiment=reference/('composed.json' if composed else 'seven.json')
        if experiment.exists():
            k=str(json.loads((reference/'freeze.json').read_text())['k'])
            rows=json.loads(experiment.read_text())['results'][k]
            case['worlds']['Nearest source effects']=next(row['choice'] for row in rows if row['key']==key)
        out[key]=case
    return dict(labels=labels,cases=out)


def precision_examples(root):
    d=root/'precision_physical';file=d/'choices.json'
    if not (d/'summary.json').is_file():return None
    plan=json.loads(file.read_text());cases={}
    for suite in ('spatial','object','goal','10'):
        key=f'precision_{suite}_01_10';i=plan['order'].index(key)
        with np.load(d/'scenes'/(key+'.npz')) as f:
            q=f['q'][:,[3,7]];images=f['rgb'][:,[3,7]]
            case=dict(initial=jpeg(f['history'][-1]),ends=[[jpeg(im) for im in seq] for seq in images],
                ee=(1000*q[:,:,:3]).tolist(),jaw=(1000*(q[:,:,6]-q[:,:,7])).tolist())
        case['worlds']={name:plan['pairs'][name]['forward']['choices'][i] for name in ('native32__native32','nativebf__nativebf','nativebf__native32','native32__nativebf')}
        cases[key]=case
    return dict(cases=cases,summary=json.loads((d/'summary.json').read_text()))


def offgrid_examples(root):
    out=root/'offgrid';raw=root.parent/'dec28_clock/continuous'
    if not (out/'results.json').is_file():return None
    report=json.loads((out/'results.json').read_text());scored=json.loads((out/'scene_scores.json').read_text())
    meta=json.loads((raw/'protocol.json').read_text());metrics={};cases={}
    for encoder in ('dino','inertia'):
        for scale in ('white','native'):
            for metric in ('euclidean','action'):
                tag=f'{encoder}_{scale}_{metric}_t8__local'
                metrics[tag]={s:{k:v['mean'] for k,v in group.items()} for s,group in report['metrics'][tag].items()}
    for suite in ('10','90'):
        row=next(r for r in meta['cases'] if r['suite']==suite);key=row['key']
        with np.load(raw/'scenes'/(key+'.npz')) as f:
            image=f['images'][5:];state=f['state'][5:]
            case=dict(image=jpeg(f['rgb']),end=[[jpeg(v) for v in p] for p in image],
                      ee=(1000*state[:,:,:3]).tolist(),decisions={})
        for encoder in ('dino','inertia'):
            for coordinates in ('white','native'):
                tag=f'{encoder}_{coordinates}_euclidean'
                case['decisions'][tag]=[next(q['choices'] for q in scored[f'{tag}_t{t}__local'] if q['key']==key) for t in (4,8)]
        cases[key]=case
    return dict(metrics=metrics,cases=cases,actions=meta['commands_xy'][5:])


def native_actor_examples(root):
    directory=root/'pixel_actor/native'
    result={}
    for arm in sorted(directory.glob('*')):
        if not (arm/'verified.json').exists():
            continue
        cases={}
        for path in sorted(arm.glob('*/*.npz')):
            with np.load(path) as row:
                suite=str(row['suite']);task=int(row['task']);start=int(row['init'])
                if suite not in ('object','10') or task!=0 or start!=17:
                    continue
                case=cases.setdefault('Object 0' if suite=='object' else 'Long horizon 0',{})
                case[str(row['kind'])]=dict(success=bool(row['success']),steps=int(row['steps']),
                    calls=row['calls'].tolist(),frames=row['frames'].tolist(),
                    rgb=[jpeg(image) for image in row['rgb']])
        result[arm.name]=cases
    return result


def run(root):
    summary=display_groups(root);example=json.loads((root/'example.json').read_text())
    names=[f'fresh_{suite}_0_23' for suite in ['spatial','object','goal','10']]
    native={}
    for k in names:
        with np.load(root/'physical/episodes'/(k+'.npz')) as f:native[k]=[jpeg(f['history'][-1])]+[jpeg(f[arm][-1]) for arm in ('hold','close','translate')]
    world={}
    for label,key in [('DINO world (seed 11)','fixed_raw_11'),('INERTIA world (seed 11)','fixed_inertia_11'),('Guarded prediction (seed 11)','guard_small_prediction_11'),('Guarded straight (seed 11)','guard_small_straight_11'),('Spatial transport (seed 11)','transport_transport_11'),('Pixel straight (seed 11)','pixel_lastblock_straight_11')]:
        p=root/'assay'/(key+'.json')
        if p.exists():world[label]={r['name']:r for r in json.loads(p.read_text())['scenes'] if r['name'] in names}
    comp=None
    if (root/'composition/results.json').exists():
        d=json.loads((root/'composition/results.json').read_text())['results'];comp={k:np.mean([r['distinct_commands']['model'] for seed in [11,22,33] for r in d[f'{k}_{seed}']],axis=0).tolist() for k in ['demo_only','factual','unpaired','paired']}
    control_file=root/'nonvisual_controls.json'
    controls=json.loads(control_file.read_text()) if control_file.exists() else None
    figures={}
    for label,name in [('Camera trajectories','heldout_trajectory'),('Physical readout and planning','physical_readout_vs_planning'),('Whitening changes geometry','whitening_changes_geometry'),('Two-command native plans','two_command_planning'),('Smooth camera translation','subpixel_camera_response'),('Unseen planar motion','offgrid_visual_jacobian'),('Closed-loop goal-image control','closed_reach/closed_loop_reach'),('Remaining LIBERO-90 task confirmation','confirm_reach/confirmation')]:
        pdf=root/(name+'.pdf')
        if pdf.exists():figures[label]=dict(filename=pdf.name,data=base64.b64encode(pdf.read_bytes()).decode())
    extra={}
    if (root/'closed_reach/verification.json').is_file():
        reach=json.loads((root/'closed_reach/results.json').read_text())
        extra['closedReach']={k:v['final_mm']['mean'] for k,v in reach['stats']['all'].items()}
    if (root/'confirm_reach/verification.json').is_file():
        confirmation=json.loads((root/'confirm_reach/results.json').read_text())
        extra['confirmReach']={k:[v['final']['mean'],v['within10']['mean']] for k,v in confirmation['summary'].items()}
    for key,path in [('metric','secondary.json'),('feedback','feedback/summary.json'),('actor','pixel_actor/summary.json')]:
        if (root/path).is_file():extra[key]=json.loads((root/path).read_text())
    if (root/'subpixel/viewer.json').exists():
        extra['subpixel_view']=json.loads((root/'subpixel/viewer.json').read_text())
        extra['subpixel']=json.loads((root/'subpixel/summary.json').read_text())
    template_feedback=root/'feedback/template.json'
    if template_feedback.exists() and 'feedback' in extra:
        extra['feedback']['models']['Nearest source effects']=json.loads(template_feedback.read_text())['summary']
    reference=root/'counterfactual/templates'
    if (reference/'freeze.json').is_file():
        k=str(json.loads((reference/'freeze.json').read_text())['k'])
        extra['templates']={}
        for split in ['seven','composed']:
            rows=json.loads((reference/(split+'.json')).read_text())['results'][k]
            extra['templates'][split]={key:np.mean([v[key] for v in rows]) for key in ['correct','within','jaw','eef']}
        extra['templates']['k']=int(k)
    packed=dict(offgrid=offgrid_examples(root),precision=precision_examples(root),actorCases=native_actor_examples(root),extra=extra,episode=example,native=native,viewWorlds=world,summary=summary,comp=comp,controls=controls,figures=figures,newPlanning=planning_example(root,False),composedPlanning=planning_example(root,True))
    html=Path(__file__).with_name('viewer.html').read_text().replace('PACKET',json.dumps(packed,separators=(',',':')).replace('</','<\\/'))
    tmp=root/'index.partial';tmp.write_text(html);tmp.replace(root/'index.html');print(root/'index.html',len(html))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

