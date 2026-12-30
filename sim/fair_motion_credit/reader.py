"""Build an offline native film reader from verified counterfactuals and full robot rollouts."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from protocol import ROOT,record


def sheet(path,tapes):
    width=max(len(f) for f,w in tapes);h,w=tapes[0][0].shape[1:3]
    canvas=Image.new('RGB',(width*w,2*len(tapes)*h))
    for row,views in enumerate(tapes):
        for cam,frames in enumerate(views):
            for i,im in enumerate(frames):
                canvas.paste(Image.fromarray(im),(i*w,(2*row+cam)*h))
    canvas.save(path,quality=88)
    return [w,h]


def crop_pair(root,folder,row,assets):
    label=folder.replace('/','-')
    tapes=[];traces=[]
    for arm in ('now','wait'):
        with np.load(root/folder/'branches'/(row['id']+'_'+arm+'.npz')) as z:
            if folder in ('onpolicy','mature/source'):
                tapes.append((z['front_film'],z['wrist_film']))
                times=z['frames']
            else:
                tapes.append((z['film_front'],z['film_wrist']))
                times=z['film_ticks']
            last=z['launch'];actions=z['a']
            sample=np.asarray([0,*last.tolist(),*times.tolist(),int(z['fork']),int(z['delay'])])
            sample=np.unique(sample[(sample>=0)&(sample<len(actions))])
            traces.append(dict(ticks=times.tolist(),queries=last.tolist(),selected_ticks=sample.tolist(),
                xyz_mm=((z['q'][:,:3]-z['q'][0,:3])*1000).round().astype(int).tolist(),
                jaw=actions[:,-1].astype(int).tolist(),clauses=z['clauses'][-1].astype(int).tolist()))
            title=str(z['task_name'])
    key=label+'_'+row['id']+'.jpg';size=sheet(assets/key,tapes)
    return dict(id=row['id'],scene=row['scene'],split=row['split'],title=title,source=label,
                stratum=row['stratum'],exact=row['exact'],diffs=row['diffs'],fork=row['fork'],delay=row['later'],
                steps=row['steps'],goals=row['goals'],calls=row['calls'],views=traces,size=size,image='frames/'+key)


def build(root):
    dest=root/'reader';assets=dest/'frames';assets.mkdir(exist_ok=True,parents=True)
    pair=[];stats={};choices={};support={};mechanism={}
    for group in ('source','heldout'):
        release=root/group/'release'
        if not (release/'verified.json').exists():
            ready=sorted((root/group/'checkpoints').glob('wave*/verified.json'))
            if not ready:continue
            release=ready[-1].parent
        stats[group]=json.loads((release/'summary.json').read_text())
        if (release/'physical_support.json').is_file():support[group]=json.loads((release/'physical_support.json').read_text())['groups']
        if (release/'mechanism.json').is_file():mechanism[group]=json.loads((release/'mechanism.json').read_text())['summary']
        for row in json.loads((release/'cases.json').read_text()):
            pair.append(crop_pair(root,group,row,assets))
    onpolicy={}
    mature_source={}
    for folder in ('onpolicy','mature/source'):
        paired=root/folder/'release/verified.json'
        if not paired.is_file():continue
        release=paired.parent
        meta=json.loads(paired.read_text())
        if folder=='onpolicy':onpolicy=meta
        else:mature_source=meta
        rows=json.loads((release/'cases.json').read_text())
        def summarize(values):
            goals=np.array([v['goals'] for v in values])
            return dict(n=len(values),strict=sum(v['eligible'] for v in values),
                        now=int(goals[:,0].sum()),wait=int(goals[:,1].sum()),
                        now_only=int((goals[:,0]>goals[:,1]).sum()),later_only=int((goals[:,0]<goals[:,1]).sum()))
        stats[folder.replace('/','-')]={k:summarize(rs) for k,rs in [('all',rows),('fit',[r for r in rows if r['split']=='fit']),
                            ('validation',[r for r in rows if r['split']=='validation'])] if rs}
        pair.extend(crop_pair(root,folder,row,assets) for row in rows)
    onfits={}
    onmodel=root/'onpolicy/models'
    if (onmodel/'weights_lock.json').exists():
        sealed=json.loads((onmodel/'weights_lock.json').read_text())
        for name in sealed['checkpoints']:
            row=json.loads((onmodel/(name+'.json')).read_text())
            onfits[name]={k:row[k] for k in ('selected','seed','mode','treatment','stream','rank','informative_new')}
            grad=row['pure_new_gradient']
            onfits[name]['new_rgb_parameter_l2']=grad['param_l2']['image']
            onfits[name]['new_mixer_parameter_l2']=grad['param_l2']['mixer']
    def finished(folder):
        path=root/folder/'summary.json'
        return json.loads(path.read_text()) if path.is_file() else {}
    locked=root/'models/decisions.json'
    if locked.exists() and 'heldout'in stats:
        table=json.loads(locked.read_text())
        choices={m:{key:float(v['scores'][i]-v['threshold']) for i,key in enumerate(table['ids'])}
            for m,v in table['methods'].items()}
    grades=root/'native/summary.json';grades=grades if grades.exists() else root/'native/progress.json'
    whole=json.loads(grades.read_text()) if grades.exists() else {}
    models={r.stem:{k:v for k,v in json.loads(r.read_text()).items() if k in
                    ('mode','recipe','seed','selected','fit_nonconstant','source_fit','source_validation','gradient','steps','rank_initial','rank_selected','common_motor_at_deployment')}
            for r in sorted((root/'models').glob('*_*.json')) if r.stem.rsplit('_',1)[-1].isdigit()}
    from native_reader import build as build_live
    live=build_live(root)
    full_live=build_live(root,full=True)
    from pipeline import build as build_pipeline
    build_pipeline(root)
    from confirmation_reader import build as build_confirmation,build_mature
    reserved=build_confirmation(root)
    mature_gallery=build_mature(root)
    from mature_repeat_reader import build as repeat_films
    replication_gallery=repeat_films(root)
    from replication_events import run as acquisition
    replica_events=acquisition(root)
    genuine=root/'fullstep/summary.json'
    full_results=json.loads(genuine.read_text()) if genuine.exists() else {}
    gradefile=root/'heldout/grade.json';one={}
    if gradefile.exists():
        doc=json.loads(gradefile.read_text())
        selected=('always_now','always_defer','joint_binary_direct_11/at_rate','joint_binary_turn_11/at_rate',
                  'joint_binary_direct_11/hash_same_count','joint_binary_turn_11/hash_same_count','full_direct/source_calibrated','full_turn/source_calibrated')
        one={k:doc['scores'][k] for k in selected if k in doc['scores']}
    parity=root/'native/independent_anchor.json'
    comparison=json.loads(parity.read_text()) if parity.exists() else {}
    occupancy=comparison.get('strict_fork_age_support',{})
    receipt_folder=dest/'receipts';receipt_folder.mkdir(exist_ok=True)
    receipts={}
    from training_exposure import run as tally_draws
    tally_draws(root)
    draws=json.loads((root/'training_exposure.json').read_text())['stages']
    from mature_exact import run as exact_paired
    mature_exact=exact_paired(root)
    from query_caps import run as audit_caps
    caps=audit_caps(root)
    from clock_content import run as inspect_content
    inspect_content(root)
    clocks=json.loads((root/'clock_content.json').read_text())['policies']
    for relative in ('query_caps.json','clock_content.json','training_exposure.json','source/release/verified.json','heldout/release/verified.json','native/verified.json',
          'native/independent_anchor.json','native/selected_readout.json','native/equivalent.json','onpolicy/release/verified.json','onpolicy/models/weights_lock.json',
          'onpolicy/confirmation/summary.json','fullstep/summary.json','fullstep/duration/summary.json',
          'mature/registration.json','mature/source/release/verified.json','mature/source_comparison.json',
          'mature/fits/weights_lock.json','mature/native/deployment_lock.json','mature/verified.json','mature/paired_exact.json','mature_replication/layouts.json','mature_replication/registration.json',
          'mature_replication/summary.json','mature_replication/verified.json','mature_replication/swap_mapping.json','mature_replication/discordant_acquisition.json'):
        source=root/relative
        if source.exists():
            name=relative.replace('/','_')
            shutil.copyfile(source,receipt_folder/name)
            receipts[relative]='receipts/'+name
    data=dict(replication_events=replica_events,replication_rrd=(dest/'recordings/mature-replication.rrd').is_file(),query_caps=caps,replication=finished("mature_replication"),replication_gallery=replication_gallery,mature_exact=mature_exact,clock_content=clocks,training_exposure=draws,receipts=receipts,mature_source=mature_source,mature=finished("mature"),mature_gallery=mature_gallery,reserved=reserved,exposure=comparison.get('training_exposure',{}),occupancy=occupancy,onpolicy=onpolicy,onfits=onfits,confirmation=finished("onpolicy/confirmation"),duration=finished("fullstep/duration"),one_fork=one,full_live=full_live,full_results=full_results,live=live,pairs=pair,support=support,mechanism=mechanism,stats=stats,scores=choices,models=models,whole=whole)
    # data.js works directly under file://, without browser fetch permissions.
    (dest/'data.js').write_text('const experiment = '+json.dumps(data,separators=(',',':'),allow_nan=False)+';\n')
    (dest/'index.html').write_text(Path(__file__).with_name('reader.html').read_text())
    print(dest/'index.html',len(pair),'verified paired movies',len(models),'fitted clocks')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);build(p.parse_args().root)
