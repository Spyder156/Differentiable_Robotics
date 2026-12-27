"""Portable native camera comparison and self-contained report for in-plan feedback."""
import base64,io,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from results import OUT,digest,save

def films(root,reg):
    chosen={}
    for case in reg['cases']:
        chosen.setdefault(case[0],case)
    output={}
    for suite,case in chosen.items():
        for seed in reg['seeds']:
            for mode in reg['arms']:
                for noise in (0,1):
                    name=f'{case[0]}_{case[1]}_{case[2]}_{seed}_{mode}_{noise}.npz'
                    with np.load(root/'native'/name) as f:
                        rgb=[]
                        for frame in f['rgb']:
                            mem=io.BytesIO();Image.fromarray(frame).save(mem,format='JPEG',quality=83);rgb.append(base64.b64encode(mem.getvalue()).decode())
                        output[f'{suite}/{seed}/{mode}/{noise}']=dict(name=name,task=str(f['instruction']),at=f['frames'].tolist(),rgb=rgb,steps=int(f['steps']),success=bool(f['success']),
                            onset=int(f['onset']),axis=int(f['axis']),calls=f['calls'].tolist(),finger=(abs(f['q'][:,6]-f['q'][:,7])*1000).round(1).tolist(),
                            prediction=((abs(f['predicted_q'][:,6]-f['predicted_q'][:,7]))*1000).round(1).tolist(),error=f['innovation'][:,0].round(3).tolist())
    return output

def write(root):
    a=json.loads((root/'audit.json').read_text());reg=json.loads((root/'registration.json').read_text())
    lock=json.loads((root/'lock.json').read_text());primary=root.parent
    registered={}
    for name,expected in lock['runtime'].items():
        candidates=[root/'code'/name,primary/'code'/name]
        source=next((p for p in candidates if p.exists() and digest(p)==expected),None)
        if source is None:raise ValueError('Missing pinned runtime source '+name)
        registered[name]=dict(path=str(source.relative_to(primary)),sha256=expected)
    for seed,expected in lock['actor'].items():
        path=primary/'joint'/f'joint_{seed}.pt'
        if digest(path)!=expected:raise ValueError('Missing parent ACT checkpoint')
        registered['joint_'+seed]=dict(path=str(path.relative_to(primary)),sha256=expected)
    save(root/'ancestry.json',registered)
    compact={k:v for k,v in a.items() if k not in ('training','reactions')}
    compact['reactions']={k:{t:v for t,v in r.items() if t!='rows'} for k,r in a['reactions'].items()}
    compact['train']={k:{t:v for t,v in r.items() if t in ('seed','chosen','heldout_by_initialization','train_windows','validation_windows','forecast_validation','static_view_mae')} for k,r in a['training'].items()}
    template=Path(__file__).with_name('viewer.html').read_text()
    html=template.replace('/*DATA*/',json.dumps(compact,separators=(',',':'))).replace('/*FILMS*/',json.dumps(films(root,reg),separators=(',',':')))
    temp=root/'index.part';temp.write_text(html);temp.replace(root/'index.html')
    items=['index.html','audit.json','trials.json','registration.json','lock.json','ancestry.json','code/PROTOCOL.md','code/REPLAY.md']
    items+=['models/'+p.name for p in sorted((root/'models').glob('*.json'))]
    items+=['diagnostics/'+p.name for p in sorted((root/'diagnostics').glob('*.json'))]
    target=root/'corrective-study.zip';tmp=target.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as f:
        for n in items:f.write(root/n,n)
    tmp.replace(target)
    allfiles=[p for folder in ['native','receipts','models','code','diagnostics','replay_source'] for p in sorted((root/folder).glob('*')) if p.is_file()]
    allfiles+=[root/n for n in ['index.html','audit.json','trials.json','registration.json','lock.json','corrective-study.zip','new_language.npz','ancestry.json']]
    manifest=root/'evidence.sha256';tmp=manifest.with_suffix('.part')
    tmp.write_text(''.join(digest(p)+'  '+str(p.relative_to(root))+'\n' for p in allfiles));tmp.replace(manifest)
    save(root/'verified.json',dict(episodes=a['episodes'],files=len(allfiles),bytes=sum(p.stat().st_size for p in allfiles),evidence=digest(manifest),report=digest(root/'index.html')))
if __name__=='__main__':write(OUT)
