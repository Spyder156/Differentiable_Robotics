"""Render all registered motor deployments and reconstruct task success from native records."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image


def build(root,sources):
    gallery={};numbers={}
    for name,source in sources.items():
        if not (source/'complete').is_file():continue
        lock=json.loads((source/'lock.json').read_text());trial={};condition={}
        for s,t,i in lock['cases']:
            key=f'{s}_t{t:02d}_i{i:02d}';arms={};markers=set()
            for mode in lock['modes']:
                path=source/(key+'_'+mode+'.npz')
                with np.load(path) as f:
                    q=f['q'];a=f['action'];n=int(f['steps']);assert len(q)==len(a)==n
                    dense='clock' in f and str(f['clock'])=='dense'
                    assert np.array_equal(f['cuts'],np.array([]) if dense else np.arange(0,n,10))
                    if 'motor_outputs' in f:assert int(f['motor_outputs'])==n
                    markers.add((str(f['fingerprint']),str(f['initial'])))
                    frames=[]
                    for rgb in f['rgb']:
                        buff=io.BytesIO();Image.fromarray(rgb).save(buff,format='JPEG',quality=68);frames.append(base64.b64encode(buff.getvalue()).decode())
                    item=dict(success=bool(f['success']),calls=len(f['cuts']),controls=n,hand_displacement_m=float(np.max(np.linalg.norm(q[:,:3]-q[0,:3],axis=1))),jaw_command_sign_changes=int(np.count_nonzero(np.diff(a[:,-1]>0))),suite=s)
                    condition.setdefault(mode,[]).append(item)
                    arms[mode]=dict(**item,frames=frames,times=f['frame_times'].tolist())
            assert len(markers)==1,key
            trial[key]=arms
        gallery[name]=trial
        numbers[name]={k:dict(familiar=sum(x['success'] for x in v if x['suite']!='10'),withheld=sum(x['success'] for x in v if x['suite']=='10'),total=sum(x['success'] for x in v),n=len(v),calls=sum(x['calls'] for x in v),median_hand_displacement_m=float(np.median([x['hand_displacement_m'] for x in v])),median_jaw_command_sign_changes=float(np.median([x['jaw_command_sign_changes'] for x in v]))) for k,v in condition.items()}
    if not gallery:raise ValueError('No complete native cohort')
    (root/'native.json').write_text(json.dumps(numbers,indent=2));html=Path(__file__).with_name('native.html').read_text();(root/'native.html').write_text(html.replace('/*DATA*/null',json.dumps(dict(gallery=gallery,results=numbers),separators=(',',':'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('native_data',type=Path);a=p.parse_args();build(a.root,{'Initial':a.native_data/'repr_native','Corrected':a.native_data/'repr_corrected','Unified':a.native_data/'unified'})

