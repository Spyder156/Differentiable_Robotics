"""Verified paired native camera examples for the contact and grasp-timing study."""
import json
from pathlib import Path

import numpy as np

H=Path('/media/raghav/HardDrive1/ActionTokenisation')


def load_npz(path):
    with np.load(path) as z:
        return {k:z[k] for k in z}


def contact_case():
    native=H/'continuity_control/native'
    for f in sorted(native.glob('*_s11_smooth_ema.npz')):
        stem=f.stem[:-4]
        arms={mode:load_npz(native/(stem+'_'+mode+'.npz')) for mode in ['ema','raw','touch','touch_late']}
        if arms['ema']['success']!=arms['raw']['success'] and all(int(a['touch_at'])>=0 for a in arms.values()):
            assert len({tuple(a['start'].tolist()) for a in arms.values()})==1
            return stem,arms
    raise ValueError('No qualifying contact example')


def mug_cases():
    root=H/'continuity_wait'
    spec=json.loads((root/'witness_plan.json').read_text())
    for row in spec['illustration']:
        key=row['id']
        obs=load_npz(root/'observations'/(key+'.npz'))
        outcome=load_npz(root/'outcomes'/(key+'.npz'))
        replay=load_npz(root/'witness'/(key+'.npz'))
        for field in ['native_hashes','steps','pay']:
            assert np.array_equal(replay[field],outcome[field])
        assert np.array_equal(replay['native_hashes'],obs['native_hashes'])
        for index,delay in enumerate([8,1,3,5,8]):
            frames=replay['rgb'+str(index)]
            assert len(frames)+delay==replay['steps'][index]
            assert np.array_equal(frames[np.linspace(0,len(frames)-1,12,dtype=int)[::3]],outcome['frames'][index])
        arms={}
        for method,delay in [('adaptive',row['adaptive']),('ema',row['ema']),('fixed8',8)]:
            j=[1,3,5,8].index(delay)+1
            first=30+delay
            # Prefix images and state are after the previously applied command; the
            # branch also stores the resulting state after each recorded action.
            img=np.concatenate([obs['rgb'][:first+1],replay['rgb'+str(j)]])
            q=np.concatenate([obs['q'][:first+1],replay['q'+str(j)]])
            u=np.concatenate([obs['prev'][:first+1],replay['a'+str(j)]])
            assert len(img)==len(q)==len(u)==31+replay['steps'][j]
            arms[method]=dict(rgb=img,q=q,a=u,tick=first,ok=bool(replay['pay'][j]),delay=delay)
        assert int(arms['adaptive']['ok'])-int(arms['ema']['ok'])==row['adaptive_minus_ema']
        yield row,arms


def sample(rec,rr,path,t,im):
    rec.set_time('control',sequence=int(t))
    rec.log(path,rr.Image(im).compress(jpeg_quality=82))


def line(rec,rr,path,values):
    v=np.asarray(values)
    ok=np.isfinite(v)
    if ok.any():
        rec.send_columns(path,[rr.TimeColumn('control',sequence=np.flatnonzero(ok))],rr.Scalars.columns(scalars=v[ok]))


def blueprint(bp):
    def tab(name,base,methods,chart):
        row=[bp.Vertical(bp.Spatial2DView(origin=f'{base}/{key}/camera',name=title),
            bp.TextDocumentView(origin=f'{base}/{key}/decision',name='At this control'),row_shares=[3,1],name=title) for key,title in methods]
        return bp.Vertical(bp.Horizontal(*row),bp.TimeSeriesView(origin=base+'/jaw',name=chart),name=name,row_shares=[4,1])
    tabs=[tab('Contact and filtering','contact',[('ema','Uniform smoothing'),('raw','Current image'),('touch','Raw at first touch'),('touch_late','Raw 20 ticks later')],'Measured jaw aperture · mm')]
    for row,_ in mug_cases():
        desc='Adaptive-only' if row['adaptive_minus_ema']>0 else 'Uniform-only'
        tabs.append(tab(desc+' mug placement',row['id'],[('adaptive','Adaptive turn'),('ema','Uniform smoothing'),('fixed8','Retry at +8')],'Measured jaw aperture · mm'))
    return tabs


def record(rec,rr):
    case,arms=contact_case()
    for mode,z in arms.items():
        p='contact/'+mode
        for t,img in zip(z['frames'],z['rgb']):sample(rec,rr,p+'/camera',t,img)
        for signal,val in [('contact',z['touch']),('current_visual_window',z['pulse']),('camera_turn_degrees',z['turn']),('gripper_command',z['a'][:,6]),('object_height_change_mm',1000*z['height'])]:
            line(rec,rr,p+'/'+signal,val)
        line(rec,rr,'contact/jaw/'+mode,1000*np.abs(z['q'][:,6]-z['q'][:,7]))
        for t in range(int(z['steps'])+1):
            rec.set_time('control',sequence=t)
            if t<int(z['steps']):
                text=f"Control {t} · {'new plan' if t%10==0 else 'plan row '+str(t%10)}. Command {'close' if z['a'][t,6]>0 else 'open'}. Fingertip contact {'yes' if z['touch'][t] else 'no'}."
                rec.log(p+'/command',rr.Tensor(z['a'][t]));rec.log(p+'/measured_robot',rr.Tensor(z['q'][t]))
            else:text='Completed the task.' if z['success'] else 'Reached the time limit.'
            rec.log(p+'/decision',rr.TextDocument(f'**{case}**\n\n{text}\n\nFirst registered-fit example with observed contact in all arms and a difference between raw and uniform success.',media_type='text/markdown'))
    for row,arms in mug_cases():
        for name,z in arms.items():
            p=row['id']+'/'+name
            line(rec,rr,row['id']+'/jaw/'+name,1000*np.abs(z['q'][:,6]-z['q'][:,7]))
            for t,img in enumerate(z['rgb']):
                sample(rec,rr,p+'/camera',t,img)
                rec.log(p+'/last_applied_command',rr.Tensor(z['a'][t]));rec.log(p+'/measured_robot',rr.Tensor(z['q'][t]))
                if t==len(z['rgb'])-1:message='Mug on plate.' if z['ok'] else 'Placement failed.'
                elif t<z['tick']:message='Continuing the original approach and grasp.' if t<31 else 'Wait at this opportunity.'
                elif t==z['tick']:message=f"Retry now · +{z['delay']} controls after reference closure."
                else:message='Executing the shared recovery motion.'
                rec.log(p+'/decision',rr.TextDocument(f'**{message}**\n\nCase {row["id"]}. Selected to show one actual outcome disagreement in each direction. The common retry controller uses simulator object poses.',media_type='text/markdown'))


if __name__=='__main__':
    print(contact_case()[0],[(row['id'],{k:(a['delay'],a['ok']) for k,a in arms.items()}) for row,arms in mug_cases()])
