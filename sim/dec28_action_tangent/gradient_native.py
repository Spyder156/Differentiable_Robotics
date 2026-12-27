"""Execute continuous image-gradient recommendations without snapping them to a grid."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


def run(root,server):
    from sim_client import Sim
    design=json.loads((root/'gradient_protocol.json').read_text())
    plan=json.loads((root/'protocol.json').read_text());folder=root/'gradient_native';folder.mkdir(exist_ok=True)
    sim=Sim(port=21813,server=str(server),log=str(root/'gradient_native_sim.log'))
    try:
        with np.load(root/'source_prefixes.npz') as prefix:
            for name in design['variants']:
                recommendations=root/'gradients'/f'{name}_11.json'
                while not recommendations.is_file():time.sleep(10)
                data=json.loads(recommendations.read_text());assert data['method']==name and data['seed']==11
                for i,(r,dec) in enumerate(zip(plan['cases'],data['rows'])):
                    assert r['key']==dec['key'] and dec['execute_goals']==[i%8,8+(3*i+1)%8]
                    path=folder/(r['key']+'_'+name+'.npz')
                    if path.exists():continue
                    with np.load(root/'scenes'/(r['key']+'.npz')) as scene:
                        reference=(str(scene['start']),str(scene['fork']),scene['rgb'],scene['q'])
                        seq=list(prefix[r['key']])+[scene['actions'][0]]*4
                        qs=[];images=[];actions=[];err=[];hold=[];initial=[];target=[]
                        for goal in dec['execute_goals']:
                            g=scene['state'][goal+5,1,:3];target.append(g.copy())
                            hold.append(float(1000*np.linalg.norm(scene['state'][0,1,:3]-g)))
                            initial.append(float(1000*np.linalg.norm(reference[3][:3]-g)))
                            for method in ('gradient','search','oracle'):
                                xy=dec[method][goal] if method!='oracle' else scene['actions'][goal+5,:2]
                                action=np.array([*xy,0,0,0,0,-1],np.float32)
                                sim.fresh_reset(r['suite'],r['task'],r['init']);assert sim.fingerprint()==reference[0]
                                for a in seq:obs=sim.step(a)
                                def img():return np.asarray(Image.fromarray(obs['img']).resize((224,224),Image.Resampling.BICUBIC))
                                assert sim.fingerprint()==reference[1] and np.array_equal(img(),reference[2]) and np.array_equal(obs['state'],reference[3])
                                for _ in range(8):obs=sim.step(action)
                                im=img();e=float(1000*np.linalg.norm(obs['state'][:3]-g))
                                if method=='oracle':
                                    assert np.array_equal(obs['state'],scene['state'][goal+5,1]) and np.array_equal(im,scene['images'][goal+5,1]),r['key']
                                qs.append(obs['state']);images.append(im[::2,::2]);actions.append(action);err.append(e)
                        tmp=path.with_suffix('.part')
                        with tmp.open('wb') as f:np.savez_compressed(f,key=r['key'],instruction=scene['instruction'],suite=r['suite'],task=r['task'],init=r['init'],
                             planner=name,targets=dec['execute_goals'],goals=target,initial_q=reference[3],cmd=np.array(actions).reshape(2,3,7),
                             q=np.array(qs).reshape(2,3,-1),images=np.array(images).reshape(2,3,112,112,3),error_mm=np.array(err).reshape(2,3),
                             hold_mm=hold,initial_mm=initial,recommendations=sha256(recommendations.read_bytes()).hexdigest(),initial=reference[0],fork=reference[1])
                        tmp.replace(path)
                    print('executed',r['key'],name,flush=True)
    finally:sim.close()
    (root/'gradient_native.complete').write_text('1188 physically executed continuations including 396 identity checks\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('server',type=Path);a=p.parse_args();run(a.root,a.server)
