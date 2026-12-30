"""Check actual source-frame gradients and calibration shapes before fitting the registered cohort."""
from pathlib import Path
import io,json,subprocess
import numpy as np
from dispatch import ROOT,REPO,REMOTE,SSH,pack,command
from fit_dispatch import raw_npz
from evidence import SENSORS

def main():
    paths=sorted((ROOT/'source/branches').glob('*_uniform_now.npz'))
    film=next(p for p in paths if '_i07' in p.name)
    rows=[]
    for p in paths:
        with np.load(p) as z:
            if 'front' not in z:continue
            rows.append(dict(**{k:z[k] for k in SENSORS},scene=str(z['scene']),id=str(z['case']),split='validation' if int(z['layout'])==7 else 'fit',suite=str(z['suite'])))
    ix=[i for i,r in enumerate(rows) if r['split']=='fit'][:3]+[i for i,r in enumerate(rows) if r['split']=='validation'][:2]
    sensors={k:np.stack([rows[i][k] for i in ix]) for k in rows[0]}
    with np.load(film) as t: tape=raw_npz(id=t['case'],q=t['q'][:41],prev=t['prev'][:41],front=t['tape_front'][:41],wrist=t['tape_wrist'][:41],language=t['tape_language'])
    files={p.name:p.read_bytes() for p in (ROOT/'source/producer').glob('*.py')}
    for k in ('learning','runtime','calibrate'):files[k+'.py']=(Path(__file__).parent/(k+'.py')).read_bytes()
    files.update({'s.npz':raw_npz(**sensors),'rate.npz':tape})
    code="""
from calibrate import *
from learning import Dataset,architecture,grad_diagnostic,rank
from runtime import ReturnPolicy
from pixel_model import PixelActor,PixelPolicy
import sys, json
torch.set_num_threads(1)
s=dict(np.load('s.npz'));t=dict(np.load('rate.npz'));weights=sys.argv[1]
y=np.zeros((len(s['id']),4),dtype='f');y[::2,0]=1;y[1::2,1]=1
d=Dataset(s,dict(ids=s['id'],reward=y))
base=torch.load(weights,map_location='cpu',weights_only=True)['state']
m,_=architecture(base,'turn','joint_binary')
gr=grad_diagnostic(m,d,d.fit,d.y[:,:2])
assert gr['param_l2']['image']>0 and gr['param_l2']['mixer']>0 and gr['param_l2']['clock']>0
parent=PixelActor('fixed').cuda().eval();parent.load_state_dict(base)
with torch.no_grad():plans=parent.native(parent.forecasts(encode(parent,t)[:,-1]))
rate=calibrate(m,[t],[plans]);p=ReturnPolicy(parent,m,'joint_binary');base=PixelPolicy(parent,'cuda')
for tick in range(len(t['q'])):
    inp=t['front'][tick],t['wrist'][tick],t['q'][tick],t['prev'][tick],t['language'],tick
    action,meta=p.step(*inp,force_start=tick%10==0);ref,extra=base.step(*inp)
    assert np.array_equal(action,ref) and np.array_equal(meta['proposal'],extra['proposal'])
print(json.dumps(dict(engineering_only=True,source_rgb_shape=list(s['front'].shape),artificial_reward=True,raw_gradient=gr,rate=rate,exact_action_parity=len(t['q']))))
"""
    files['fixture.py']=code.encode()
    loc=REMOTE+'/preflight'
    command(f'mkdir -p {loc} && tar -xf - -C {loc}',input=pack(files))
    parent=json.loads((ROOT/'source/source_lock.json').read_text())['actor']
    result=command(f'cd {loc} && PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python fixture.py {REMOTE}/motor_{parent[:16]}.pt',stdout=subprocess.PIPE)
    out=ROOT/'engineering.json';out.write_bytes(result.stdout);print(out)
if __name__=='__main__':main()
