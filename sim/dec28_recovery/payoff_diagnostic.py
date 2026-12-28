"""Test the frozen signed geometry against the chosen motor's true prospective returns."""
from pathlib import Path
import json,sys
import numpy as np
def auc(score,target):
    p=score[target];n=score[~target]
    if not len(p) or not len(n):return None
    return float(((p[:,None]>n)+(p[:,None]==n)*.5).mean())
def main(root):
    folder=root/'labels/test';data={};actual=[];cond=[]
    for p in sorted(folder.glob('g*.json')):
        r=json.loads(p.read_text());b={v['chosen']:v['success']for v in r['branches']};seal=json.loads(p.with_name(p.stem+'_precommit.lock').read_text());cond.extend([r['condition']+'/'+r['disturbance']]*2)
        actual.extend(int(b[g][g])-int(b[-1][g])for g in [0,1])
        for key,x in seal['predictions'].items():
            v=data.setdefault(key,dict(score=[],trajectory=[]));v['score']+=x['score']
            if 'trajectory' in x:v['trajectory']+=x['trajectory']
    y=np.array(actual);metrics={};series={}
    for key,m in data.items():
        z=np.array(m['score'])
        metrics[key]=dict(n=len(y),beneficial_auc=auc(z,y>0),harmful_auc=auc(-z,y<0),mse=float(np.square(z-y).mean()),mean_by_payoff={str(k):float(z[y==k].mean())for k in [-1,0,1] if np.any(y==k)},sd=float(z.std()))
        if m['trajectory']:
            z=np.asarray(m['trajectory']);series[key]=[dict(model_input_frames=j+5,sampled_native_control_from_decision=-22+2*j,beneficial_auc=auc(z[:,j],y>0),mse=float(np.square(z[:,j]-y).mean()))for j in range(z.shape[1])]
    (root/'payoff_diagnostic.json').write_text(json.dumps(dict(n=len(y),actual={str(k):int((y==k).sum())for k in [-1,0,1]},readers=metrics,causal_prefixes_seed11=series),indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
