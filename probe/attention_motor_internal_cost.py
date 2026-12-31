"""Profile each frozen whole-flow implementation on the same real source image history."""
import json,time
import jax
import numpy as np
from attention_motor_internal import ROOT,H,NativePolicy
from bank import Encoded


def main():
    enc=Encoded(json.loads((ROOT/'normalization.json').read_text()))
    row=next(r for r in json.loads((ROOT/'roster.json').read_text()) if r['split']=='validation')
    name={v['task_index']:v['task'] for v in map(json.loads,(ROOT/'public_tasks.jsonl').read_text().splitlines())}[row['task']]
    with np.load(ROOT/'data'/f"ep{row['id']}.npz") as z:
        idx=20+np.arange(-8,1,2);rgb=z['rgb'][idx][None]
        q=enc.scaled(z['q'][idx],'q')[None]
        prev=enc.scaled(z['a'][idx-1],'a')[None]
    ids,valid=map(np.asarray,zip(*[enc.prompt(name,x) for x in q[0]]))
    noise=np.random.default_rng(234).standard_normal((1,H,32),dtype='f')
    result={}
    for mode in ('parent','continue','one','two'):
        m=NativePolicy(11,mode);sp=m.vision(m.params,rgb)
        samples=[]
        for it in range(45):
            start=time.perf_counter()
            pref,mask,_,_=m.mix(m.params,sp,q,prev,ids[None],valid[None],noise,np.array([0]))
            jax.block_until_ready(pref);mid=time.perf_counter()
            pred=m.motor(m.params,pref,mask,noise);jax.block_until_ready(pred);end=time.perf_counter()
            if it>=5:samples.append([(mid-start)*1000,(end-mid)*1000])
        result[mode]=dict(median_ms=np.median(samples,0).tolist(),p90_ms=np.quantile(samples,.9,axis=0).tolist(),samples=40)
    (ROOT/'cost.json').write_text(json.dumps(dict(columns=['history_conditioning','four_flow_steps'],gpu=str(jax.devices()[0]),
             case=row,clock='synchronous singleton with precomputed image features; all four solve steps execute'),indent=2)[:-1]+', "arms":'+json.dumps(result,indent=2)+'}\n')

if __name__=='__main__':main()
