"""Independently replay selected on-policy decisions from the archived noise and states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def unit(x):
    return x / np.sqrt(np.maximum(np.sum(x*x,axis=-1,keepdims=True),np.float32(1.e-10)))


def mixed(history, weights):
    if weights is None:
        return history
    width=np.sqrt(np.float32(history.shape[-1]))
    normalized=unit(history)*width
    prefix=np.cumsum(normalized,axis=0)/np.arange(1,len(history)+1,dtype=np.float32)[:,None]
    state=history+(prefix@weights['mix'])/width
    if 'attention_out' in weights:
        normalized=unit(state)*width
        queries=normalized@weights['attention_q']
        keys=normalized@weights['attention_k']
        scores=(queries@keys.T)/width
        scores[np.triu_indices(len(scores),k=1)]=-np.inf
        probs=np.exp(scores-np.max(scores,axis=-1,keepdims=True))
        probs/=probs.sum(axis=-1,keepdims=True)
        state+=(probs@(normalized@weights['attention_v']))@weights['attention_out']
    return state


def weights_for(root, arm, step, batch):
    if batch:
        return root/'return_evidence'/arm/f'step{step:06d}/batch0/after.npz'
    if step==128:
        return None
    prev={512:128,2048:512}[step]
    # The additional attention residual has zero output at its first source batch.
    prior={'geometry_attention':'geometry_return','native_cost_return':'native_return'}.get(arm,arm)
    return root/'outputs'/prior/f'step{prev:06d}/law.npz'


def replay(path, receipt, weights, threshold):
    errors={'noise':[], 'gaussian_logp':[], 'opening_probability':[], 'choice_disagreement':[]}
    with np.load(path,allow_pickle=False) as trace:
        seed=receipt['case']['noise']
        for j in np.unique([0,len(trace['open'])//2,len(trace['open'])-1]):
            history=trace['history'][j]
            width=np.sqrt(np.float32(history.shape[-1]))
            state=mixed(history,weights)[-1]
            if weights is None:
                mean=np.zeros((10,32),np.float32)
            else:
                mean=(.25*np.tanh((unit(state)*width)@weights['noise']+weights['bias'])).reshape(10,32)
            tick=int(trace['open'][j])
            draw=np.random.default_rng(np.random.SeedSequence([seed,tick])).standard_normal((1,10,32),dtype=np.float32)[0]
            actual=trace['noise'][j]
            signed_error=-(np.square(actual.astype(np.float64)-mean)+np.log(2*np.pi)).sum()/2-trace['logp_noise'][j]
            errors['noise'].append(float(np.max(np.abs(mean+draw-actual))))
            errors['gaussian_logp'].append(float(abs(signed_error)))
        n=len(trace['age'])
        for j in (np.unique([0,n//2,n-1]) if n else []):
            states=mixed(trace['path'][j],weights)
            incoming,outgoing=np.diff(states,axis=0)
            signed=unit(outgoing)-unit(incoming) if min(incoming@incoming,outgoing@outgoing)>1.e-10 else np.zeros_like(incoming)
            orientation=trace['orientation'][j]
            if weights is not None:
                orientation=orientation+weights['direction']
            projected=np.sqrt(np.float32(len(signed)))*(unit(orientation)@signed)+trace['bias'][j]
            prior=-np.log(max(8-int(trace['age'][j]),1))
            score=prior+2*np.tanh((projected-threshold)/2)+(0 if weights is None else weights['clock_bias'])
            prob=1/(1+np.exp(-score))
            uniform=np.random.default_rng(np.random.SeedSequence([seed,int(trace['choice_tick'][j]),1])).random()
            assert uniform==trace['clock_uniform'][j]
            errors['opening_probability'].append(float(abs(prob-trace['clock_probability'][j])))
            errors['choice_disagreement'].append(int(bool(uniform<prob)!=trace['answer'][j]))
    return errors


def audit(root):
    result={}
    for update in sorted((root/'return_evidence').glob('*/step*/batch*/update.json')):
        folder=update.parent
        arm=folder.parent.parent.name
        step=int(folder.parent.name.removeprefix('step'))
        batch=int(folder.name.removeprefix('batch'))
        case=read(update)['source_cases'][0]
        record=folder/(case+'.json')
        raw=folder/(case+'.npz')
        checkpoint=weights_for(root,arm,step,batch)
        if not record.exists() or not raw.exists() or (checkpoint and not checkpoint.exists()):
            continue
        receipt=read(record)
        with raw.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['raw_sha256']
        if checkpoint:
            with np.load(checkpoint,allow_pickle=False) as d:
                weights={k:d[k] for k in d.files}
        else:
            weights=None
        if arm=='native_cost_return':
            base=read(root/read(root/'outputs/native_cost_return/supervised.json')['base']/'receipt.json')
        else:
            motor='stock' if arm=='native_return' else 'turn'
            base=read(root/'outputs'/motor/f'step{step:06d}/receipt.json')
        differences=replay(raw,receipt,weights,base['calibration']['threshold'])
        result[f'{arm}/{step}/{batch}']=dict(case_id=case,behavior_sha256=receipt['behavior'],
            sampled_motor_draws=len(differences['noise']),sampled_opening_opportunities=len(differences['opening_probability']),
            absolute_max={k:max(v,default=None) for k,v in differences.items()},choice_disagreements=sum(differences['choice_disagreement']))
    output=root/'benchmark/independent_credit_replay.json'
    tmp=output.with_suffix('.partial')
    tmp.write_text(json.dumps({'scope':'First registered trajectory of every completed on-policy update. First, middle and last actual draws of each kind. CPU NumPy recomputation from the retained generating weights, past activity, seeds and absolute sampled noises.', 'groups':result},indent=2)+'\n')
    tmp.replace(output)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    groups=audit(parser.parse_args().root)
    print('Independently replayed',len(groups),'source update groups.')
