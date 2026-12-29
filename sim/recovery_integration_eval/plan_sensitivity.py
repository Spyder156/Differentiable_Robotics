"""Replicate the frozen clock and intervene on only its unexecuted command values."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import importlib.util
import numpy as np
import torch
from common import read, save, digest, paired


def edit_plan(queue,how):
    edited=queue.clone()
    if how=='intact':return edited
    if how=='zero_values':edited[...,:7]=0
    elif how=='reverse_committed':
        flat=edited.reshape(-1,20,9)
        for seq in flat:
            n=int(seq[:,8].sum().item())
            assert torch.all(seq[:n,8]==1) and torch.all(seq[n:,8]==0) and torch.all(seq[:n,7]==1)
            seq[:n,:7]=seq[:n,:7].flip(0)
    else:raise ValueError(how)
    assert torch.equal(queue[...,7:],edited[...,7:])
    return edited


def inference(root,checkpoints=None,approved=None):
    ck=checkpoints or root/'model/gates';dest=root/'analysis/sensitivity';dest.mkdir(parents=True,exist_ok=True)
    assert approved and digest(ck/'decision_lock.json')==approved
    manifest=read(ck/'weights_lock.json')
    assert digest(ck/'gate.py')==manifest['code']['gate.py']
    assert digest(ck/'source_features.npz')==manifest['source_features']
    loader=importlib.util.spec_from_file_location('frozen_recovery_gate',ck/'gate.py')
    gate=importlib.util.module_from_spec(loader);loader.loader.exec_module(gate)
    frozen=read(ck/'test_decisions.json');target_ids={r['id']:r for r in frozen['rows']}
    assert digest(ck/'gates.pt')==frozen['source_weights'] and digest(ck/'test_features.npz')==frozen['test_features']
    pack=torch.load(ck/'gates.pt',map_location='cpu',weights_only=True)
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    outputs={}
    with torch.inference_mode():
        for split in ['source','test']:
            data=gate.load_data(ck/(split+'_features.npz'))
            xs,av=gate.inputs(data,'cpu');ids=data['ids'].tolist()
            assert len(ids)==len(set(ids))=={'source':60,'test':90}[split]
            queue=xs[1]
            mutations={how:edit_plan(queue,how) for how in ['intact','zero_values','reverse_committed']}
            raw={};parity={}
            for family,arms in gate.FAMILIES.items():
                raw[family]={}
                for label in gate.KINDS:
                    saved={}
                    for how,changed in mutations.items():
                        batch=(xs[0],changed,*xs[2:])
                        value=[]
                        for state in pack['models'][family][label]:
                            net=gate.Gate(label,pack['norm']).eval();net.load_state_dict(state)
                            value.append(net(*batch).reshape(-1,2))
                        value=torch.stack(value)
                        available=av.cpu().numpy()
                        merged=value.mean(0);e,l=gate.hard(merged,av)
                        choices=np.select([e.numpy(),l.numpy()],[arms[0],arms[1]],default='carry')
                        stored=value.numpy().astype(float)
                        if how=='intact':
                            expected=stored.copy()
                            if split=='test':
                                expected=np.array([[[target_ids[id][family][label]['per_seed'][k][j] for k in ('early','late')] for id in ids] for j in range(3)])
                                same=all(x==target_ids[id][family][label]['choice'] for id,x in zip(ids,choices))
                                error=float(np.max(np.abs(stored-expected)))
                                assert same and error<=1e-4, (family,label,error,same)
                                parity[family+'/'+label]=dict(max_seed_error=error,choices_identical=same)
                            base=stored.copy()
                        elif label in ('age','blind_signed'):
                            assert np.array_equal(stored,base), (split,family,label,how)
                        saved[how]=dict(per_seed=stored.tolist(),choices=choices.tolist())
                    raw[family][label]=saved
            rawq=queue.numpy()
            inputs={k:dict(row_ticks_changed=int(np.any((v-queue).numpy()[...,:7]!=0,axis=(-2,-1)).sum()),
                           real_available_opportunities_changed=int(np.sum(np.any((v-queue).numpy()[...,:7]!=0,axis=(-3,-2,-1))&av.numpy().flatten())))
                    for k,v in mutations.items()}
            result=dict(ids=ids,available=av.numpy().tolist(),outputs=raw,baseline_parity=parity,input_checks=inputs,
                        input_features_sha=digest(ck/(split+'_features.npz')),weight_sha=frozen['source_weights'],lock_sha=approved)
            save(dest/(split+'_decisions.json'),result);outputs[split]=result
    save(dest/'sensitivity_lock.json',dict(registered=digest(root/'analysis/plan_sensitivity_protocol.json'),gate_lock=approved,
         output_sha={s:digest(dest/(s+'_decisions.json')) for s in outputs}))


def join(root,split):
    folder=root/'analysis/sensitivity';d=read(folder/(split+'_decisions.json'))
    assert read(folder/'sensitivity_lock.json')['output_sha'][split]==digest(folder/(split+'_decisions.json'))
    rows={r['id']:r for r in read(root/f'analysis/native_{split}_cases.json')};ids=d['ids'];assert set(ids)==set(rows)
    tasks=[rows[k]['task'] for k in ids];avail=np.array(d['available'],bool)
    result={}
    for family,heads in d['outputs'].items():
        result[family]={}
        for label,arms in heads.items():
            result[family][label]={}
            ref=arms['intact'];x=np.array(ref['per_seed']).mean(0);refc=ref['choices']
            original=[rows[k]['arms'][a]['success'] for k,a in zip(ids,refc)]
            for how,pred in arms.items():
                y=np.array(pred['per_seed']).mean(0)
                changes=np.abs(y-x)
                c=pred['choices'];values=[rows[k]['arms'][a]['success'] for k,a in zip(ids,c)]
                trans=Counter(f'{a} → {b}' for a,b in zip(refc,c) if a!=b)
                impact=paired(values,original,tasks)
                result[family][label][how]=dict(mean_abs_utility=float(changes[avail].mean()),
                    p95_abs_utility=float(np.quantile(changes[avail],.95)),max_abs_utility=float(changes[avail].max()),
                    changed_choices=sum(trans.values()),changes=dict(trans),actual_vs_intact=impact)
    summary=dict(split=split,n=len(ids),comparison=result,input_checks=d['input_checks'],baseline_parity=d['baseline_parity'],
                 decisions_sha=digest(folder/(split+'_decisions.json')),scientific_scope='Frozen gate sensitivity under counterfactual model inputs, scored by the recorded alternatives at the true unmodified physical state.')
    save(folder/(split+'_scores.json'),summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['infer','source','test']);p.add_argument('--lock-sha');p.add_argument('--model-dir',type=Path);a=p.parse_args()
    if a.action=='infer':inference(a.root,a.model_dir,a.lock_sha)
    else:join(a.root,a.action)
