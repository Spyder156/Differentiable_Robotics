"""Fit on only the source half of each fold; full-size camera is frozen at all times."""
import hashlib,json,sys,time
from pathlib import Path
import torch
from data import Bank
from fit_joint import eligible
from fit_time import term,validate
from paths import PhysicalActor
from design import MODES,SEEDS,STEPS,SELECT,BATCH,sha,write

def main(root):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    for seed in SEEDS:
        for fold in range(2):
            folder=root/f'fold{fold}';spec=json.loads((folder/'protocol.json').read_text());bank=Bank(folder,('train','validation'))
            tr=eligible(bank,'train');va=eligible(bank,'validation')[::19]
            assert set(bank.fields['task'].unique().tolist())==set(spec['source_ids'])
            for mode in MODES:
                name=f'{mode}_{seed}';pt=folder/'models'/(name+'.pt');receipt=folder/'locks'/(name+'.json')
                pt.parent.mkdir(exist_ok=True);receipt.parent.mkdir(exist_ok=True)
                if receipt.exists():
                    assert sha(pt)==json.loads(receipt.read_text())['weight'];continue
                torch.manual_seed(seed);net=PhysicalActor(mode).cuda();bank.normalize(net)
                opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.01,fused=True)
                rng=torch.Generator(device='cuda').manual_seed(seed);history=[];best=float('inf');schedule=hashlib.sha256();start=time.monotonic()
                for i in range(1,STEPS+1):
                    net.train();t=tr[torch.randint(len(tr),(BATCH,),device='cuda',generator=rng)];schedule.update(t.cpu().numpy().tobytes())
                    for g in opt.param_groups:g['lr']=.00032*min(1,i/180)*(1-.72*i/STEPS)
                    loss,*_=term(net,bank,t);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
                    if i in SELECT:
                        row=validate(net,bank,va);row['step']=i;history.append(row)
                        if row['loss']<best:
                            best=row['loss'];tmp=pt.with_suffix('.part');torch.save(dict(state=net.state_dict(),variant=mode,seed=seed,selected=row),tmp);tmp.replace(pt)
                        print('fit',fold,mode,seed,i,round(time.monotonic()-start,1),flush=True)
                out=dict(weight=sha(pt),protocol=sha(folder/'protocol.json'),batch_schedule=schedule.hexdigest(),history=history,
                         seed=seed,mode=mode,steps=STEPS,examples=STEPS*BATCH,seconds=time.monotonic()-start,
                         training_frames=bank.ranges['train'][1],training_episodes=len(bank.episodes['train']),source_ids=spec['source_ids'])
                write(receipt,out,True)
            del bank
    (root/'fit.complete').write_text('All twelve source-only fits sealed.\n')
if __name__=='__main__':main(Path(sys.argv[1]))
