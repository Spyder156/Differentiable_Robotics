"""Check asymmetric time flow, incremental score parity and preserved frame dimensionality."""
import json
import time
import torch
from joint import System,Blocks,VARIANTS
from train_actor import Bank,ROOT,language,atomic,digest
from policy import H,K
from clock import decisions


@torch.inference_mode()
def run():
    root=ROOT;rows=json.loads((root/'data/design.json').read_text())['splits']['validation']
    bank=Blocks(Bank(root,rows,'dino'));lang=language(root)
    ids=torch.linspace(0,len(bank.keys)-1,32,device='cuda').long()
    original=bank.get(ids,lang);other=bank.get((ids+303)%len(bank.keys),lang)
    folder=root/'joint_parity';folder.mkdir(exist_ok=True)
    for seed in (11,22,33):
        for variant in VARIANTS:
            name=f'{variant}_{seed}';p=root/'joint'/(name+'.pt');out=folder/(name+'.json')
            while not p.with_suffix('.json').exists():time.sleep(8)
            if out.exists():continue
            r=json.loads(p.with_suffix('.json').read_text());assert digest(p)==r['weights']
            ck=torch.load(p,weights_only=True);net=System(variant).cuda().eval();net.load_state_dict(ck['weights'])
            raw,q,prev,language_vec,truth=original;t=10
            new=[]
            for a,b in zip(original[:3],other[:3]):
                v=a.clone();v[:,H-1+t+1:]=b[:,H-1+t+1:];new.append(v)
            _,score,z=net(*original)
            _,swapped,otherz=net(*new,language_vec,truth)
            with torch.autocast('cuda',dtype=torch.bfloat16):codes=net.actor.observe(z,q,prev,language_vec)
            c=codes[:,H-1:].float();stream=torch.stack([net.clock(c[:,:k+1])[:,-1] for k in range(K)],1)
            # Source and held-out physics both receive observations up to the control under consideration.
            earlier=float((score[:,:t+1]-swapped[:,:t+1]).abs().max())
            earlier_visual=float((z[:,:H+t]-otherz[:,:H+t]).abs().max())
            via_prefix=float((stream[:,6:15]-score[:,6:15]).abs().max())
            cut=torch.sum(decisions(stream,ck['threshold'])!=decisions(score,ck['threshold'])).item()
            if earlier>1e-5 or earlier_visual>1e-5 or cut:raise RuntimeError(f'Failed causal parity {name}: {earlier}, {earlier_visual}, {cut}')
            atomic(out,dict(weights=r['weights'],validation_windows=len(ids),changed_ticks_after=t,unchanged_score_max=earlier,
                  unchanged_frame_output_max=earlier_visual,full_vs_stream_score_max=via_prefix,streaming_decision_mismatches=int(cut),
                  later_score_change=float((score[:,t+1:]-swapped[:,t+1:]).abs().mean()),
                  max_later_visual_change=float((z[:,H+t:]-otherz[:,H+t:]).abs().max())))


if __name__=='__main__':run()
