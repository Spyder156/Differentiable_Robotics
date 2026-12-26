"""Source-only INERTIA pixel-to-payoff continuation on standalone individual requests."""
import copy,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fork_features import ROOT,CHECK,ID,NATIVE,paths,shift,pixels,sha,Features,PROJ
from fork_fit import ledger,analyze,credit
import goal_query
OUT=ROOT/'pixel'


def feats(vision,h,proj):
    with torch.autocast('cuda',dtype=torch.bfloat16):h=vision.backbone.layernorm(vision.backbone.encoder.layer[-1](h));grid=F.adaptive_avg_pool2d(h[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1);v=vision.grid(grid).float()
    return ((v.reshape(-1,16,128)-proj['mu3'])@proj['basis3']).reshape(-1,16,512)
class Halt(Exception):pass


def main():
    OUT.mkdir(exist_ok=True);assert (ROOT/'lock.json').exists();pp=paths()
    vision=Features(CHECK).cuda().eval().requires_grad_(False)
    source=vision.backbone.encoder.layer[-1];norm=vision.backbone.layernorm;grid=vision.grid
    with np.load(PROJ) as f:proj={k:torch.tensor(v,device='cuda') for k,v in f.items()}
    spec=dict(source_standalone=sha(ROOT/'lock.json'),design=sha(ROOT/'design.json'),code=sha(Path(__file__)),seed=11,steps=48,batch_individual=4,learning_rate_reader=.00015,learning_rate_visual=.000002,
        objective='Individual native terminal benefit MSE. Same minibatches/reader starting weights, frozen versus adapted INERTIA last full transformer block + final LayerNorm and grid projection; unused CLS head frozen. Select fixed 48th step. No goal pairing or contrastive loss.')
    (OUT/'design.json').write_text(json.dumps(spec))
    def load_hidden(group,perturb):
        cache=[]
        for p in group:
            with np.load(p) as f:rgb=f['rgb'];q=f['proprio'][1::2];a=f['prev_action'][1::2]
            if perturb=='jitter':rgb,_=shift(rgb,p.stem)
            xx=pixels(rgb[1::2]);buf=[]
            def cap(_,args):buf.append(args[0].detach().half().cpu());raise Halt
            hook=vision.backbone.encoder.layer[-1].register_forward_pre_hook(cap)
            try:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for im in xx.split(8):
                        try:vision.backbone(pixel_values=im)
                        except Halt:pass
            finally:hook.remove()
            cache.append((torch.cat(buf),torch.tensor(np.c_[q,a],dtype=torch.float32,device='cuda')))
        return cache
    cache=load_hidden(pp['train'],'clean');ids=[p.stem+'_'+color for p in pp['train'] for color in ['white','red']]
    y=torch.tensor(np.diff(credit.labels(ids),axis=1)[:,0].copy(),dtype=torch.float32,device='cuda')
    def inputs(reader,src,ix):
        h=torch.cat([src[i//2][0] for i in ix],0).cuda().float()
        cells=torch.cat([feats(vision,block,proj) for block in h.split(16)])
        measured=torch.stack([src[i//2][1] for i in ix]);goal=measured.new_tensor([i%2 for i in ix])[:,None,None].expand(-1,16,-1)
        x=torch.cat([cells,measured,goal],-1);return credit.action_score(reader,(x-reader.mu)/reader.sd)
    frozen={};models={}
    for mode in ['query_geometry','query_scalar']:
        base=torch.load(ROOT/'models'/f'inertia_{mode}_11.pt',weights_only=True)
        for variant in ['frozen','adapted']:
            reader=goal_query.Reader(528,mode).cuda();reader.load_state_dict(base['model']);reader.mu=base['mu'];reader.sd=base['sd']
            layer,ln,g=[copy.deepcopy(p).requires_grad_(variant=='adapted') for p in (source,norm,grid)]
            vision.backbone.encoder.layer[-1]=layer;vision.backbone.layernorm=ln;vision.grid=g
            visual=list(layer.parameters())+list(ln.parameters())+list(g.parameters())
            opt=torch.optim.AdamW([dict(params=reader.parameters(),lr=.00015)]+([dict(params=visual,lr=.000002)] if variant=='adapted' else []),weight_decay=.01)
            rng=np.random.default_rng(983512);grad=[]
            for step in range(48):
                ix=rng.integers(len(ids),size=4);prediction=inputs(reader,cache,ix)
                loss=F.mse_loss(prediction,y[ix]);opt.zero_grad(set_to_none=True);loss.backward()
                if variant=='adapted':grad.append(float(layer.attention.q_proj.weight.grad.norm()))
                torch.nn.utils.clip_grad_norm_(list(reader.parameters())+visual,1.);opt.step()
            name=mode+'_'+variant
            asset=dict(reader=reader.state_dict(),mu=reader.mu,sd=reader.sd)
            if variant=='adapted':asset.update(layer=layer.state_dict(),ln=ln.state_dict(),grid=g.state_dict())
            fp=OUT/(name+'.pt');torch.save(asset,fp);frozen[name]=dict(sha=sha(fp),gradient_min=min(grad) if grad else None,visual_params=sum(p.numel() for p in visual) if grad else 0)
            models[name]=(reader.eval(),layer,ln,g);print('sealed pixel payoff',name,flush=True)
    (OUT/'lock.json').write_text(json.dumps(frozen));del cache
    cal={};arms={}
    for group,perturb in [('val','clean'),('test','clean'),('test','jitter')]:
        data=load_hidden(pp[group],perturb)
        ids=[p.stem+'_'+color for p in pp[group] for color in ['white','red']]
        for name,(reader,layer,ln,g) in models.items():
            vision.backbone.encoder.layer[-1]=layer;vision.backbone.layernorm=ln;vision.grid=g
            with torch.no_grad():sc=torch.cat([inputs(reader,data,np.arange(j,min(j+4,len(ids)))) for j in range(0,len(ids),4)]).cpu().numpy()
            if group=='val':cal[name]=sc
            else:arms[name+'_'+perturb]=ledger(sc,cal[name],ids)
        del data
    doc=dict(ids=ids,arms=arms);(OUT/'issued.json').write_text(json.dumps(doc));(OUT/'results.json').write_text(json.dumps(analyze(doc)));print('complete pixel payoff',flush=True)
if __name__=='__main__':torch.set_num_threads(2);main()

