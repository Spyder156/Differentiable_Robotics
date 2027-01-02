"""Source-only full ACT fitting, data identity receipts and measured budget registration."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,hashlib,json,os,time
import cv2,numpy as np,torch
from torch.nn import functional as F
from model import Policy,SIZE,D,K
R=Path(os.environ.get('ACT_STUDY_ROOT','/workspace/standard_act'))
SEED=int(os.environ.get('ACT_FIT_SEED','11'))
ARMS=('native','native_return','geometry_return')
def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(f'.{os.getpid()}.part');temp.write_text(json.dumps(d,indent=2,allow_nan=False));temp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def sd_hash(m,keys=None):
    h=hashlib.sha256()
    for n,x in sorted(m.state_dict().items()):
        if keys and not n.startswith(keys):continue
        h.update(n.encode());h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def weights(path,data):
    temp=path.with_suffix('.part');torch.save(data,temp);temp.replace(path)
class Bank:
    def __init__(self,r,only_split=None):
        self.rows={};self.parts={};self.stats=json.loads((r/'stats.json').read_text());self.pool=ThreadPoolExecutor(8)
        for x in json.loads((r/'source/episodes.json').read_text()):
            if only_split is not None and x['split']!=only_split:continue
            eid=x['id']
            with np.load(r/'data'/f'{eid}.npz') as a:self.rows[eid]=(x['task'],a['q'],a['a'],a['ix'],np.memmap(r/'data'/f'{eid}.bin',mode='r',dtype=np.uint8))
            self.parts.setdefault(x['split'],[]).append(eid)
    def sample(self,step,arm,bs,split='train',episode_ids=None):
        rng=np.random.default_rng((821279 if split=='train' else 660933)+step)
        selections=[];targets=[];q=[];ids=[];task=[];pad=[]
        frames=5 if arm=='geometry_return' else 1
        for j in range(bs):
            eid=int(rng.choice(self.parts[split])) if episode_ids is None else episode_ids[j];g,qs,a,ix,blob=self.rows[eid];t=int(rng.integers(len(qs)));hist=np.clip(t+np.arange(1-frames,1),0,None);future=t+np.arange(K)
            ids.append((eid,t));task.append(g);q.append(qs[hist]);targets.append(a[future.clip(max=len(a)-1)]);pad.append(future>=len(a))
            for k in hist:
                for c in (0,1):
                    pos=2*k+c;selections.append((blob,ix[pos],ix[pos+1]))
        def decode(z):
            blob,lo,hi=z;img=cv2.imdecode(blob[lo:hi],cv2.IMREAD_COLOR)
            assert img.shape==(SIZE,SIZE,3),img.shape
            return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        rgb=np.stack(list(self.pool.map(decode,selections))).reshape(bs,frames,2,SIZE,SIZE,3)
        values=[torch.from_numpy(np.asarray(v)).cuda() for v in (rgb,q,task,targets,pad)]
        values[2]=F.one_hot(values[2],D).float()
        return values,np.asarray(ids,dtype='<i4')
def initialized(arm,bank):
    torch.manual_seed(SEED);m=Policy(arm,'cuda').cuda()
    for n in ('qm','qs','am','astd'):getattr(m,n).copy_(torch.as_tensor(bank.stats[n],device='cuda'))
    return m
def optim(m):
    cfg=m.stock.config
    parts=[{'params':[p for k,p in m.named_parameters() if not k.startswith('vision.')],'lr':cfg.optimizer_lr},{'params':m.vision.parameters(),'lr':cfg.optimizer_lr_backbone}]
    return torch.optim.AdamW(parts,weight_decay=cfg.optimizer_weight_decay,fused=True)
def update(m,opt,x,seed):
    torch.manual_seed(seed);opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,rep=m.imitate(*x)
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);opt.step()
    return rep
def profile(bank,bs):
    rates={};stats={}
    for arm in ('native','geometry_return'):
        m=initialized(arm,bank);o=optim(m);ts=[]
        for s in range(12):
            t=time.monotonic();x,_=bank.sample(s,arm,bs);rep=update(m,o,x,901+s);torch.cuda.synchronize();ts.append(time.monotonic()-t)
        rates[arm]=float(np.median(ts[3:]));stats[arm]=dict(seconds=ts,parameters=sum(p.numel() for p in m.parameters()),peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9)
        del m,o;torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    # Six hours for imitation at measured throughput. Reserve remaining time for native branches and durable verified closeout.
    max_seconds=5.65*3600
    available=[n for n in (200,300,400,600,800,1000,1250,1500,2000,2500) if 16*n*(2*rates['native']+rates['geometry_return'])*1.12<=max_seconds]
    assert available,'even smallest profile too slow'
    N=max(available)
    dump(R/'profiles/budgets.json',dict(N=N,checkpoints=[N,4*N,16*N],batch=bs,seed=SEED,source_seconds_budget=max_seconds,rate=rates,timing=stats,registered_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),held_opened=False,source_registry=sha(R/'registry/registration.json')))
def train(bank,arm,step,bs):
    m=initialized(arm,bank);common=sd_hash(m,('stock.','vision.'));o=optim(m)
    current=R/'cursors'/f'{arm}.pt';current.parent.mkdir(exist_ok=True);start=0;gpu=wall=0.;h=bytes(32)
    if current.exists():
        c=torch.load(current,map_location='cpu',weights_only=False);m.load_state_dict(c['model'],strict=False);o.load_state_dict(c['opt']);start=c['step'];gpu=c['gpu'];wall=c['wall'];h=c['h'];del c
    # A sealed source return update may change only the trainable prior and causal clock/mixer parameters.
    rp=R/'return'/f'{arm}_{start}_delta.pt'
    if rp.exists():
        d=torch.load(rp,map_location='cpu',weights_only=True);missing,unexpected=m.load_state_dict(d,strict=False);assert not unexpected
    state=m.state_dict()
    offsets={k:(v-state[k[6:]]).clone() for k,v in state.items() if k.startswith('route_')}
    init=time.monotonic();m.train();losses=[];prev=None
    # Prepare next CPU decode concurrently with remaining device compute; no validation or native target is consumed.
    pool=ThreadPoolExecutor(1);pending=pool.submit(bank.sample,start+1,arm,bs)
    for s in range(start+1,step+1):
        st=time.monotonic();x,ids=pending.result()
        if s<step:pending=pool.submit(bank.sample,s+1,arm,bs)
        h=hashlib.sha256(h+ids.tobytes()).digest();torch.cuda.synchronize()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
        out=update(m,o,x,192611+s+100000*(SEED-11));b.record();b.synchronize();gpu+=a.elapsed_time(b)/1000;wall+=time.monotonic()-st;losses.append(out)
        if s==start+1 or s%100==0:print(arm,s,out,'training_gpu_seconds',round(gpu,2),flush=True)
        if (R/'drain').exists():step=s;break
    pool.shutdown()
    # Keep the acquired router's cumulative reward residual while following new imitation-trained motor weights.
    state=m.state_dict()
    with torch.no_grad():
        for name,offset in offsets.items():state[name].copy_(state[name[6:]]+offset)
    # Save optimizer cursor separately. Final actor checkpoint waits until measured source return step(s).
    weights(current,dict(model=m.state_dict(),opt=o.state_dict(),step=step,gpu=gpu,wall=wall,h=h))
    path=R/'models'/f'{arm}_{step}_bc.pt'
    weights(path,dict(state={k:v.cpu() for k,v in m.state_dict().items()},arm=arm,step=step,seed=SEED))
    end=losses[-min(32,len(losses)):]
    dump(path.with_suffix('.json'),dict(sha256=sha(path),common_init=common,step=step,arm=arm,batch=bs,training_openings=step*bs,images_processed=step*bs*(10 if m.geometric else 2),ordered_targets_requested=step*bs*100,source_draw_sha=h.hex(),train_gpu_seconds=gpu,train_wall_seconds=wall,source_loss_mean={k:float(np.mean([x[k] for x in end])) for k in end[0]},peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=('profile','train'));ap.add_argument('--arm',choices=ARMS);ap.add_argument('--steps',type=int);ap.add_argument('--batch',type=int,default=8);args=ap.parse_args()
    torch.set_num_threads(1);cv2.setNumThreads(0);torch.backends.cuda.matmul.allow_tf32=False
    bank=Bank(R)
    if args.command=='profile':profile(bank,args.batch)
    else:train(bank,args.arm,args.steps,args.batch)
