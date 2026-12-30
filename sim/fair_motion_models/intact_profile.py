"""Measure a full ordered proposal and free clock backward pass on genuine source controls."""
import json,time
import torch
from bank import Bank
from intact import IntactActor
from train import BACKBONE
from objective import objective


class ProfileBank:
    def __init__(self,bank,side):self.bank=bank;self.side=side
    def batch(self,idx):
        h,y=self.bank.batch(idx);f,w,q,a,text=h
        def resize(x):
            if self.side==56:return x
            b,t=x.shape[:2]
            return torch.nn.functional.interpolate(x.reshape(-1,56,56,3).permute(0,3,1,2).float(),size=(self.side,self.side),mode='bilinear',align_corners=False).permute(0,2,3,1).reshape(b,t,self.side,self.side,3).byte()
        return (resize(f),resize(w),q,a,text),y


def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');bank=Bank()
    for side in (56,112):
        torch.manual_seed(11);m=IntactActor('turn',side);m.camera.restore(BACKBONE);m.cuda().train()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-5,fused=True);b=ProfileBank(bank,side)
        rng=torch.Generator(device='cuda').manual_seed(61);torch.cuda.reset_peak_memory_stats();dt=[]
        with torch.inference_mode():
            params=sum(p.numel()for p in m.parameters());vision=sum(p.numel()for p in m.camera.parameters())
        try:
            for i in range(6):
                idx=bank.draw('train',1,rng);torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
                loss,_=objective(m,b,idx);loss.backward();opt.step();torch.cuda.synchronize();dt.append(time.perf_counter()-start)
            names=['backbone.embeddings.patch_embeddings.projection.weight','backbone.encoder.layer.0.attention.q_proj.weight','backbone.encoder.layer.11.attention.q_proj.weight','head_cls.2.weight','head_grid.weight']
            print(json.dumps(dict(side=side,params=params,vision=vision,seconds=dt,peak_gb=torch.cuda.max_memory_allocated()/1e9,grad={n:float(dict(m.camera.named_parameters())[n].grad.norm())for n in names})),flush=True)
        except torch.OutOfMemoryError:print(json.dumps(dict(side=side,oom=True)),flush=True)
        del m,opt;b=None;torch.cuda.empty_cache()

if __name__=='__main__':main()
