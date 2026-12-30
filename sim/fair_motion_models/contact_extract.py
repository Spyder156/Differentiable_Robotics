"""Frame-local sensor-only extraction in bounded packets on the authorized original worker."""
import gc,hashlib,io,json,sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Dinov2Model
from model import PixelActor
from intact import IntactActor,IntactCamera
from train import BACKBONE

PUBLIC='/root/.cache/huggingface/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415'


def read_packet():
    n=int.from_bytes(sys.stdin.buffer.read(8),'little');assert 0<n<460_000_000
    blob=sys.stdin.buffer.read(n);assert len(blob)==n;return blob


def write_packet(name,blob):
    sha=hashlib.sha256(blob).hexdigest();sys.stdout.buffer.write((json.dumps(dict(name=name,bytes=len(blob),sha=sha))+'\n').encode());sys.stdout.buffer.write(blob);sys.stdout.buffer.flush();assert sys.stdin.buffer.readline().strip().decode()==sha


def numpy_bytes(**v):
    s=io.BytesIO();np.savez_compressed(s,**v);return s.getvalue()


class Encoder:
    def __init__(self,kind):
        self.kind=kind;self.side=56 if kind in ('compact','initial_compact')else 112
        self.raw=kind in ('released_dino','released_v1c');self.bases=None
        if kind=='released_dino':self.net=Dinov2Model.from_pretrained(PUBLIC,local_files_only=True).eval().cuda()
        elif kind=='released_v1c':
            self.net=IntactCamera(112);self.net.restore(BACKBONE);self.net.cuda().eval()
        elif kind=='initial_compact':
            self.net=PixelActor('fixed').camera;self.net.from_source(BACKBONE);self.net.cuda().eval()
        else:
            ck=torch.load(io.BytesIO(read_packet()),map_location='cpu',weights_only=True);m=IntactActor('fixed',112) if kind=='intact'else PixelActor('fixed')
            m.load_state_dict(ck['state']);self.net=m.camera.eval().cuda();del m,ck;gc.collect()
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[:,None,None];self.sd=torch.tensor([.229,.224,.225],device='cuda')[:,None,None]

    @torch.inference_mode()
    def parts(self,rgb):
        side=self.side;trans=np.stack([np.asarray(Image.fromarray(im).resize((side,side),Image.Resampling.BICUBIC))for im in rgb]);im=torch.from_numpy(trans).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if not self.raw:
                z=self.net(im).float();return z[:,:1],z[:,1:]
            x=(im.permute(0,3,1,2).float()/255-self.mean)/self.sd
            body=self.net if self.kind=='released_dino'else self.net.backbone
            token=body(pixel_values=x).last_hidden_state
            g=F.adaptive_avg_pool2d(token[:,1:].transpose(1,2).reshape(len(im),768,8,8),4).flatten(2).transpose(1,2)
            if self.kind=='released_dino':return token[:,:1].float(),g.float()
            return self.net.head_cls(token[:,:1]).float(),self.net.head_grid(g).float()

    @torch.inference_mode()
    def transform(self,rgb):
        parts=self.parts(rgb)
        if self.bases is not None:parts=[(p-m)@b for p,(m,b)in zip(parts,self.bases)]
        return torch.cat(parts,dim=1)

    @torch.inference_mode()
    def fit_pca(self,chunks):
        if not self.raw:return []
        total=[None,None];sums=[None,None];counts=[0,0]
        for _ in range(chunks):
            with np.load(io.BytesIO(read_packet()))as f:rgb=f['pixels']
            for i in range(0,len(rgb),24):
                for k,block in enumerate(self.parts(rgb[i:i+24])):
                    x=block.flatten(0,1).double();s=x.sum(0);g=x.T@x
                    sums[k]=s if sums[k]is None else sums[k]+s;total[k]=g if total[k]is None else total[k]+g;counts[k]+=len(x)
        roots=[];receipt=[]
        for s,g,n in zip(sums,total,counts):
            mu=s/n;e,v=torch.linalg.eigh(g/n-mu[:,None]*mu[None]);v=v[:,-32:].flip(1).float();roots.append((mu.float(),v));receipt.append(dict(samples=n,retained=float(e[-32:].sum()/e.clamp_min(0).sum())))
        self.bases=roots;return receipt


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(read_packet());sensor=Encoder(cfg['kind']);pca=sensor.fit_pca(cfg['pca_chunks']);write_packet('pca.json',json.dumps(pca).encode())
    for i in range(cfg['chunks']):
        with np.load(io.BytesIO(read_packet()))as f:rgb=f['pixels']
        feats=[];jitter=[]
        for j in range(0,len(rgb),24):
            x=rgb[j:j+24];alt=np.pad(x,((0,0),(1,0),(1,0),(0,0)),mode='edge')[:,:-1,:-1,:];a=sensor.transform(x);b=sensor.transform(alt)
            diff=(a-b).float();vals=torch.stack([diff[:,0].norm(dim=1),diff[:,1:].flatten(1).norm(dim=1)],1)
            feats.append(a.half().cpu().numpy());jitter.append(vals.cpu().numpy())
        write_packet(f'{i:04d}.npz',numpy_bytes(features=np.concatenate(feats),jitter=np.concatenate(jitter)))

if __name__=='__main__':main()
