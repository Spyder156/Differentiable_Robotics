"""Issue irreversible, source-calibrated branch commitments before native controls are stepped."""
from pathlib import Path
from multiprocessing.connection import Listener
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json,os,sys
import torch
import numpy as np
from gate import Features,Gate
class Scorer:
    def __init__(self,root):
        self.feat=Features(root);folder=root/'gates';lock=json.loads((folder/'gate_lock.json').read_text());self.rules=lock['rules'];self.models={}
        for mode in lock['modes']:
            self.models[mode]={}
            for kind in ['signed','scalar']:
                self.models[mode][kind]=[]
                for seed in [11,22,33]:
                    ck=torch.load(folder/f'{mode}_{kind}_{seed}.pt',weights_only=True,map_location='cuda')
                    model=Gate(kind).cuda();model.load_state_dict(ck['state']);model.eval();self.models[mode][kind].append((seed,model,ck['mean'],ck['std']))
    @torch.inference_mode()
    def issue(self,rgb,q,prev):
        feat=self.feat(rgb);out={}
        for mode,kinds in self.models.items():
            z=feat['raw' if mode=='proprio' else mode][1::2].astype('f').reshape(16,-1).copy()
            if mode=='proprio':z*=0
            x=torch.as_tensor(np.stack([np.c_[z,q[1::2],prev[1::2],np.full(len(z),g)] for g in [0,1]]),device='cuda',dtype=torch.float32)
            for kind,models in kinds.items():
                preds=[]
                saved={}
                for seed,net,mu,sd in models:
                    scores,plane=net((x-mu)/sd,trace=True)
                    preds.append(scores[:,-1].cpu().numpy())
                    if seed==11 and mode in ['raw','guard_prediction','guard_straight']:
                        saved['trajectory']=scores.cpu().tolist()
                        if kind=='signed':saved['plane']=plane.cpu().tolist()
                for suffix,sc in zip(['11','22','33','ensemble'],[*preds,np.mean(preds,0)]):
                    k=f'{mode}_{kind}_{suffix}';r=self.rules[k];out[k]=dict(score=sc.tolist(),utility=(sc>r['utility_threshold']).tolist(),median=(sc>r['median']).tolist(),fixed=(sc>.25).tolist())
                    if suffix=='11':out[k].update(saved)
        return out
def main(root):
    gate=Scorer(root);sock='/tmp/dec28_recovery_gate.sock'
    if os.path.exists(sock):os.unlink(sock)
    mutex=Lock()
    def serve(c):
        with c:
            while True:
                try:msg=c.recv()
                except EOFError:return
                if msg is None:return
                rgb=np.frombuffer(msg[0],np.uint8).reshape(-1,128,128,3).copy();q=np.asarray(msg[1],np.float32);a=np.asarray(msg[2],np.float32)
                with mutex:out=gate.issue(rgb,q,a)
                c.send(out)
    with Listener(sock,family='AF_UNIX') as listener,ThreadPoolExecutor(12) as pool:
        while True:pool.submit(serve,listener.accept())
if __name__=='__main__':main(Path(sys.argv[1]))
