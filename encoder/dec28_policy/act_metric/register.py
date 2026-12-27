import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation')
parents=ROOT/'dec28_policy';out=ROOT/'dec28_clock/act_metric';out.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    cases=[]
    for suite in ('spatial','object','goal','10'):
        for task in range(10):
            b=hashlib.sha256(f'act-scale-v1/{suite}/{task}'.encode()).digest()
            cases.append(dict(suite=suite,task=task,init=(5,12,24,28,37,42,46)[int.from_bytes(b[:4],'big')%7]))
    arms=['prior','fixed','white','original','permuted'];seeds=[11,22]
    files={n:sha(parents/n) for n in ['models/predictive_11.pt','models/predictive_22.pt','encoders/predictive.pt','data/projections.npz','data/text_clip.npz','data/design.json']}
    v=dict(cases=cases,arms=arms,seeds=seeds,native=400,training_updates=3000,batch=24,temperature=.025,permutation=7853,
           inputs=files,protocol=sha(Path(__file__).with_name('PROTOCOL.md')),comparison=sha(ROOT/'dec28_clock/metric_replication/protocol.json'))
    p=out/'protocol.json';body=json.dumps(v,indent=2)
    if p.exists() and p.read_text()!=body:raise ValueError('Registration changed')
    p.write_text(body);print(sha(p))
if __name__=='__main__':main()
