"""Independently reproduce each sampled source window from the original GPU generator."""
import hashlib,json
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,torch
from pixels import DESIGN,location


def main():
    rows=json.loads(DESIGN.read_text())['splits']['train'];n=np.array([pq.ParquetFile(location(r)).metadata.num_rows for r in rows]);hi=np.cumsum(n);lo=np.r_[0,hi[:-1]];ok=torch.tensor(np.concatenate([np.arange(i,j-39)for i,j in zip(lo,hi)]),device='cuda');out={}
    for batch,steps in [(16,(600,2400,9600)),(2,(600,2400))]:
        for seed in (11,22,33):
            rng=torch.Generator(device='cuda').manual_seed(27101+seed);source=hashlib.sha256();all_starts=[]
            for step in range(1,max(steps)+1):
                draw=ok[torch.randint(len(ok),(batch,),device='cuda',generator=rng)].cpu().numpy();source.update(draw.tobytes());all_starts.extend(draw.tolist())
                if step not in steps:continue
                starts=np.asarray(all_starts);ep=np.searchsorted(hi,starts,side='right');left=np.maximum(starts-11,lo[ep]);right=starts+40
                diff=np.zeros(hi[-1]+1,int);np.add.at(diff,left,1);np.add.at(diff,right,-1);counts=np.cumsum(diff)[:-1]
                # Mini-batch observations include repeat-padded historical frames at the start of an episode.
                out[f'b{batch}_s{seed}_{step}']=dict(schedule_sha256=source.hexdigest(),unique_demonstrations=len(np.unique(ep)),eligible_demonstrations=len(rows),unique_source_control_frames=int((counts>0).sum()),eligible_source_control_frames=int(hi[-1]),total_decoded_exposure_pair_frames=step*batch*51,unique_source_starts=len(set(starts.tolist())),sampled_windows=len(starts),tasks=len({rows[i]['task']for i in ep}),mean_exposures_used=float(counts.mean()))
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
