"""Extract display and diagnostic camera codes without writing RGB or checkpoints to the work pod."""
import io,sys
from pathlib import Path
import numpy as np
import torch
from native import Vision


def main():
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as f:ids=f['ids'];rgb=f['rgb']
    torch.set_num_threads(1);vis=Vision(Path(sys.argv[1]),Path(sys.argv[2]));rows=[vis(im) for im in rgb]
    out=io.BytesIO();np.savez_compressed(out,ids=ids,**{k:np.stack([r[k]for r in rows]) for k in rows[0]});sys.stdout.buffer.write(out.getvalue());sys.stdout.buffer.flush()


if __name__=='__main__':main()
