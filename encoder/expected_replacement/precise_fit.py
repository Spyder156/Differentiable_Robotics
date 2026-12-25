"""Run the sealed fitting source in full precision on tensor-core GPUs."""
import argparse
from pathlib import Path
import torch
from fit import train


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path);args=cli.parse_args()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    train(args.root)

