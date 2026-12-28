"""Deploy all four learned controllers and the matched-duration timing intervention."""
import sys
import time
from pathlib import Path

import torch

from long_design import FOLDS,register
from native_renewal import main as deploy


if __name__=="__main__":
    root=Path(sys.argv[1]);register(root)
    torch.cuda.set_per_process_memory_fraction(.13)
    for name in ("reference",*FOLDS):
        p=root/name
        while not (p/"strong_models/stock_11.json").is_file():time.sleep(10)
        deploy(p,4,"strong",port=22840)
    (root/"native.complete").write_text("Two folds and original unexposed reference completed\n")

