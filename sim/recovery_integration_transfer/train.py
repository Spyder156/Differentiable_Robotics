"""Use the registered full-dimensional timing heads and their identical training schedule."""
import argparse
from pathlib import Path
import gate

def run(path,stage):
    gate.KINDS=("signed","direct")
    gate.FAMILIES={"reference_retry":("early_retry","late_retry")}
    getattr(gate,stage)(path)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("stage",choices=["fit","predict"])
    a=parser.parse_args();run(a.path,a.stage)
