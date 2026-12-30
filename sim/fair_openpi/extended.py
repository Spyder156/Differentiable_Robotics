"""Continue all five treatments without changing optimizer state, sampler or source exposure."""
from hashlib import sha256

from bank import Bank,ROOT
from mini import MODES
from train import fit

if __name__=="__main__":
    assert (ROOT/"fit.complete").exists()
    bank=Bank()
    for seed in (11,22,33):
        for mode in MODES:
            fit(bank,seed,mode,(9600,19200,38400),verify_previous=True)
    digest=sha256((ROOT/"extended_protocol.json").read_bytes()).hexdigest()
    (ROOT/"extended_fit.complete").write_text(digest+"\n")

