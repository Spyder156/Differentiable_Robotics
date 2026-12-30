"""Train and deploy two matched interventions in the ordered sensory predictor."""
from functools import partial
from pathlib import Path
import sys

import torch

from anticipation import AnticipatingExpert
import native
from train_anticipation import AllPhases,fit

ROOT=Path("/workspace/fair_anticipation_controls")
OPTIONS={"no_sensor_loss":(0.,True),"no_action_input":(.4,False)}


def train():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    bank=AllPhases(Path("/workspace/fair_anticipation"),"cuda")
    for seed in (11,22,33):
        for name,(weight,condition) in OPTIONS.items():
            for mode in ("fixed","direct","turn"):
                fit(bank,seed,mode,root=ROOT/name,sensor_weight=weight,condition_actions=condition)
    (ROOT/"fit.complete").touch()


def deploy(lane):
    for seed in (11,22,33):
        for name,(_,condition) in OPTIONS.items():
            native.ROOT=ROOT/name
            model=partial(AnticipatingExpert,condition_actions=condition)
            native.run(lane,4,9600,seed,"nominal_live",model,29430)


if __name__=="__main__":
    if sys.argv[1]=="train":train()
    else:deploy(int(sys.argv[1]))

