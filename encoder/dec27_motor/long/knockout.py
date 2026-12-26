"""Disable only the frozen hybrid's predicted displacement before sequence decoding."""
from pathlib import Path
from native import run
from model import ChunkMotor

ROOT=Path('/dev/shm/dec27_motor_long_zero')


def main():
    # Both schedules use the original mode suffixes, so the native action aggregation is unchanged.
    original=ChunkMotor.predict
    def predict_zero(self,z,q,p,h,actions=None,valid=None,zero=False):
        return original(self,z,q,p,h,actions=actions,valid=valid,zero=True)
    ChunkMotor.predict=predict_zero
    ck=ROOT/'models';ck.mkdir(exist_ok=True)
    for seed in (11,22):
        for ext in ('pt','json'):
            f=ck/f'hybrid_{seed}.{ext}'
            if not f.is_symlink():f.symlink_to(Path('/dev/shm/dec27_motor_long/models')/f.name)
    cases=[(suite,task,init) for init in (7,36) for suite in ('spatial','object') for task in (0,4)]
    run(root=ROOT,methods={'hybrid':['zero_fixed10','zero_ensemble']},cases=cases,port=18370)

if __name__=='__main__':main()
