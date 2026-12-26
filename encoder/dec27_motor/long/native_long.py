"""Test the original and fivefold trained models on fresh starts, with paired GPU and reset."""
from pathlib import Path
from native import run

ROOT=Path('/dev/shm/dec27_motor_long')
ORIGINAL=Path('/dev/shm/dec27_motor/models')


def main():
    ck=ROOT/'models';ck.mkdir(exist_ok=True)
    methods={}
    for size in ('short','long'):
        for name in ('act','destination','hybrid')+ (('destdrop',) if size=='long' else ()):
            variant=f'{size}_{name}'
            methods[variant]=[f'{variant}_fixed10']
            if name in ('act','hybrid'):methods[variant].append(f'{variant}_ensemble')
            for seed in (11,22):
                for ext in ('pt','json'):
                    sym=ck/f'{variant}_{seed}.{ext}';src=(ORIGINAL if size=='short' else ck)/f'{name}_{seed}.{ext}'
                    if not sym.is_symlink():sym.symlink_to(src)
    cases=[(suite,task,init) for init in (7,36) for suite in ('spatial','object') for task in (0,4)]
    run(root=ROOT,methods=methods,cases=cases,port=18360)


if __name__=='__main__':main()
