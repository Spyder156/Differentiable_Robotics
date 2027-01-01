"""Register independent layouts for the physically applied-command input restriction."""
import hashlib
import json
from native_roster import H, cases


def main():
    roster = [c for c in cases((8,32)) if c['task'] in (0,4)]
    variants = [
        dict(tag=f'prior_{mode}_{seed}_1800', study='no_prior', condition=mode, seed=seed,
             kind='intention', schedule='fixed', budget=1800, cases=[c['id'] for c in roster])
        for seed in (11,22,33) for mode in ('normal','removed')
    ]
    packet = dict(cases=roster,variants=variants,expected=96,
        protocol='Two additional placements 8 and 32 for task IDs 0 and 4 of each of four suites. Neither layout is in this study’s source return or primary nominal roster. Prior historical use by other studies is possible. Three paired independently continued seed models retain both RGB views and current q8. Both receive their own actually applied prior7 at the API. The removed variant zeroes those inputs before the observer in training and deployment. Fixed10 renewal, ordered 20-command horizon, same initialization per seed and matched 1800 training updates. All six checkpoints seal before the first new evaluation.',
        endpoints='Whole official BDDL goal over all 16 starts per seed, actual controls and queries, named bilateral acquisition and held lift; uncertainty clusters instructions and training seeds.')
    root=H/'native/no_prior'
    root.mkdir(parents=True,exist_ok=True)
    dest=root/'roster.json'
    data=(json.dumps(packet,indent=2,sort_keys=True)+'\n').encode()
    if dest.exists():
        assert dest.read_bytes()==data
    else:
        dest.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(),len(roster),len(variants))

if __name__=='__main__':
    main()
