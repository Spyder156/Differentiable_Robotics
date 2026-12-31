"""Complete the actual three-strength baseline menu without modifying the fitted gates."""
from concurrent.futures import ThreadPoolExecutor
import json
from consequence import DEST,OUT,ROOT,Encoded,Sim,run,roster,CarePolicy

def main():
    norm=json.loads((OUT/'delta.json').read_text());enc=Encoded(json.loads((ROOT/'normalization.json').read_text()))
    envs=[Sim(31020+i,venv='/opt/aktok_recovery_sim/venv/bin/python',server=str(ROOT/'sim_server.py'),log=str(DEST/f'half_engine{i}.log')) for i in range(4)]
    try:
        with ThreadPoolExecutor(4) as pool:
            for split in ('test','repeat'):
                for seed in (11,22,33):
                    pair=[CarePolicy(seed,k) for k in ('stock','sensory')]
                    rows=[c for c in roster(split) if not (DEST/split/str(seed)/f'{c["id"]}_0.5.npz').exists()]
                    for j in range(0,len(rows),4):run(envs,pool,pair,enc,norm,rows[j:j+4],split,'0.5',seed,{})
                    del pair
    finally:
        for env in envs:env.close()
    (DEST/'dose.complete').touch()
if __name__=='__main__':main()
