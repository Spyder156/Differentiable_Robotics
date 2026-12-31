"""Export only the observations at reached fork times, before anyone needs the test returns."""
import json
import time
from study import ROOT,record,digest
from release import SMALL,META,write_npz
import numpy as np

def main():
    roster=[r for r in json.loads((ROOT/'roster.json').read_text())if r['split']=='test']
    targets=[ROOT/'test/branches'/(r['id']+'_normal.npz') for r in roster]
    while not all(p.is_file() for p in targets):time.sleep(15)
    out=ROOT/'test/blind';out.mkdir(exist_ok=True,parents=True)
    arrays=[];inactive=[]
    for r,p in zip(roster,targets):
        with np.load(p)as z:
            tick=int(z['fork'])
            if tick<0:inactive.append(r['id']);continue
            arrays.append(dict(**{k:z[k]for k in SMALL},**{k:r[k]for k in META},fork=tick))
    vals={k:np.stack([a[k]for a in arrays])for k in arrays[0]};write_npz(out/'compact.npz',vals)
    record(out/'observed.json',dict(registered=len(roster),reached=len(arrays),not_reached=inactive,fields=sorted(vals),
        compact=digest(out/'compact.npz'),collection=digest(ROOT/'registration.json')),True)

if __name__=='__main__':main()
