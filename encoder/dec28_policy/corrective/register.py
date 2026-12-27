import hashlib,json
from pathlib import Path
import numpy as np

H=Path('/media/raghav/HardDrive1/ActionTokenisation')
R=H/'dec28_policy';OUT=R/'corrective';OUT.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write():
    catalog=H/'full_chunks_dec25/full_transfer';doc=json.loads((catalog/'protocol.json').read_text())
    seen={r['task'] for r in json.loads((R/'transfer/protocol.json').read_text())['instructions']}
    rows=[next(dict(q,clip_index=i,init=init) for i,q in enumerate(doc['instructions']) if q['scene'].startswith(room) and q['task'] not in seen) for room,init in [('KITCHEN',20),('LIVING_ROOM',47)]]
    lang=OUT/'new_language.npz'
    if not lang.exists():
        with np.load(catalog/'new_language.npz') as f:
            ix=[r['clip_index'] for r in rows]
            assert list(f['sentences'][ix])==[r['instruction'] for r in rows]
            np.savez_compressed(lang,tokens=f['tokens'][ix],mask=f['mask'][ix])
    cases=[(s,t,i) for s in ('spatial','object','goal') for t in (2,9) for i in (20,47)]+[('10',4,20),('10',9,47)]+[('90',r['task'],r['init']) for r in rows]
    sources={str(p.relative_to(R)):sha(p) for p in sorted((R/'reward/source').glob('*/*.npz'))}
    assert len(sources)==192
    spec=dict(cases=cases,new_instructions=rows,new_language=sha(lang),source=sources,
              parent={str(s):sha(R/'joint'/f'joint_{s}.pt') for s in (11,22)},data={n:sha(R/'data'/n) for n in ('projections.npz','text_clip.npz')},
              seeds=[11,22],arms=['open','fresh','innovation','direct','zero'],train_init=[1,4,16],validation_init=[32],
              native_count=320,protocol=sha(Path(__file__).with_name('PROTOCOL.md')))
    dest=OUT/'registration.json';body=json.dumps(spec,indent=2)
    if dest.exists() and dest.read_text()!=body:raise ValueError('Registration changed')
    dest.write_text(body)
    print(sha(dest),cases[-2:])
if __name__=='__main__':write()
