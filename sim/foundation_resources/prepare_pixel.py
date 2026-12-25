"""Seal the prospective five-arm physical pixel-mixer panel and its frozen motor."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

MODES=['geometry','direct','frozen_geometry','frozen_direct','fixed8']
ROOT=Path(__file__).resolve().parents[2]
REFERENCE='ca7ee4f218d656f556f127c0043d4412383bb86922954d0a56292641d19d95cc'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_or_write(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f'Frozen input changed: {path}')
    else:
        path.write_bytes(data)


def register(out,reference):
    code=out/'code';code.mkdir(parents=True,exist_ok=True)
    original=ROOT/'encoder/foundation_clock/native.py'
    if digest(original)!=REFERENCE:
        raise ValueError('Reference π0.5 native runner changed')
    needle='                        cut,score=clock.tick(t,z,obs[\'state\'],prev);scores.append(score)'
    source=original.read_text()
    if source.count(needle)!=1:
        raise ValueError('Missing causal gate operation')
    hooked=source.replace(needle,"                        clock.observe_image(obs['img'])\n"+needle)
    verify_or_write(code/'motor_runner.py', hooked.encode())
    for name,path in [
        ('native.py',ROOT/'sim/foundation_resources/pixel_native.py'),
        ('pixel_clock_model.py',ROOT/'encoder/pixel_clock/pixel_clock_model.py'),
        ('README.md',ROOT/'encoder/pixel_clock/DESIGN.md')]:
        verify_or_write(code/name,path.read_bytes())
    parent=json.loads((reference/'protocol.json').read_text())
    cases=[r for r in parent['native_panel'] if r['init']==14]
    if {(r['suite'],r['task'],r['init']) for r in cases}!={('10',i,14) for i in range(10)}:
        raise ValueError('Expected all ten physical tasks at the common original start')
    spec=dict(modes=MODES,native_panel=cases,noise=parent['noise'],motor=parent['motor'],
        query_offsets=parent['query_offsets'],stage='Prospective physical study after original source-trained timing experiments; source training level 8x, seed 11, chosen before native outcomes.',
        conditions='Camera convolutional features receive or block the downstream cost gradient. Geometry and direct scalar independently act on the causal mixed history. Frozen public π0.5 provides all applied commands.',
        pairing='Fresh native task reset on every arm, matching full simulation and both camera/proprioceptive fingerprints, common query-ordinal noise. Exactly two queries per complete 16 controls; second at offsets 6 through 10 inclusive.',
        endpoints='Native goal success, calls, controls, individual dates. Report paired learned-vs-frozen within head, geometry-vs-direct within gradient condition, geometry-vs-fixed8. All ten same task/start primary results, exploratory scale and limited uncertainty.',
        original_runner_sha256=REFERENCE,reference_protocol=digest(reference/'protocol.json'),
        reference_fixed8={f't{i:02d}_i14':digest(reference/'native'/f't{i:02d}_i14_fixed8.npz') for i in range(10)},
        code={p.name:digest(p) for p in sorted(code.iterdir()) if p.is_file()})
    verify_or_write(out/'protocol.json',json.dumps(spec,sort_keys=True).encode())
    when=out/'registration_utc.txt'
    if not when.exists():when.write_text(datetime.now(timezone.utc).isoformat()+'\n')


def finish(out,fitted):
    source=fitted/'models/L8'
    metadata=json.loads((source/'native_lock.json').read_text())
    if metadata['model_code']!=digest(out/'code/pixel_clock_model.py'):
        raise ValueError('Trained image module differs from prospective native implementation')
    dest=out/'models/L8';dest.mkdir(parents=True,exist_ok=True)
    for mode in MODES[:-1]:
        name=mode+'_s11.pt'
        if digest(source/name)!=metadata['weights'][mode]:
            raise ValueError('Invalid selected checkpoint '+mode)
        verify_or_write(dest/name,(source/name).read_bytes())
    verify_or_write(dest/'native_lock.json',(source/'native_lock.json').read_bytes())
    heads=out/'heads';heads.mkdir(exist_ok=True)
    verify_or_write(heads/'lock.json',(source/'native_lock.json').read_bytes())
    verify_or_write(out/'ready',json.dumps({'models':digest(dest/'native_lock.json'),'protocol':digest(out/'protocol.json')}).encode())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['register','finish'])
    p.add_argument('root',type=Path)
    p.add_argument('reference_or_fit',type=Path)
    a=p.parse_args()
    if a.stage=='register':register(a.root,a.reference_or_fit)
    else:finish(a.root,a.reference_or_fit)


if __name__=='__main__':
    main()
