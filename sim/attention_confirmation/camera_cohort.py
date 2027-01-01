"""Grade the completed, prespecified eighty-start camera factorial independently."""
import json
from score import CAMERA,ROOT,SOURCE,read,summary

def main():
    rows=[];modes=('stock',*CAMERA)
    for layout in (6,48):
        for suite in ('spatial','object','goal','10'):
            for task in range(10):
                key=f'{suite}_{task}_{layout}';arms={}
                for mode in modes:
                    p=ROOT/'native'/f'{key}_{mode}.npz'
                    if not p.exists():
                        alias=json.loads(p.with_suffix('.alias').read_text())
                        assert alias['source']==f'{key}_stock.npz'
                        p=ROOT/'native'/alias['source']
                    arms[mode]=read(p)
                assert all(a['initial']==arms['stock']['initial'] for a in arms.values())
                rows.append(dict(key=key,suite=suite,seen=arms['stock']['task'] in SOURCE,arms=arms))
    comparisons=[('camera_inertia_history','camera_dino_history'),('camera_inertia_current','camera_dino_current'),
                 ('camera_inertia_history','camera_inertia_current'),('camera_dino_history','camera_dino_current'),
                 ('camera_inertia_history','stock')]
    scores=summary(rows,modes,comparisons);out=ROOT/'camera_native_cohort.json'
    tmp=out.with_suffix('.part');tmp.write_text(json.dumps(scores,allow_nan=False,indent=2));tmp.replace(out)

if __name__=='__main__':main()
