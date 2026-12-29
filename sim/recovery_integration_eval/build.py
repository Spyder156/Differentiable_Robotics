"""Build a local-first reader with native camera strips and reproducible numeric evidence."""
import argparse
import json
from pathlib import Path
import shutil
from common import read


def run(out):
    here=Path(__file__).resolve().parent
    dest=out/'reader';evidence=dest/'evidence';evidence.mkdir(exist_ok=True,parents=True)
    for name in ('historical','foundation','protocol'):
        shutil.copyfile(out/'analysis'/(name+'.json'),evidence/(name+'.json'))
    reduced=read(out/'analysis/historical_cases.json')
    for r in reduced:
        for a in r['arms'].values():
            a['film'].pop('grip',None)
    prospective=out/'analysis/prospective.json'
    dataset=dict(cases=reduced,foundation_films=read(out/'analysis/foundation_films.json'),historical=read(out/'analysis/historical.json'),foundation=read(out/'analysis/foundation.json'),
                 fresh=read(prospective) if prospective.exists() else None)
    tmp=dest/'data.partial';tmp.write_text('window.RECOVERY='+json.dumps(dataset,separators=(',',':'),allow_nan=False).replace('</','<\\/')+';\n');tmp.replace(dest/'data.js')
    for src,name in [('reader.html','index.html'),('reader.js','app.js')]:shutil.copyfile(here/src,dest/name)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
