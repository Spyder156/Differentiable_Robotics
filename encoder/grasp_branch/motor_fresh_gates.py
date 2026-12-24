"""Deploy two locked twin gates at their original thresholds on fresh motor starts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from data import read_manifest
from pixel_turn import Cohort,PixelScorer,predict,save_rows
from score import score_manifest
from twin_gate import choose


def run(root):
    fresh=root/'motor/fresh';out=fresh/'decisions';out.mkdir(exist_ok=True)
    manifest=fresh/'test.jsonl';rows=read_manifest(manifest)
    if len(rows)!=96 or any('continue_success' in r or 'replan_success' in r for r in rows):
        raise ValueError('Expected 96 blind goal rows')
    name='relation_geometry_both';dest=out/f'{name}_scores.jsonl'
    score_manifest(SimpleNamespace(model=root/'models'/f'{name}.pt',manifest=manifest,dataset=fresh,
                                   features=fresh/'tracks',out=dest,split=None,device='cuda'))
    cuts=json.loads((root/'decisions'/f'{name}_thresholds.json').read_text());cut=next(x for x in cuts if x['budget']==.5)
    save_rows(out/f'{name}_b50.jsonl',choose(read_manifest(dest),cut))
    name='pixel_geometry_joint';scorer=PixelScorer(root/'pixel_to_turn',name)
    scores=predict(scorer.models,Cohort(fresh,'test',scorer.goals));save_rows(out/f'{name}_scores.jsonl',scores)
    cut=json.loads((root/'pixel_to_turn'/f'{name}_threshold.json').read_text());save_rows(out/f'{name}_b50.jsonl',choose(scores,cut))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('identity',type=Path);run(p.parse_args().identity)
