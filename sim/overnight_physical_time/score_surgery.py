"""Evaluate the prespecified single-component clock surgery against its unchanged historical motor."""
from pathlib import Path
import json,sys
import numpy as np
from audit_time import write
from score_time import paired,read

def main(root):
    variants={'original':('native','legacy_turn_{}_turn'),'original_duration':('native','legacy_turn_{}_duration_draw'),
              'surgery':('clock_only/native','turn_{}_turn'),'surgery_duration':('clock_only/native','turn_{}_duration_draw')}
    rows={};out={};rates={}
    for key,(base,stem) in variants.items():
        rows[key]={}
        for s in (11,22,33):
            group={x.stem:read(x) for x in (root/base/stem.format(s)).glob('*.npz')};assert len(group)==80
            rows[key][s]=group
        rates[key]={'goals':sum(v['goal'] for g in rows[key].values() for v in g.values()),'n':240,'applied_commands':sum(v['actions'] for g in rows[key].values() for v in g.values()),'planner_calls':sum(v['calls'] for g in rows[key].values() for v in g.values())}
    checks={}
    for need,left,right in [('surgery_vs_original','surgery','original'),('surgery_vs_own_duration','surgery','surgery_duration'),
                            ('original_vs_own_duration','original','original_duration'),('draws_at_same_motor','surgery_duration','original_duration')]:
        out[need]={};cmp=[]
        for split in ('all','familiar','withheld'):
            vals=[];sens=[];full=[];held=[]
            for s in (11,22,33):
                for k,v in rows[left][s].items():
                    w=rows[right][s][k]
                    if split!='all' and (v['suite']=='10')!=(split=='withheld'):continue
                    xy=(v['task'],s,v['goal'],w['goal']);vals.append(xy);held.append((v['task'],s,v['held'],w['held']))
                    match=np.equal(v['start'],w['start'])
                    if split=='all':cmp.append(match)
                    if match[1:].all():sens.append(xy)
                    if match.all():full.append(xy)
            out[need][split]=dict(goal=paired(vals),held=paired(held),same_sensory=paired(sens) if len(sens)!=len(vals) else {'same_as':'goal','n':len(vals)},same_all=paired(full) if len(full)!=len(vals) else {'same_as':'goal','n':len(vals)})
        checks[need]=np.sum(cmp,axis=0).tolist()
    calibrate={str(s):json.loads((root/f'clock_only/locks/turn_{s}.json').read_text()) for s in (11,22,33)}
    dst=root/'clock_only/summary.json';write(dst,dict(contrasts=out,rates=rates,paired_start_components=checks,calibration=calibrate,native_paths=480,
                                                      intervention='Only the input path to the old clock has the ordinal table removed. The same original motor and decoder remain. Threshold, draw protocol, and two calls per complete block remain fixed. Source plan equality tested on all 842 validation windows for each seed. Duration draws were recalibrated from each respective clock on source only. All 80 native scene starts retained for each seed.'))
if __name__=='__main__':main(Path(sys.argv[1]))
