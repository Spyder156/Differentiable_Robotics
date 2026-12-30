"""Publish stage-specific results; the closed-loop task claims live with their independent native receipts."""
import json,shutil,time
from pathlib import Path
import numpy as np
from mirror import BASE,write
from demo_summary import summarize_family

H=BASE/'reader';S=Path(__file__).parent


def build():
    H.mkdir(exist_ok=True);training=[];modes=('fixed','direct','turn','conventional','magnitude','magnitude_stop');order=[('Miniature',BASE/'models',modes[:4],(600,2400,9600)),('Fixed cutter',BASE/'curvature/models',modes[-2:],(9600,)),('Intact INERTIA',BASE/'intact/models',modes[:3],(600,2400)),('Width-64 matched 112 px',BASE/'bridge/models',modes[:3],(600,2400))]
    for fam,root,ms,budgets in order:
        for n in budgets:
            for m in ms:
                paths=[root/f'{m}_{s}_{n}.json'for s in (11,22,33)]
                if not all(p.exists()for p in paths):continue
                val=[json.loads(p.read_text())['calibration']for p in paths];training.append(dict(family=fam,mode=m,updates=n,seeds=len(val),arm=float(np.mean([x['arm_mae']for x in val])),fixed=float(np.mean([x['fixed_same_motor_mae']for x in val])),jaw=float(np.mean([x['jaw_accuracy']for x in val])),calls=float(np.mean([x['calls']for x in val]))))
    place=[];all_scores=summarize_family(modes)
    if all_scores['arms']:
        write(BASE/'demonstrations/summary.json',(json.dumps(all_scores,indent=2,allow_nan=False)+'\n').encode())
        for mode in modes:
            r=all_scores['arms'].get(f'{mode}_9600_unseen');
            if r:
                t=r['task_weighted'];d=r['own_minus_same_gaps_arm'];place.append(dict(mode=mode,tasks=r['tasks'],ticks=r['control_ticks'],own=t['own_arm'],placebo=t['same_gaps_arm'],diff=d['mean'],ci=d['task_interval'],own_rate=t['own_rate'],shuffle_rate=t['same_gaps_rate'],switches=r['expert_gripper_switches'],own_switch=t['own_switch_coverage'],shuffle_switch=t['same_gaps_switch_coverage'],best_combined=t['oracle_combined'],own_combined=t['own_combined'],shuffle_combined=t['same_gaps_combined']))
    contact=[]
    for f in sorted((BASE/'contact/encoders').glob('*/complete.json')):
        s=json.loads((f.parent/'scores.json').read_text())['readout']
        def counts(m,sp):
            d=s[m]['splits'][sp]['pair'];return f"{d['higher']}/{d['n']}"+ (f" (+{d['tied']} tied)"if d['tied']else'')
        contact.append(dict(name=f.parent.name,layout=counts('vision','newlayout'),excluded=counts('vision','newtask'),fingers=counts('fingers','newtask')))
    terminal=None;credit=BASE/'curvature_credit';receipt=credit/'model_lock.json'
    if receipt.exists():
        lock=json.loads(receipt.read_text());fits=[json.loads((credit/'models'/f'angle_{s}.json').read_text())for s in(11,22,33)];sample=fits[0]
        terminal=dict(fit=sample['fit'],validation=sample['validation'],source_discordant=sample['fit_nonconstant'],validation_discordant=sample['history'][0]['validation']['informative'],selected=[r['selected']for r in fits],unique=len(set(lock['weights'].values())),grad=sample['gradient'],trace=[dict(step=a['step'],source=a['fit']['expected'],validation=a['validation']['expected'])for a in sample['history']]);outcome=credit/'report.json'
        if outcome.exists():
            r=json.loads(outcome.read_text());terminal['heldout']={key:r['results']['angle_mean']['rate']['native'][key]for key in ('eligible','all','familiar','long') if key in r['results']['angle_mean']['rate']['native']}
    obj=dict(training=training,placement=place,contact=contact,terminal=terminal);write(H/'report_data.js',('window.FAIR_MOTION_REPORT = '+json.dumps(obj,allow_nan=False)+';\n').encode())
    if not(H/'episode_data.js').exists():write(H/'episode_data.js',b'window.FAIR_MOTION_EXAMPLES = null;\n')
    for filename in ('reader.js','reader.html','contact_view.js'):
        write(H/('index.html'if filename=='reader.html'else filename),(S/filename).read_bytes())
    return obj

if __name__=='__main__':build()
