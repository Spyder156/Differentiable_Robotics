"""Export the actual paired native wins/losses for each individual task and training seed."""
import csv
from pathlib import Path
import json


def export(analysis,report,plan):
    archive=analysis.parent
    groups=report['groups']
    sources=plan.get('source_cohorts')
    native=archive/('native/val' if report.get('namespace')=='val' else 'native/test')
    if not native.is_dir():return
    data_sources={}
    if sources:
        for rel,info in sources.items():
            for row in (archive/rel).read_text().splitlines():
                key=json.loads(row)
                data_sources[(str(key['suite']),key['task'],key['init'])]=info['deployments']
    rows={}
    result=[]
    for suite in ('spatial','object','goal','10'):
        part=groups.get(suite)
        if not part:continue
        tasks=sorted(int(x.split('/')[-1]) for x in next(iter(part['arms'].values()))['by_task'])
        for task in tasks:
            for seed in part['trained_seeds']:
                for compare,(first,second) in plan['comparisons'].items():
                    n=win=lose=tie=0
                    hits={0:0,1:0}
                    for init in part['starts']:
                        key=(suite,task,init);arms=data_sources.get(key,plan['arms']);pair=[]
                        for j,label in enumerate([first,second]):
                            options=arms[label];selected=options[str(seed)] if str(seed) in options else next(iter(options.values()))
                            tag=(selected,*key)
                            if tag not in rows:
                                path=native/selected/'rows'/f'{suite}_t{task:02d}_i{init:02d}.json'
                                if not path.is_file():return
                                rows[tag]=json.loads(path.read_text())
                            pair.append(rows[tag])
                            hits[j]+=int(pair[-1]['success'])
                        if pair[0]['gpu_uuid']!=pair[1]['gpu_uuid'] or pair[0]['start_digest']!=pair[1]['start_digest']:
                            raise ValueError('Native pair differs from registered physical start')
                        delta=pair[0]['success']-pair[1]['success'];n+=1;win+=delta>0;lose+=delta<0;tie+=delta==0
                    result.append([suite,task,pair[0]['instruction'],seed,compare,first,second,n,hits[0],hits[1],win,lose,tie,(win-lose)/n])
    return result


def write_table(analysis,folder):
    summary=folder/'outcomes.json';plan=folder/'comparison.json';dst=folder/'paired-task-seed.csv'
    if not summary.is_file() or not plan.is_file():return
    if dst.is_file() and dst.stat().st_mtime>=max(summary.stat().st_mtime,plan.stat().st_mtime):return
    rep=json.loads(summary.read_text());rep['namespace']='val' if folder.name=='pixel_validation' else 'test'
    result=export(analysis,rep,json.loads(plan.read_text()))
    if result is None:return
    tmp=dst.with_suffix('.part')
    with tmp.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['suite','task','instruction','trained_seed','contrast','left','right','matched_starts','left_successes','right_successes','paired_wins','paired_losses','paired_ties','success_difference'])
        writer.writerows(result)
    tmp.replace(dst)
