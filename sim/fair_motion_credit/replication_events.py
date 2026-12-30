"""Read actual contact, ever-held and first-lift evidence in both directions of every discordant goal."""
import json
import numpy as np
from protocol import ROOT,digest,record


def observed(z):
    names=z['objects'].astype(str).tolist();indices=z['terminals'].astype(int)
    if not len(indices):return dict(entities=[],first_contact=None,first_bilateral=None,first_held25mm=None)
    grasp=z['grasp'][:,indices]
    def first(x):
        where=np.flatnonzero(x.any(axis=1))
        return int(where[0])if len(where)else None
    return dict(entities=[names[i]for i in indices],first_contact=first(z['finger'][:,indices]),
                first_bilateral=first(grasp),first_held25mm=first(grasp & (z['rise'][:,indices]>.025)))


def run(root=ROOT):
    r=root/'mature_replication';p=r/'verified.json'
    if not p.is_file():return {}
    summary=json.loads((r/'summary.json').read_text())
    if summary['swap_wave']!=5:return {}
    audits=json.loads((r/'prefix.json').read_text())['true_turn_vs_reciprocal_turn']
    rows=[]
    for case,pre in sorted(audits.items()):
        if len(set(pre['goals']))<2:continue
        with np.load(r/'native/true_turn'/(case+'.npz'))as a,np.load(r/'swap/reciprocal_turn'/(case+'.npz'))as b:
            left,right=observed(a),observed(b)
            assert left['entities']==right['entities']
            rows.append(dict(case=case,instruction=str(a['task_name']),goals=pre['goals'],first_different_query=pre['tick'],
                    both_sensors_and_command_prefix_exact=pre['exact'],live=left,reciprocal=right))
    stats={}
    for name,group in [('live_gains',[r for r in rows if r['goals'][0]]),('live_losses',[r for r in rows if r['goals'][1]])]:
        win='live' if name=='live_gains'else'reciprocal';fail='reciprocal'if name=='live_gains'else'live'
        supported=[x for x in group if x[win]['entities']]
        lift=[x for x in supported if x[win]['first_held25mm'] is not None and x[fail]['first_held25mm'] is None]
        stats[name]=dict(n=len(group),graspable_evidence=len(supported),winner_exclusive_bilateral_lift=len(lift),
                 first_sorted_example=next((x['case']for x in lift),None))
    out=dict(source=digest(p),rows=rows,groups=stats,
        interpretation='Descriptive events across all discordant whole-task outcomes, unconditioned for primary grading. A lift requires simultaneous native bilateral grasp of a listed free goal entity and >25mm rise from its starting height. Drawers without registered free entities do not support this measure. Contact or a post hoc lift event alone does not identify which observation caused a query.')
    record(r/'discordant_acquisition.json',out)
    return out


if __name__=='__main__':run()
