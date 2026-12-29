"""Add the late-registered training attribution panel to the final verified reader."""
import json
from pathlib import Path
import numpy as np
from audit_time import write
from reader_data import atlas,as_js
from assemble_report import pretty,interval
from package_reader import pack

def load(p):return json.loads(p.read_text())

def data_js(path,name):
    return json.loads(path.read_text().removeprefix('window.'+name+'=').removesuffix(';\n'))

def integrate(root):
    output=root/'direct_fixed';rd=root/'reader';results=load(output/'published.json')
    main=load(root/'published.json')
    if main.get('direct_fixed_native')==360:return
    populations=results['populations'];gallery=data_js(rd/'fresh_replays.js','freshReplays')
    media=rd/'direct_replays';media.mkdir(exist_ok=True)
    for case,row in gallery.items():
        fn=case+'.webp';path=output/'native/fresh/physical_direct_11_fixed'/(case+'.npz')
        with np.load(path) as f:
            atlas(f['rgb'],media/fn)
            row['direct_fixed']=dict(file='../direct_replays/'+fn,goal=bool(f['success']),steps=int(f['steps']),frames=f['frames'].tolist(),cut=f['launch'].tolist())
    as_js(rd/'direct_replays.js','freshReplays',gallery)
    text=(rd/'fresh.html').read_text().replace('Fresh native replication · physical time','Three action motors at fixed cadence').replace('Does geometric training transfer to new layouts?','Does the training clock change the motor?')
    text=text.replace('The three policies below saw identical starting scenes. The first two issue their new action sequence at fixed six-control intervals. The second and third use the same geometric-trained weights. Their difference is whether the next launch is fixed or chosen from the observed trajectory.',
                      'All three policies issue a fresh sequence every six controls from the same measured starting scene. During training either a fixed schedule, a learned scalar readout, or a full-dimensional geometric turn determined which action sequences the motor learned to produce.')
    text=text.replace('turn_trained_fixed:\'Turn-trained motor · fixed clock\',turn_trained_online:\'Turn-trained motor · online geometric clock\'',
                      "direct_fixed:'Direct-trained motor · fixed clock',turn_trained_fixed:'Turn-trained motor · fixed clock'")
    text=text.replace('../fresh_replication/published.json','../direct_fixed/published.json').replace('../fresh_replication/native_trials.csv','../direct_fixed/native_trials.csv').replace('All 360 trials','360 additional direct-trained trials').replace('src="fresh_replays.js"','src="direct_replays.js"')
    (rd/'direct.html').write_text(text)
    rows=[];lines=[]
    for key,label in [('main_80','Original 80 starts'),('strictly_fresh_35','35 strictly fresh starts'),('all_40','All 40 replication starts')]:
        panel=populations[key];out=panel['outcomes'];contrasts=panel['contrasts']
        count=lambda mode,scope:out[mode][scope]['goals']
        g=contrasts['geometry_training_vs_direct_training']['native_goal']['all']
        d=contrasts['direct_training_vs_fixed_training']['native_goal']['all']
        for rule,title in [('geometry_training_vs_direct_training','geometry / direct training'),('direct_training_vs_fixed_training','direct / fixed training')]:
            rows.append(pretty(label+' · '+title+', all deployed fixed-six',contrasts[rule]['native_goal']['all']))
        lines.append(f"| {label} | {g['n']} | {count('fixed_fixed','all')} | {count('direct_fixed','all')} | {count('geometry_fixed','all')} | {g['delta_points']:+.2f} {interval(g)} | {d['delta_points']:+.2f} {interval(d)} |")
    results_js=data_js(rd/'results.js','physicalResults')
    results_js['rows'].extend(rows)
    fresh=populations['strictly_fresh_35']['outcomes']
    counts=[fresh[a]['all']['goals'] for a in ['fixed_fixed','direct_fixed','geometry_fixed']]
    result_text=f"On 35 strictly fresh instruction–state pairs, the fixed-, direct- and geometry-trained motors reached {counts[0]}, {counts[1]} and {counts[2]} goals out of 105 each when all three followed the same fixed-six schedule."
    results_js['intro']+="<p><strong>Three different training clocks, identical deployment.</strong> "+result_text+" <a href='direct.html'>Inspect the actual three-way executions</a>.</p>"
    as_js(rd/'results.js','physicalResults',results_js)
    index=rd/'index.html';index.write_text(index.read_text().replace('<a href="fresh.html">Fresh-layout gallery</a>','<a href="fresh.html">Fresh-layout gallery</a><a href="direct.html">Three training clocks at identical deployment</a>'))
    report=root/'report.md'
    report.write_text(report.read_text()+'''

## Does direct learned timing also teach a better motor?

The direct, geometric, and fixed actors received the same training demonstrations, optimizer updates, and native sensor inputs. All three issued sequence plans at exactly controls 0, 6, 12, … in this comparison. After the initial main decomposition, we registered 120 new direct-fixed runs on the corrected 40-state roster and 240 on the original 80-state roster. The original comparison tables above retain their original denominators. The 35-state panel is the primary independent attribution check.

| Physical cohort | Trials per motor | Fixed trained | Direct trained | Geometry trained | Geometry minus direct (pp, 95% task interval) | Direct minus fixed (pp, 95% task interval) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
'''+ '\n'.join(lines)+'\n\n'+result_text+' [All paired results, seed/task splits and held-object counts](direct_fixed/published.json). [Same-cadence camera replay](reader/direct.html).\n')
    main['direct_fixed_native']=results['new_native_rows'];main['direct_fixed_comparisons']='direct_fixed/published.json'
    for k,v in [('total_native_episodes','new_native_rows'),('total_applied_commands','new_applied_commands'),('total_planner_calls','new_planner_calls')]:main[k]+=results[v]
    pack(root)
    write(root/'published.json',main)
