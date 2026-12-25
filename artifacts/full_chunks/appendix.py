"""Build an offline native evidence appendix with verified returns and adjacent portable figures."""
import argparse
from datetime import datetime,timezone
from html import escape
from hashlib import sha256
import json
from pathlib import Path
import time
from zipfile import ZipFile,ZIP_DEFLATED
from task_table import write_table

STUDIES=[
 ('test/primary_three_seeds','Full 40-task controller comparison','All nine trained policy and seed combinations on four starts per task across four native suites.'),
 ('original_anchor','The original policy before retraining','The unmodified fixed-ten anchor was run once per physical start. Paired differences compare this shared reference with each of the independently trained alternatives. The anchor count includes only its unique physical runs.'),
 ('control_pilot','Boundary and destination interventions across all four starts of the pilot','The original 25-task cohort with four physical initializations for each task and three independently fitted geometric models per policy. Fresh and substituted destinations share the same fixed ten-action clock.'),
 ('whole_control_s11','All 40 tasks with one prespecified trained checkpoint','All six controls for seed 11 use all 160 registered task/start pairs. This slice characterizes one trained checkpoint; the multi-seed pilot addresses training variation.'),
 ('whole_control_s11_s22','All 40 tasks with the first two registered training seeds','A nested coverage analysis across all 160 starts and the first two seeds in the original launch order (11 and 22). It was declared before any seed-22 expanded-control rollout on the second GPU. These observations also contribute to the full panel if all three seeds finish.'),
 ('whole_control_panel','Boundary placement and destination content on all 40 tasks','Uses the originally registered full panel. The first 50 units retain their same-device shadow comparisons. The remaining 110 use the original two-device task assignments.'),
 ('wave1/primary_three_seeds','25-task pilot','Three trained seeds, two shared starts for each of 25 tasks. The pilot is a subset of the 40-task comparison.'),
 ('pilot/primary_three_seeds','Expanded 25-task cohort','Three trained seeds, four shared starts for each pilot task. These trials also belong to the 40-task comparison.'),
 ('shadow/placement_three_seeds','Same weights, different boundaries and tokens','All six interventions use the geometric controller weights. Adaptive and fixed clocks share four calls per complete 40 actions. Zero and previous-plan substitutions run at fixed ten.'),
 ('fusion','What does INERTIA add to the controller?','One trained seed on 25 named tasks and two starts. Masking removes the extra visual features at inference while preserving the geometric weights and the four-call quota.'),
 ('pixel','Can action loss improve the visual encoder?','Frozen and adapted image encoders received matched continuation training. Test uses eight tasks and fresh native starts 11 and 42, at matched quota.'),
 ('metric','Does a learned visual metric improve decisions?','The geometric and direct timing models see one 192-dimensional visual input, either the learned metric or PCA. They share a frozen motor and a two-launch-per-20 budget on fresh native starts 6 and 32. A separate physical-event probe also used official initialization 6.'),
 ('dense','Can exhaustive split supervision improve native placement?','Six geometric or direct stopping rules share one frozen motor with a single fixed-ten reference. All arms use two launches per 20 actions. The fresh cohort has eight tasks and starts 16 and 41.'),
 ('credit','Does explicit boundary credit help?','Follow-up motivated by held-out demonstration imitation results. One seed, eight tasks, new starts 12 and 37. All four arms use the same complete-block call budget.'),
 ('frame_transfer','Does relation-trained frame geometry transfer into actions?','Exploratory downstream test of the relation-trained encoder against the PCA representation. Both visual sources are tested with geometric and free gates on eight tasks, starts 7 and 24.'),
 ('pixel_validation','Pixel controller validation','Separate native validation cohort, eight task names at starts 2 and 15. The model comparison was already fixed before test.')]
NAMES={'geometry':'Geometric clock','fixed':'Fixed clock','free':'Free gate','adaptive':'Matched-quota geometry','exogenous':'Exogenous clock','natural':'Native geometric clock','zero':'Zero destination move','previous':'Previous destination move','masked':'INERTIA masked','frozen':'Frozen vision','adapted':'Adapted vision','credited':'Full boundary credit','suppressed':'Action and destination supervision','analytic':'Previous gripper command'}


def label(x):
    return NAMES.get(x,x.replace('_',' '))


def pct(x):return f'{100*x:+.1f}'


def comparison(g):
    table='<div class="scroll"><table><thead><tr><th>Controller</th><th>Native successes</th><th>Calls / 100 actions</th><th>Chunk duration, P10 / median / P90</th></tr></thead><tbody>'
    for k,v in g['arms'].items():
        lens=' / '.join(f'{n:g}' for n in v['chunk_length_p10_median_p90'])
        table+=f'<tr><td>{escape(label(k))}</td><td>{v["successes"]} / {v["rollouts"]}</td><td>{v["calls_per_100_steps"]:.2f}</td><td>{lens}</td></tr>'
    table+='</tbody></table></div>'
    for k,v in g['contrasts'].items():
        fixed=v['named_tasks_fixed_weights_95'];general=v['task_and_seed_95'];l,r=k.split('_minus_',1)
        wording=(f'<b>{escape(label(l))} minus {escape(label(r))}</b> {pct(v["estimate"])} pp'
                 f' · {v["wins"]} paired wins, {v["losses"]} losses, {v["ties"]} ties')
        if fixed:wording+=f' · named-task interval [{pct(fixed[0])}, {pct(fixed[1])}]'
        if general:wording+=f' · task/seed interval [{pct(general[0])}, {pct(general[1])}]'
        if v['wins']==v['losses']==0:wording+=' · every observed pair tied'
        table+='<p class="contrast">'+wording+'</p>'
    return table


def suite_table(groups):
    cells=[]
    for suite,title in [('spatial','Spatial'),('object','Object'),('goal','Goal'),('10','LIBERO-10')]:
        group=groups.get(suite)
        if not group:continue
        for name,arm in group['arms'].items():
            seeds=arm['per_seed'];n=arm['rollouts']//len(seeds)
            per=' · '.join(f'{seed}: {round(float(rate)*n)}/{n}' for seed,rate in seeds.items())
            cells.append(f'<tr><td>{title}</td><td>{escape(label(name))}</td><td>{arm["successes"]}/{arm["rollouts"]}</td><td>{per}</td></tr>')
    return ('<details><summary>Successes by suite and training seed</summary><div class="scroll"><table>'
            '<thead><tr><th>Suite</th><th>Controller</th><th>Successes</th><th>Each trained seed</th></tr></thead><tbody>'
            +''.join(cells)+'</tbody></table></div></details>')


def build(root,with_complete_contrasts=False):
    studies=list(STUDIES)
    if with_complete_contrasts:
        studies.insert(1,('full_contrasts_three_seeds','Matched boundary and destination contrasts on all 160 starts and all three seeds',
                          'Five arms reached all registered physical starts for every independently trained checkpoint. Three original contrasts have complete evidence. The separate external-clock comparison has 24 missing seed-33 entries.'))
    found=[];files=[];section=''
    for sub,title,scope in studies:
        folder=root/sub;summary=folder/'outcomes.json'
        if not summary.exists():continue
        write_table(root,folder)
        d=json.loads(summary.read_text());found.append((sub,title))
        section+=f'<section id="{sub.replace("/","-")}"><h2>{escape(title)}</h2><p>{escape(scope)}</p>'
        for group,name in [('familiar','Instructions seen during policy training'),('heldout','LIBERO-10 instructions withheld from policy training')]:
            g=d['groups'].get(group)
            if not g:continue
            count=next(iter(g['arms'].values()))['unique_initials']
            section+=f'<h3>{name}</h3><small>{g["tasks"]} task names · {count} unique task/start pairs · {len(g["trained_seeds"])} training seed(s)</small>'+comparison(g)
        section+=suite_table(d['groups'])
        mechanism=folder/'destination-first-fork.json'
        if mechanism.is_file():
            observed=json.loads(mechanism.read_text())['groups'];f=observed['familiar']
            exact=f['audit'].get('exact',0);m=f['translation_at_second_launch']
            section+=(f'<h3>What physically changes when the old destination is reused?</h3><p>The first token is identical. At control 10, the previous-token intervention '
                      f'reuses the preceding chunk’s predicted displacement relative to the current observed embedding. In {exact}/{f["pairs"]} familiar pairs the measured state, '
                      f'encoded observations, stored RGB frames and applied commands matched through that boundary. The prior displacement caused a larger translation-command jump in '
                      f'{m["previous_larger"]}/{exact} pairs. The median jump was {m["previous_median"]:.3f} with the prior displacement and {m["fresh_median"]:.3f} with a fresh one, '
                      f'in LIBERO control units. The gripper changed sign between interventions in {f["opposite_gripper_sign_count"]}/{exact} at this decision. '
                      'This describes the first physical consequence. Each trajectory’s reported success also depends on its later decisions.</p>')
        links=[]
        for asset,lbl in [('native-rollouts.html','Inspect the filmed rollouts and 3-D trajectory'),('paired-rollouts.pdf','Paper figure (PDF)'),('paired-rollouts.png','Paper figure (PNG)'),('paired-task-seed.csv','Per-task and per-seed paired wins and losses (CSV)'),('outcomes.json','Full task-level data'),('comparison.json','Compared deployments'),('destination-first-fork.html','See the first destination replacement on every pilot instruction'),('destination-first-fork.csv','All paired first-boundary command measurements (CSV)'),('destination-first-fork.json','First-boundary mechanism audit by suite')]:
            p=folder/asset
            if p.is_file():
                rel=p.relative_to(root).as_posix();files.append((p,rel));links.append('<a href="'+rel+'">'+lbl+'</a>')
        for extra in sorted(folder.glob('*/native-rollouts.html')):
            lbl={'gripper-clock':'Replay the previous-gripper-command clock','masked-channel':'Replay the INERTIA masking intervention','zero-token':'Replay the zero-token intervention','previous-token':'Replay the previous-token intervention'}.get(extra.parent.name)
            if lbl:
                rel=extra.relative_to(root).as_posix();files.append((extra,rel));links.append('<a href="'+rel+'">'+lbl+'</a>')
                for figure in extra.parent.glob('paired-rollouts.*'):files.append((figure,figure.relative_to(root).as_posix()))
        section+='<p class="links">'+' · '.join(links)+'</p></section>'
    contents=''.join(f'<a href="#{sub.replace("/","-")}">{escape(name)}</a>' for sub,name in found)
    hero=''
    for sub,title in found:
        p=root/sub/'paired-rollouts.png'
        if p.is_file():
            hero=f'<figure><a href="{sub}/native-rollouts.html"><img src="{sub}/paired-rollouts.png" alt="Matched native camera outcomes, enriched-state trajectory and physical planner launches"></a><figcaption>{escape(title)}. Each image comes from a recorded native simulator rollout. The trajectory projects one controller’s full mixed state onto three principal components.</figcaption></figure>';break
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Native evidence · Motion-based action tokenization</title><style>
body{background:#f6f6f1;color:#142c29;margin:0;font:16px/1.5 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:48px 22px 80px}h1,h2{font-family:Georgia,serif;letter-spacing:-.03em;line-height:1.1}h1{font-size:clamp(2.3rem,5vw,4.4rem);margin:.2em 0}h2{font-size:2rem}h3{margin-bottom:2px;font-size:1.1rem}p{max-width:88ch}section{border-top:1px solid #c6d5cc;padding:12px 0 24px}small,figcaption{color:#485e56}a{color:#1c6558;text-underline-offset:3px}nav{display:flex;gap:8px 22px;flex-wrap:wrap;margin:24px 0}figure{margin:20px 0 30px}img{display:block;max-width:100%;height:auto;border:1px solid #d3dfd6}figcaption{font-size:.85em;margin-top:.4em}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin:.7em 0 1em;background:#fbfcfa}td,th{text-align:left;padding:8px 12px;border-bottom:1px solid #d6dfd9;font-size:.88em}th{background:#e5ece5}.contrast{font-size:.9em;max-width:none}.links{margin-top:16px}.hint{padding:12px 16px;background:#e9eee7;border-left:3px solid #478270}footer{border-top:1px solid #c6d5cc;font-size:.9em}</style>
<main><h1>Motion-based action tokenization</h1><h2>Native rollout evidence</h2><p>Each controller observes a camera, robot state and prior commands, chooses when to issue a new destination token, and drives the arm and gripper. Success means the simulated LIBERO task reached its native goal predicate. This appendix contains comparisons with complete paired evidence.</p><nav>CONTENTS</nav>HERO
<p class="hint">Rollout counts include repeated training seeds. Unique task/start pairs indicate how many physical initializations were tested. An early success shortens an episode and may lower its number of calls. Matched-quota arms use identical counts in each complete 40-action block.</p>SECTIONS
<footer><h3>How to read the intervals</h3><p>Paired success differences are reported in percentage points (pp). The named-task interval resamples initializations within each task, holding trained weights and task names fixed. The second interval also resamples task names within suites and training seeds. A zero-width empirical interval can occur when every observed pair ties, especially at a native success floor. Individual points and task-level counts are available in the linked data files.</p><p>All physical comparisons use the same GPU for each paired start. The timed report archives its registered primary and secondary cohorts separately.</p></footer></main></html>'''
    page=page.replace('CONTENTS',contents).replace('HERO',hero).replace('SECTIONS',section)
    raw_manifest=None;raw_description=None
    ledger=root/'native-checksums.jsonl';descriptor=root/'native-inventory.json'
    if ledger.exists() and descriptor.exists():
        raw_description=descriptor.read_bytes();info=json.loads(raw_description);raw_manifest=ledger.read_bytes()
        if sha256(raw_manifest).hexdigest()==info['inventory_sha256']:
            page=page.replace('</footer>',f'<h3>Source recording fingerprints</h3><p>The HDD archive currently contains {info["native_row_trace_pairs"]:,} native test row and trace pairs, including reused reference records. The portable packet contains selected replays. The <a href="native-checksums.jsonl">full recording checksum list</a> gives the relative paths and SHA-256 digests of the underlying camera and action files. <a href="native-inventory.json">Inventory by deployment</a>.</p></footer>')
        else:raw_manifest=raw_description=None
    closed=root/'closing.json'
    if closed.is_file():
        files.append((closed,'closing.json'));meta=json.loads(closed.read_text())
        counts=', '.join(f"seed {s}: {n} starts" for s,n in meta['complete_six_arm_units_per_seed'].items())
        page=page.replace('</footer>','<h3>Final matched control coverage</h3><p>All six placement and token controls were observed at '+counts+
                          '. The <a href="closing.json">archived coverage record</a> lists every deployment and the complete named comparisons.</p></footer>')
    index=root/('index-complete.html' if with_complete_contrasts else 'index.html');temp=index.with_suffix('.part');temp.write_text(page);temp.replace(index)
    archive=root/('native-evidence-complete.zip' if with_complete_contrasts else 'native-evidence.zip');tmp=archive.with_suffix('.part')
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=5) as z:
        z.write(index,'index.html')
        if raw_manifest is not None:
            z.writestr('native-checksums.jsonl',raw_manifest);z.writestr('native-inventory.json',raw_description)
        for f,name in files:z.write(f,name)
    tmp.replace(archive)
    return len(found)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--watch',action='store_true');p.add_argument('--with-complete-contrasts',action='store_true');a=p.parse_args()
    previous=None
    while True:
        marks=tuple((str(p),p.stat().st_mtime_ns) for sub,_,_ in STUDIES for p in sorted((a.root/sub).rglob('*')) if p.suffix in ('.json','.html','.png','.pdf'))
        record=a.root/'native-inventory.json'
        if record.is_file():marks+=((str(record),record.stat().st_mtime_ns),)
        if marks!=previous:print('Packaged',build(a.root,a.with_complete_contrasts),'complete studies',flush=True);previous=marks
        if not a.watch:break
        time.sleep(60)
