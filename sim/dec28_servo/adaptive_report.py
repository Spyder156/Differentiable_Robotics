"""Physical payoff, actuator transfer and online innovation diagnostics for the frozen Jacobian study."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from adaptive_register import ARMS
from protocol import FAMILIES,sha,save
from report import jaw,clustered,jpg
from viewer import table


EXTRA=('local_conditional','local_permuted_conditional')
NAMES={'global_static':'Global response','local_static':'Local response, fixed','local_online':'Local rank-one, source-fit strength',
       'local_online_half':'Local rank-one, strength 0.5','global_online':'Global rank-one, source-fit strength',
       'raw_direct':'Direct inverse','hold':'Stationary open hand','oracle':'Demonstrated sequence',
       'local_conditional':'Source-paired posterior','local_permuted_conditional':'Permuted-source posterior'}


def main(root,partial):
    spec=json.loads((root/'protocol.json').read_text());arms=(*ARMS,*EXTRA);rr=[];raw=0;cases=[];audits=[];hashes={};trace_errors={};initial={}
    examples=[];cache=root/'evidence';cache.mkdir(exist_ok=True)
    for r in spec['cases']:
        f=root/'native'/(r['key']+'.npz');cf=cache/(r['key']+'.json')
        if not f.is_file():
            if partial:continue
            raise FileNotFoundError(f)
        if cf.is_file():d=json.loads(cf.read_text());assert d['bytes']==f.stat().st_size
        else:
            with np.load(f) as data:
                q=data['q'];goals=data['goal_q'];grgb=data['goal_rgb'];cams=data['rgb'];actions=data['actions'];start=data['q0'];oracle=arms.index('oracle');ref=data['start_receipt'].tolist()
                assert np.array_equal(q[:,oracle],goals) and np.array_equal(cams[:,oracle],grgb) and np.array_equal(data['end_receipts'][:,oracle],data['goal_end_receipts'])
                assert all(np.array_equal(cams[i,a,0],data['start']) for i in range(5) for a in range(len(arms)))
                traces=json.loads(str(data['trace_json']));source_fit=json.loads((root/'fit.json').read_text())
                if source_fit['eta']==0:
                    for a,b in [('local_static','local_online'),('global_static','global_online')]:
                        ia,ib=arms.index(a),arms.index(b);assert np.array_equal(actions[:,ia],actions[:,ib]) and np.array_equal(q[:,ia],q[:,ib])
                rows=[];case_image={};counts=data['shared_prefix_checks'].tolist()
                for i,g in enumerate(FAMILIES):
                    tg=goals[i,-1];d0=float(1000*np.linalg.norm(start[:3]-tg[:3]));j0=float(1000*abs(jaw(start)-jaw(tg)));ends={}
                    for a,name in enumerate(arms):
                        end=q[i,a,-1];mm=float(1000*np.linalg.norm(end[:3]-tg[:3]));ap=float(1000*abs(jaw(end)-jaw(tg)))
                        rgb=float(np.abs(cams[i,a,-1].astype('i2')-grgb[i,-1].astype('i2')).mean())
                        ends[name]=dict(hit=int(mm<=5 and ap<=5),tight=int(mm<=3 and ap<=3),loose=int(mm<=8 and ap<=8),ee_mm=mm,jaw_mm=ap,pixel_mae=rgb,commands=actions[i,a].tolist())
                    rows.append(dict(case=r['key'],plant=r['plant'],panel=r['panel'],suite=r['suite'],task=r['task'],init=r['init'],family=g,nontrivial=bool(d0>5 or j0>5),arms=ends))
                    # Always save actual target and two complete native timelines; the final report chooses cases deterministically.
                    panels=np.vstack([np.hstack(list(cams[i,arms.index(k)])) for k in ['local_static','local_conditional','oracle']]);buf=BytesIO()
                    Image.fromarray(panels).resize((750,450),Image.Resampling.LANCZOS).save(buf,'JPEG',quality=83)
                    (cache/(r['key']+'_'+g+'.jpg')).write_bytes(buf.getvalue())
                d=dict(bytes=f.stat().st_size,sha=sha(f),initial=ref,shared=counts,rows=rows,traces=traces,task_name=str(data['task_name']));save(cf,d)
        key=(r['suite'],r['task'],r['init']);signature=tuple(d['initial'])
        if key in initial:assert initial[key]==signature,('Normal/distorted start differs',key)
        initial[key]=signature;raw+=1;rr.extend(d['rows']);audits.append(d['shared']);hashes[r['key']]=d['sha'];cases.append(r)
        for line in d['traces']:
            if line['measured_prediction_errors'] is not None:trace_errors.setdefault((r['plant'],line['arm']),[]).append(line['measured_prediction_errors'])
    if not rr:return
    cohorts={'all':rr,'normal':[r for r in rr if r['plant']=='normal'],'anisotropic':[r for r in rr if r['plant']=='anisotropic'],
             'nontrivial':[r for r in rr if r['nontrivial']],'independent':[r for r in rr if r['panel']=='independent'],'replication':[r for r in rr if r['panel']=='replication']}
    cohorts.update({s:[r for r in rr if r['family']==s] for s in FAMILIES});stats={};diff={};mechanism={}
    for section,rows in cohorts.items():
        if not rows:continue
        stats[section]={arm:{k:clustered([r['arms'][arm][k] for r in rows],rows) for k in ('hit','ee_mm','jaw_mm','tight','loose','pixel_mae')} for arm in arms}
        diff[section]={};mechanism[section]={}
        for a,b in [('local_conditional','local_static'),('local_conditional','local_permuted_conditional'),('local_online_half','local_static'),('local_online','local_static'),('local_static','global_static'),('local_conditional','raw_direct')]:
            diff[section][a+'_minus_'+b]={k:clustered([r['arms'][a][k]-r['arms'][b][k] for r in rows],rows) for k in ['hit','ee_mm','jaw_mm','pixel_mae']}
            if a in ('local_online_half','local_conditional','local_online') and b=='local_static':
                c=np.array([[r['arms'][a]['commands'],r['arms'][b]['commands']] for r in rows]);same=c[:,0]==c[:,1]
                mechanism[section][a]=dict(any_changed=int((~same.all(axis=1)).sum()),first_command_disagreements=int((~same[:,0]).sum()),
                             per_step_disagreements=(~same).sum(axis=0).tolist(),all_goals=len(c))
                if mechanism[section][a]['first_command_disagreements']:raise ValueError('Feedback changed the very first decision')
    forecast={f'{regime}_{arm}':dict(n=len(vals),observed_mse=float((np.asarray(vals)[:,0]**2).mean()/7),
                without_this_updates_same_path_mse=float((np.asarray(vals)[:,1]**2).mean()/7)) for (regime,arm),vals in trace_errors.items()}
    arr=np.asarray(audits);receipt=dict(groups=raw,expected_groups=len(spec['cases']),goals=len(rr),physical_policy_trajectories=len(rr)*len(arms),
                reference_trajectories=len(rr),unique_unwarped_starts=len(initial),nontrivial=sum(r['nontrivial'] for r in rr),all_oracle_reproducible=True,
                shared_prefixes_checked=int(arr[:,0].sum()),nonidentical_shared_prefixes=int(arr[:,1].sum()),maximum_q_error=float(arr[:,2].max()),maximum_pixel_error=int(arr[:,3].max()),
                mismatches=[p.name for p in sorted((root/'mismatches').glob('*.txt'))],sha=hashes)
    save(root/'scores.json',dict(audit=receipt,arms=stats,paired=diff,changed_decisions=mechanism,observed_innovations=forecast));save(root/'physical_rows.json',rr)
    v=stats['all'];c=diff['all']['local_conditional_minus_local_static']['hit'];N=len(rr);num=lambda a:int(v[a]['hit']['sum']);co=json.loads((root/'covariance_fit.json').read_text())['chosen'];frac=co['paired']['other_relative_mse']
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Learning a local motor response while moving</title><style>body{max-width:1030px;margin:2.5rem auto;padding:0 1rem;font:16px/1.55 system-ui;background:#faf9f6;color:#21383e}h1{font:600 clamp(2rem,5vw,3.5rem)/1.05 Georgia,serif}h2{margin-top:2em}.overflow{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:.4rem .6rem;border-bottom:1px solid #c4d1cd}td:first-child,th:first-child{text-align:left}.call{background:#e0efe8;padding:1em;border-left:4px solid #397a6a}img{max-width:100%;height:auto}figure{margin:1.3em 0}figcaption{font-size:.88rem;color:#43595b}a{color:#126376}</style><main><h1>Can one observed movement teach the robot how to make the next?</h1>'''
    html+=f'<p>The robot sees the goal and current camera image. It selects a four-tick movement, observes what actually changed, and updates its estimate of the next movement’s visual effect. One physical motor has standard gains. The other amplifies X and Z and weakens Y. It never tells the robot which motor it has.</p><p class="call">Using source-paired visual response covariance, the robot reached {num("local_conditional")}/{N} endpoints. The same local response model without an online update reached {num("local_static")}/{N}. The paired difference was {100*c["mean"]:+.1f} percentage points, with 95% task interval [{100*c["task95"][0]:+.1f}, {100*c["task95"][1]:+.1f}].</p>'
    if raw<len(spec['cases']):html+=f'<p><b>Partial evidence.</b> {raw}/{len(spec["cases"])} native groups have arrived.</p>'
    html+='<h2>Equal physical budget</h2>'+table(['Four commands / sixteen controls per goal','Normal hits','Hidden-gain hits','All hits','Mean hand error, mm','Mean jaw error, mm'],[[NAMES[a],int(stats['normal'][a]['hit']['sum']) if 'normal'in stats else '–',int(stats['anisotropic'][a]['hit']['sum']) if 'anisotropic'in stats else '–',num(a),f'{v[a]["ee_mm"]["mean"]:.1f}',f'{v[a]["jaw_mm"]["mean"]:.1f}'] for a in arms])
    html+='<h2>What information transfers?</h2>'+f'<p>A fixed model averages real visual changes from the 16 closest source states. A rank-one update assumes the last observed error persists. Source validation selected an update strength of zero; the study also physically runs strength 0.5. The posterior instead learns which errors co-occur across the seven commands at a common physical state. On source validation this improved prediction of an untried command by {(1-frac)*100:.1f}% in mean squared error. Permuting source states independently for each command preserved the marginals and erased that relation.</p>'
    html+='<p>Every adaptive and static local controller issued the same first command. On the realized task the paired posterior changed the subsequent command sequence on '+str(mechanism['all']['local_conditional']['any_changed'])+f'/{N} goals. <a href="scores.json">The raw decision-change and innovation audit</a> records how much those changes helped on the physical task.</p>'
    html+='<h2>Actual camera response over sixteen controls</h2><p>Columns show the goal-reaching trial at 0, 4, 8, 12 and 16 controls. Rows show the static local policy, paired posterior and demonstrated reference. The last image in the bottom row is the goal. For each actuator, we select the first disagreement in physical success by native key and otherwise the first case.</p>'
    for plant in ['normal','anisotropic']:
        rows=sorted((r for r in rr if r['plant']==plant),key=lambda r:(r['case'],r['family']));
        if not rows:continue
        r=next((r for r in rows if r['arms']['local_static']['hit']!=r['arms']['local_conditional']['hit']),rows[0]);path=r['case']+'_'+r['family']+'.jpg'
        html+=f'<figure><img src="evidence/{path}" alt="Five-clock synchronized camera frames for three real controllers"><figcaption>{plant} · LIBERO-{r["suite"]}, task {r["task"]}, start {r["init"]}, {r["family"]}. Static end-effector error {r["arms"]["local_static"]["ee_mm"]:.1f} mm. Paired posterior {r["arms"]["local_conditional"]["ee_mm"]:.1f} mm.</figcaption></figure>'
    donor_count=len({c['donor'] for c in cases});prefix_count=len({(c['donor'],c['history_ticks']) for c in cases})
    html+=f'<p>The {len(initial)} distinct task/initialization pairs used {donor_count} source demonstrations and {prefix_count} distinct donor/length combinations to construct starting postures. Physical initializations were held out. Actuator conditions share the same complete native predecision fingerprint. Every reference reproduced its native trajectory and terminal fingerprint exactly. There were {receipt["nonidentical_shared_prefixes"]} differences among {receipt["shared_prefixes_checked"]} repeated same-command prefix comparisons. Whole-task LIBERO success is outside this endpoint-control experiment.</p><p><a href="../index.html">Original calibrated-metric study</a> · <a href="protocol.json">Frozen matched study</a> · <a href="covariance_protocol.json">Frozen covariance extension</a> · <a href="physical_rows.json">Physical endpoints</a></p></main></html>'
    (root/'index.html').write_text(html)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();main(a.root,a.partial)
