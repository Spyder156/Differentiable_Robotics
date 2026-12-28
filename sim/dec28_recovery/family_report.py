"""Family-specific budgets, illustrative native interventions and a self-contained local report."""
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from family_transfer import FAMILIES, READERS, action_online


def native_strip(root, row):
    stem=root/'labels/test'/row['id']; goal=row['goal']; im=[]
    with np.load(stem.with_name(stem.name+'_prefix.npz')) as f:im.append(f['rgb'][-1])
    for branch in (0,goal+1):
        with np.load(stem.with_name(stem.name+f'_b{branch}.npz')) as f:im.extend([f['rgb'][len(f['rgb'])//2],f['rgb'][-1]])
    buf=BytesIO();Image.fromarray(np.hstack(im)).save(buf,'JPEG',quality=89)
    return 'data:image/jpeg;base64,'+b64encode(buf.getvalue()).decode()


def table(header,rows):
    return '<table><thead><tr>'+''.join('<th>'+str(v)+'</th>' for v in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table>'


def main(root, folder):
    d=json.loads((folder/'results.json').read_text()); manifest=json.loads((folder/'manifest.json').read_text())
    latest={(r['source'], r['reader'],r['id']):r for r in map(json.loads,(folder/'decisions.jsonl').read_text().splitlines())}
    domain_results={}; contrasts={}; resamp=np.random.default_rng(41427).integers(0,10,(20000,10))
    for domain in ('nominal','orthogonal','diagonal','post_release_mug_shift','orthogonal_plus_diagonal'):
        groups=defaultdict(list)
        for r in manifest:
            want={'post_release_mug_shift':['nominal'],'orthogonal_plus_diagonal':['orthogonal','diagonal']}.get(domain,[domain])
            if r['family'] not in want:continue
            row=dict(r)
            if domain=='post_release_mug_shift':
                rec=json.loads((root/'labels/test'/(r['id'].replace('nominal_none','nominal_approached_mug_shift')+'.json')).read_text())
                assert rec['digest']==r['digest']; arms={b['chosen']:b['success'] for b in rec['branches']}; goal=r['goal']
                row.update(continue_ok=int(arms[-1][goal]),retry_ok=int(arms[goal][goal]))
            groups[r['group']].append(row)
        lead={};arms={}
        for family in FAMILIES:
            s={}
            for method in (*READERS,'uniform','oracle'):
                values=[]
                for group, rows in sorted(groups.items()):
                    budget=len(rows)//2; gain=np.array([r['retry_ok']-r['continue_ok'] for r in rows]); base=sum(r['continue_ok'] for r in rows)
                    if method=='uniform':end=base+.5*gain.sum()
                    elif method=='oracle':end=base+np.sort(gain)[-budget:].sum()
                    else:
                        key=method+'_ensemble'; scores=[latest[(family,key,r['id'])]['score'] for r in rows]
                        d0=action_online(scores,d['families'][family]['policies'][key]['threshold'],budget);end=base+gain@d0
                    values.append(float(end))
                s[method]=values
            lead[family]={k:sum(v) for k,v in s.items()};arms[family]=s
        domain_results[domain]=lead
        size=sum(map(len,groups.values()));cd={}
        for family,s in arms.items():
            for one,two in [('signed','direct'),('signed','uniform'),('direct','uniform'),('aperture','uniform')]:
                ds=(np.array(s[one])-s[two])/(size/10);cd[f'{family}.{one}-{two}']={'difference':float(ds.mean()),'layout95':np.quantile(ds[resamp].mean(1),[.025,.975]).tolist()}
        contrasts[domain]=cd
    (folder/'family_budgets.json').write_text(json.dumps(dict(outcomes=domain_results,paired=contrasts),indent=2))
    def score(f,k):return int(d['families'][f]['policies'][k+'_ensemble']['success']['count'])
    p=d['families']['mild']['contrasts']['signed_minus_direct']; oracle=d['test']['oracle']['count']; random=d['test']['random']['count']
    cells=table(['Gate training histories','Signed turn','Direct gate','Continue-failure predictor','Gripper aperture'],[[f,*[score(f,k) for k in READERS]] for f in FAMILIES])
    strict=table(['Target evaluation','Requests / retry budget','Signed','Direct','Continue failure','Aperture','Uniform expectation','Oracle'],[[n,'80 / 40' if n=='orthogonal_plus_diagonal' else '40 / 20',*[f'{domain_results[n]["mild"][k]:g}' for k in (*READERS,'uniform','oracle')]] for n in domain_results])
    imgcards=[]
    # One deterministic example of each measured state. Images illustrate cases; totals above use every trial.
    for post in ('correct','wrong','empty'):
        rows=sorted((r for r in manifest if r['contact']==post),key=lambda r:r['id'])
        def disagree(r):return latest[('nominal','direct_ensemble',r['id'])]['retry'] != latest[('large','aperture_ensemble',r['id'])]['retry']
        r=next((r for r in rows if disagree(r)),rows[0]);sel=lambda a,b:'retry' if latest[(a,b+'_ensemble',r['id'])]['retry'] else 'continue'
        goal=('white','red')[r['goal']]; image=native_strip(root,r)
        imgcards.append(f'<figure><h3>{post.capitalize()} lift · requested {goal} mug</h3><img src="{image}" alt="The native decision image and both physically executed robot continuations"><figcaption>Decision frame &nbsp; | &nbsp; continue midway, end &nbsp; | &nbsp; retry midway, end. Native placement {r["continue_ok"]} under continue and {r["retry_ok"]} under retry. Nominal-trained direct chooses {sel("nominal","direct")}. Severe-offset aperture chooses {sel("large","aperture")}.</figcaption></figure>')
    bounds=d['future_event_bound']; sensor=sum(x['same_observation_bound'] for x in bounds);future=sum(x['future_aware_oracle'] for x in bounds)
    doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which recoveries transfer?</title><style>body{font:17px/1.55 system-ui;color:#172d3a;background:#fbfaf7;max-width:980px;margin:auto;padding:3rem 1.2rem}h1,h2,h3{line-height:1.15}h1{font-size:clamp(2rem,5vw,3.6rem)}h2{margin-top:2.5rem}table{border-collapse:collapse;width:100%;text-align:left;font-size:.93rem}td,th{padding:.6em;border-bottom:1px solid #bbc6ca}th{color:#145767}figcaption,small{font-size:.87rem;color:#415561}figure{margin:1.5rem 0}img{display:block;max-width:100%;height:auto;margin-bottom:.4rem}section{overflow-x:auto}.callout{padding:1em;border-left:4px solid #217468;background:#e6f1ed}a{color:#06526b}li{margin:.4em 0}</style><main><h1>Which recoveries transfer?</h1><p>A robot closes its gripper and lifts. It must decide whether to carry what it has or start a new grasp of the requested mug. A wrong mug can have the same gripper width as the right one.</p>'''
    doc+=f'<p class="callout"><b>The signed and direct gates both transferred some retry decisions.</b> With training restricted to mild grasp errors, they made {score("mild","signed")} and {score("mild","direct")} placements out of 120 on a fresh-layout mix. The matched random allocation averaged {random:g}, and an oracle reached {oracle:g}. The signed-minus-direct difference was {p["rate"]*100:.1f} percentage points, with a layout-resampled interval from {p["layout95"][0]*100:.1f} to {p["layout95"][1]*100:.1f}.</p>'
    doc+='<h2>Same budget, different source experience</h2><p>Each row fits the clocks anew on 64 predecision histories from 16 source layouts. Nominal histories usually hold a mug. Mild errors of 0.2–4.4 cm contain both held and empty hands. Severe errors of 4.4–8.6 cm mostly miss. The offsets point toward or away from the camera’s world-x axis. All three rows face the same 120 physical histories and single instructions on ten unseen layouts, with 60 retries. Each layout contains four nominal, four orthogonal-error and four diagonal-error cases.</p><section>'+cells+'</section>'
    doc+='<p>A severe-error-trained aperture rule reaches 79/120 by spending all 60 retries on empty hands. It solves <b>0/20 wrong-mug requests</b>. The nominal-trained direct gate reaches 78/120 and solves <b>20/20 wrong-mug requests</b>. Aggregate placements alone give these policies almost the same score. Their behaviors differ whenever grasp width cannot identify the held mug.</p>'
    doc+='<h2>What transfers within each family?</h2><p>The mildly perturbed source is held fixed here. The robot receives two retries per four requests of each target family on each layout. The combined novel-direction row grants four retries per eight requests. The static and shifted nominal rows replay the same instructed prefixes. The after-release shift can occur only when the approached mug is free.</p><section>'+strict+'</section>'
    nov=domain_results['orthogonal_plus_diagonal']['mild'];doc+=f'<p>Every orthogonal or diagonal error here left an empty hand. A same-budget oracle achieves {nov["oracle"]:g}/80 versus {nov["uniform"]:g} expected for random choices. This held-out subset offers only {nov["oracle"]-nov["uniform"]:g} placement of possible average improvement. Learning a more informative clock requires a test population with both helpful and harmful choices.</p>'
    doc+='<h2>Observe the two native alternatives</h2><p>For each contact class we show the first archived case in filename order where the nominal-trained direct and severe-error aperture rules disagree. If none disagree the first case is shown. Both rules use their own six-retry-per-layout budget.</p>'+''.join(imgcards)
    doc+=f'<h2>What the robot can know before a disturbance</h2><p>Forty instructed histories appear twice with identical predecision state and images. One branch family allows a future mug movement. Only {sum(x["unequal_gains"] for x in bounds)}/40 have a different retry payoff between disturbance options. An ideal policy constrained to make identical choices before those unobservable events can place {sensor}/80 at half budget. An oracle told the future makes {future}/80. This archive cannot establish advance prediction of the later movement.</p>'
    doc+='''<h2>Methods and limits</h2><ul><li>The gate consumes a 16-frame sequence of 8×8 RGB averages, measured robot state, previous commands and its red/white instruction. The direct and signed heads share a frame encoder and recurrent mixer design. The signed head measures the oriented turn of two consecutive two-step chords. The direct head predicts terminal retry reward minus continue reward. The proficiency baseline predicts failure of continuing. Aperture uses source-fitted one-dimensional kernel regression.</li><li>One calibration set of four source layouts chooses checkpoints and the median decision threshold. Three independently fitted initializations form each neural ensemble. Every deployment reads one request at a time in a deterministic outcome-independent order and reserves exactly half of each layout block for retry. A final action may be forced when remaining requests equal remaining calls. The uniform expectation and oracle use the same block budgets. Bootstrap intervals resample ten layouts, retaining all requests within each layout.</li><li>All 120 main prefixes have distinct native fingerprints. Training, calibration and test prefix fingerprints are disjoint. The ten new native layout states are absent from the source state bank. Both color labels from the same source prefix supervise training. Evaluation uses only one prespecified instruction per test prefix. The near-success, severe and nominal source counts and all decisions are archived.</li><li>The learned actor and its RGB tracker had source demonstrations with color swaps and varying mug and plate locations. This tests cross-family transfer of a gate within a familiar two-mug scene. The actor is fixed. Its privileged source annotations never enter the gate. The separate two-destination archive contains forced-recovery trials but lacks a continue arm, so it cannot test clock transfer across tasks. New policies were fitted and replayed retrospectively on previously collected, physically executed alternatives. No new simulator runs were performed.</li></ul><p><a href="results.json">Main machine-readable results</a> · <a href="family_budgets.json">Family budgets and paired intervals</a> · <a href="manifest.json">Native prefix manifest</a> · <a href="decisions.jsonl">Every policy choice</a></p></main></html>'''
    (folder/'index.html').write_text(doc)
    checks={p.relative_to(folder).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='checksums.json'}
    (folder/'checksums.json').write_text(json.dumps(checks,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
