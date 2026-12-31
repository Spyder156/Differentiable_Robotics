"""Score all native endpoints and prefix checks under the pre-enrolled fixed10 replication."""
import json
from pathlib import Path
import zipfile
import hashlib
import report
from audit import check,comparison
from confirmation import QROOT,roster,conditions
from extensions import EXT
from lineage import arrays,pair
from register import sha,seal


def score(stage):
    base=QROOT/stage;proof=json.loads((base/'collected.json').read_text())
    assert proof['transport']==sha(base/'transport.jsonl') and proof['lock']==sha(base/'lock.json')
    index={item['name']:item['sha'] for item in map(json.loads,(base/'transport.jsonl').read_text().splitlines())}
    assert len(index)==len(roster(stage))*len(conditions(stage))==proof['count']
    bank={};locations={}
    for name,digest in index.items():
        path=base/name;record=check(path,proof['lock']);assert record['sha256']==digest
        i=record['id'];a=record['arm'];bank.setdefault(a,{})[i]=record;locations[a,i]=path
    if stage=='stock':
        records=json.loads((EXT/'report.json').read_text())['on_test']['rows']
        for row in records:
            i=row['id'];old=row['arm'];a={'nominal_refit':'nominal','coverage_refit':'coverage','original':'original'}[old]
            path=EXT/'on_test/branches'/(i+'_'+old+'.npz');assert sha(path)==row['sha256'];bank.setdefault(a,{})[i]=row;locations[a,i]=path
    ids=sorted(bank['stock']);assert len(ids)==80 and all(sorted(r)==ids for r in bank.values())
    contrasts={};parity={};mismatches=[]
    for a,b in [('coverage','nominal'),('coverage','stock'),('nominal','stock')]+([('original','stock')]if stage=='stock'else []):
        ra=[bank[a][i]for i in ids];rb=[bank[b][i]for i in ids]
        for i,ar,br in zip(ids,ra,rb):
            diff=[k for k in ('initial','q0_hash','front0','wrist0')if ar[k]!=br[k]]
            if diff:mismatches.append(dict(id=i,arms=[a,b],fields=diff))
        for kind,indices in [('all',range(80)),('familiar',[n for n,r in enumerate(ra)if r['suite']!='10']),('long',[n for n,r in enumerate(ra)if r['suite']=='10']),('unseen_short',[n for n,r in enumerate(ra)if r['suite']!='10' and r['task']>=6])]:
            contrasts[f'{a}__{b}__{kind}']=comparison([ra[n]for n in indices],[rb[n]for n in indices])
        parity[f'{a}__{b}']={i:pair(arrays(locations[a,i]),arrays(locations[b,i]))for i in ids}
    out=dict(registration=sha(QROOT/'protocol.json'),cohort=stage,raw=index,rows=bank,comparisons=contrasts,lineage=parity,reset_mismatches=mismatches)
    seal(base/'verified.json',out);return out


def reader():
    directory=QROOT/'reader';directory.mkdir(exist_ok=True);sections=[];allfiles=[]
    for stage,name in [('stock','First independent panel, layouts 11 and 41'),('repeat','Prospective confirmation, layouts 28 and 45')]:
        path=QROOT/stage/'verified.json';rec=json.loads(path.read_text());bank=rec['rows'];rows=[]
        for arm in ('stock','nominal','coverage'):
            rr=list(bank[arm].values());n=len(rr);y=sum(r['success']for r in rr);lift=sum(r['lift']or 0 for r in rr);eligible=sum(r['targets']>0 for r in rr);calls=sum(r['calls']for r in rr);steps=sum(r['steps']for r in rr)
            rows.append(f'<tr><td>{arm}</td><td>{y}/{n}</td><td>{lift}/{eligible}</td><td>{calls}</td><td>{100*calls/steps:.2f}</td></tr>')
        d=rec['comparisons']['coverage__nominal__all'];ci=d['ci'];sections.append(f'<h2>{name}</h2><table><tr><th>Motor policy</th><th>Official goals</th><th>Target lifts</th><th>Plan calls</th><th>Calls/100 controls</th></tr>'+''.join(rows)+f'</table><p>Coverage versus nominal training gained {d["gains"]} goals and lost {d["losses"]}. The paired difference was {100*d["paired_task_mean"]:+.1f} percentage points (95% task-cluster interval {100*ci[0]:+.1f} to {100*ci[1]:+.1f}).</p>')
        allfiles.extend(QROOT/stage/n for n in ('verified.json','lock.json','transport.jsonl','collected.json'))
    full=json.loads((QROOT/'repeat/verified.json').read_text())['rows'];ids=sorted(full['stock']);selected=[]
    for sign in (1,-1):
        i=next((i for i in ids if full['coverage'][i]['success']-full['nominal'][i]['success']==sign),None)
        if i:selected.append(i)
    if not selected:selected.append(ids[0])
    report.locate=lambda r:QROOT/'repeat/branches'/(r['id']+'_'+r['arm']+'.npz')
    for i in selected:
        films=[]
        for a in ('stock','nominal','coverage'):
            f=directory/(i+'_'+a+'.mp4');report.film(full[a][i],f);films.append(f'<figure><figcaption>{a}</figcaption><video controls preload="metadata" src="{f.name}"></video></figure>')
        sections.append(f'<h3>{i}</h3><div>'+''.join(films)+'</div>')
    (directory/'index.html').write_text('<meta charset="utf-8"><title>Learning from the robot’s own states</title><style>body{font:16px/1.5 system-ui;max-width:1000px;margin:35px auto;padding:0 20px}table{width:100%;border-collapse:collapse}th,td{padding:.45em;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}div{display:flex;gap:8px}figure{flex:1;margin:0}video{width:100%}</style><h1>Does experience from the paced robot improve completion?</h1><p>All deployments use the same frozen dual-camera action model, instruction, and a fresh plan every ten controls. Only the training histories supplied to the learned pacing head differ. The stock motor executes its original ordered commands at normal speed. Each panel contains all 40 instructions and two initial states per instruction. Both continuation weights were sealed before either panel. The stock baseline was added after the first panel’s pacing results. All three arms on the second panel were registered together before acquisition.</p>'+''.join(sections)+'<p>Clips show the first lexicographic case in each observed disagreement direction (or first case if all agreed). Lifts use the native bilateral-target-grasp and 25 mm rise criterion. Both synchronized cameras are recorded. <a href="../protocol.json">Protocol</a> · <a href="../repeat/verified.json">All confirmation outcomes</a> · <a href="../stock/verified.json">All first panel outcomes</a></p>')
    allfiles+=list(directory.glob('*'))+[QROOT/'protocol.json'];dst=QROOT/'confirmation_evidence.zip'
    with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=3)as pack:
        for f in allfiles:pack.write(f,str(f.relative_to(QROOT)))
    with zipfile.ZipFile(dst)as pack:
        assert pack.testzip()is None
        for f in allfiles:assert hashlib.sha256(pack.read(str(f.relative_to(QROOT)))).hexdigest()==sha(f)
    seal(QROOT/'verified.json',dict(new_native_episodes=320,stock=sha(QROOT/'stock/verified.json'),repeat=sha(QROOT/'repeat/verified.json'),bundle=sha(dst),reader=sha(directory/'index.html'),examples=selected))

if __name__=='__main__':
    import sys
    reader()if sys.argv[1]=='reader'else score(sys.argv[1])
