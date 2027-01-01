"""Export an offline case-by-case comparison with native outcomes and actual costs."""
import json
import time
from pathlib import Path
from native_roster import H
from native_mirror import save,sha


def groups():
    out={}
    for budget,seeds in ((300,[11]),(1800,[11]),(5400,[11,22,33])):
        for seed in seeds:
            label=f'Shared motor · {budget} updates · seed {seed}'
            out[label]=[f'{kind}_{seed}_{budget}_{schedule}' for kind in ('command','intention') for schedule in ('fixed','geometry')]
    out['Frozen parent and mature fixed10']=['warm_fixed_11_9600','command_11_5400_fixed','intention_11_5400_fixed']
    for t in (15,75):
        out[f'Active intention substitution · control {t}']=['intention_11_5400_fixed']+[f'swap_{k}_t{t}' for k in ('sham','previous','zero')]
    out['Independent readouts']=[f'direct_{k}_11_selected_{s}' for k in ('command','intention') for s in ('fixed','geometry')]
    for seed in (11,22,33):
        out[f'Frame and chunk weighting · seed {seed}']=[f'weight_{r}_{seed}_5400_pinned' for r in ('frame','chunk')]
        out[f'Terminal return and imitation · seed {seed}']=['return_prior',f'return_pg_{seed}',f'return_bc_{seed}']
        out[f'Applied command history · seed {seed}']=[f'prior_{r}_{seed}_1800' for r in ('normal','removed')]
    for seed in (11,22,33):out[f'Independent confirmation · applied command history · seed {seed}']=[f'confirm_{r}_{seed}_1800' for r in ('normal','removed')]
    return out


PAGE="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Native outcomes by initial state</title><style>body{font:16px system-ui,sans-serif;color:#182626;background:#fcfbf6;margin:1.5rem auto;padding:0 1rem;max-width:1600px}h1{margin-bottom:.4rem}a{color:#12665f}label{display:inline-block;margin:.6rem .7rem .6rem 0}select{font:inherit;padding:.2rem}table{border-collapse:collapse;width:100%;font-size:.86rem}th,td{padding:.45rem;border-bottom:1px solid #bdcdca;text-align:center}th{position:sticky;top:0;color:#18312a;background:#e4ebe4}td:first-child{text-align:left;white-space:nowrap}td small{display:block;color:#40544b}button{font:inherit}#region{overflow:auto;max-height:76vh}.yes{color:#085b33;font-weight:700}.no{color:#772f23}p{max-width:85ch}</style>
<h1>Native outcomes by initial state</h1><p>Each cell gives the official terminal result, actual controls and paid planner queries. For a named free target, the remaining lines show bilateral grasp, a held lift of at least 25 mm and reacquisition after a sustained release. Select a result to open the raw physical archive.</p><nav><a href="index.html">Main stereo replay</a> · <a href="../no_prior/reader/index.html">Prior-input pilot replay</a> · <a href="../no_prior_confirmation/reader/index.html">Independent 32-instruction replay</a></nav><label>Comparison <select id="group"></select></label><label>Task set <select id="filter"><option value="all">All instructions</option><option value="short">Familiar short</option><option value="long">Unseen long</option><option value="reward">Held from return fitting</option></select></label><div id="progress"></div><div id="region"><table><thead id="thead"></thead><tbody id="tbody"></tbody></table></div><script>
const D=__DATA__,G=__GROUPS__,E=id=>document.getElementById(id),groups=E('group');
for(const g of Object.keys(G))groups.add(new Option(g,g));
function cell(parent,tag,txt){let e=document.createElement(tag);e.textContent=txt;parent.appendChild(e);return e}
function render(){let tags=G[groups.value],tbody=E('tbody'),thead=E('thead'),f=E('filter').value;thead.replaceChildren();tbody.replaceChildren();let head=document.createElement('tr');thead.appendChild(head);cell(head,'th','Instruction · layout');for(const tag of tags)cell(head,'th',tag.replaceAll('_',' '));let present=0,total=0;
for(const [id,data] of Object.entries(D)){if(!tags.some(tag=>data[tag]))continue;let [suite,task,init]=id.split('_');let held=suite==='10'||+task.slice(1)>=6;if(f==='short'&&suite==='10'||f==='long'&&suite!=='10'||f==='reward'&&!held)continue;
let row=document.createElement('tr');tbody.appendChild(row);cell(row,'td',id);for(const tag of tags){total++;let td=cell(row,'td',''),v=data[tag];if(!v){td.textContent='Pending';continue}present++;let [goal,steps,calls,eligible,grasp,lift,recovered]=v;let anchor=cell(td,'a',goal?'Reached':'Missed');anchor.className=goal?'yes':'no';anchor.href='../trials/'+tag+'/'+id+'.npz';cell(td,'small',steps+' controls · '+calls+' queries');if(!eligible){cell(td,'small','No eligible free target');continue}cell(td,'small','Grasp '+(grasp?'yes':'no')+' · Lift '+(lift?'yes':'no'));cell(td,'small','Reacquired '+(recovered?'yes':'no'))}}E('progress').textContent=present+' of '+total+' displayed case outcomes verified';}groups.onchange=E('filter').onchange=render;render()</script>"""


def main():
    n=H/'native';out=n/'reader';out.mkdir(exist_ok=True);data={};seen=set();last=-1
    while True:
        for p in (n/'audit').glob('*/*.json'):
            key=(p.parent.name,p.stem)
            if key in seen:continue
            r=json.loads(p.read_text())
            record=[r[k] for k in ('goal','steps','queries','has_named_target','named_target_grasp','named_target_lift','named_regained_after_lift')]
            data.setdefault(p.stem,{})[p.parent.name]=record;seen.add(key)
        if len(seen)!=last:
            page=PAGE.replace('__DATA__',json.dumps(data,sort_keys=True,separators=(',',':'))).replace('__GROUPS__',json.dumps(groups()))
            p=out/'cases.html';tmp=p.with_suffix('.part');tmp.write_text(page);tmp.replace(p);last=len(seen)
        if len(seen)==3808:
            save(out/'case_table.verified.json',dict(physical_paths=len(seen),separate_starts=len(data),page_sha256=sha(out/'cases.html')))
            return
        time.sleep(22)

if __name__=='__main__':
    main()
