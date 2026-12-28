"""Portable lazy-loaded camera comparisons for every registered native transfer trial."""
import argparse,base64,io,json,zipfile
from pathlib import Path
from html import escape
import numpy as np
from PIL import Image
from results import load,dump,sha

def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+escape(str(a))+'</th>' for a in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table>'
def films(root,rows):
    groups={};labels=set()
    for r in rows:
        name=f"{r['suite']}_{r['task']}_{r['init']}";groups.setdefault(name,[]).append(r)
    out=root/'films';out.mkdir(exist_ok=True)
    for name,rs in groups.items():
        bag={};target=out/(name+'.js')
        for r in rs:
            with np.load(root/'test'/r['file']) as d:
                jpg=[]
                for a in d['rgb']:
                    b=io.BytesIO();Image.fromarray(a).save(b,format='JPEG',quality=66);jpg.append(base64.b64encode(b.getvalue()).decode())
                q=d['q'];cc=d['calls'];model=r['controller'];key=f"{r['seed']}/{r['stress']}/{model}";labels.add(model)
                # Native observations at fine intervals and every actual boundary. All graphs use measured motion.
                ix=np.unique(np.r_[np.arange(0,len(q),3),cc,len(q)-1]);second=next((j for j,c in enumerate(cc) if c%20),None)
                sample=None
                if second is not None:
                    horizon=20-int(cc[second]%20)
                    sample=dict(start=int(cc[second]),span=horizon,raw=d['fresh_plan'][second,:horizon].round(3).tolist(),applied_order=d['plan'][second,:horizon].round(3).tolist(),mapping=d['permutation'][second,:horizon].tolist())
                bag[key]=dict(n=r['steps'],goal=r['success'],cc=cc.tolist(),f=d['frames'].tolist(),jpg=jpg,x=q[ix,:3].round(4).tolist(),ix=ix.tolist(),
                    pulse=int(d['onset']),axis=int(d['axis']),scene=str(d['instruction']),sample=sample)
        tmp=target.with_suffix('.part');tmp.write_text('window.caseLoaded('+json.dumps(name)+','+json.dumps(bag,separators=(',',':'))+');');tmp.replace(target)
    return sorted(groups),sorted(labels)
def build(root):
    summary=load(root/'summary.json');protocol=load(root/'protocol.json');trials=load(root/'trial_table.json');groups=summary['groups']
    scenes,labels=films(root,trials);info={f"{r['suite']}_{r['task']}":r['instruction'] for r in protocol['cohort']}
    choices=''.join('<option value="'+s+'">'+escape(s+' · '+info[s.rsplit('_',1)[0]])+'</option>' for s in scenes)
    models=''.join(f'<option>{s}</option>' for s in labels)
    source=table(['Continuation','Instruction IDs','Training demos','Validation demos','Source IDs missing from validation'],[[reg,len(protocol['source_tasks'][reg]),v['train'],v['validation'],str(v['validation_absent_task_ids'])] for reg,v in protocol['source_counts'].items()])
    def tally(v):return f"{v['goals']}/{v['n']}"
    columns=['familiar','withheld10','unseen90']
    counts=table(['Regime and motor',*[f'{g}, {s}' for g in columns for s in protocol['stress']]],[[m,*[tally(groups[g][s]['total'][m]) for g in columns for s in protocol['stress']]] for m in labels])
    partial=table(['Motor','LIBERO-10 clean / pulse','LIBERO-90 clean / pulse'],[[m,*[' / '.join(str(groups[g][s]['total'][m]['new_clause_ever'])+' of '+str(groups[g][s]['total'][m]['n']) for s in protocol['stress']) for g in ('withheld10','unseen90')]] for m in labels])
    comp=[]
    for g in ('familiar','seen','omitted','withheld10','unseen90'):
        for regime in ('quarter','half','full'):
            r=[]
            for stress in protocol['stress']:
                a=groups[g][stress]['paired'][regime+'_geometry_vs_fixed'];r+=[f"{a['gained']} / {a['lost']}",f"{a['delta_pp']:+.1f} [{a['instruction_interval'][0]:+.1f}, {a['instruction_interval'][1]:+.1f}]"]
            comp.append([g,regime,*r])
    contrasts=table(['Instructions','Regime','Clean gained/lost','Clean pp [95%]','Pulsed gained/lost','Pulsed pp [95%]'],comp)
    order=[]
    for k,d in summary['order'].items():
        for g in ('familiar','withheld10','unseen90'):
            r=[]
            for s in protocol['stress']:
                a=groups[g][s]['paired'][k+'_vs_fresh_order'];r.append(f"{a['gained']} / {a['lost']} ({a['delta_pp']:+.1f} pp)" if a else '—')
            order.append([k,g,*r])
    order_table=table(['Interior permutation','Instructions','Clean gained/lost','Pulsed gained/lost'],order)
    strength=table(['Intervention','Reordered issued plans','Mean |arm command change|','Median peak change','Plans with gripper timing changes','Median measured next-block gap'],[[k,v['plans'],f"{v['mean_abs_arm_command_change']:.3f}",f"{v['median_peak_arm_command_change']:.3f}",v['segments_with_planned_gripper_change'],f"{v['first_segment_median_observed_gap_mm']:.1f} mm"] for k,v in summary['order'].items()])
    summarytext=f"The quarter-source ACT used {protocol['source_counts']['quarter']['train']} demonstrations across eight instructions for its continuation. On the familiar scenes its geometric clock solved {tally(groups['familiar']['clean']['total']['quarter_geometry'])} clean episodes and {tally(groups['familiar']['pulse']['total']['quarter_geometry'])} disturbed episodes. Its independently trained fixed-clock motor solved {tally(groups['familiar']['clean']['total']['quarter_fixed'])} and {tally(groups['familiar']['pulse']['total']['quarter_fixed'])}."
    reaction=table(['Motor','Paired opportunities','Earlier controllable query','Same time','Later controllable query','Mean shift (ticks)','Mean fourth-tick physical gap'],[[m,v['controllable_eligible'],v['controllable_earlier'],v['controllable_equal'],v['controllable_later'],f"{v['controllable_mean_shift']:+.2f}" if v['controllable_mean_shift'] is not None else '—',f"{v['mean_four_control_pose_gap_mm']:.1f} mm" if v['mean_four_control_pose_gap_mm'] is not None else '—'] for m,v in summary['pulse_timing'].items()])
    pr=load(root/'parity/report.json')['reference'];parity='Two unscored repeat episodes tested transfer of the unchanged ACT between workers. '+str(sum(r['same_camera'] and r['same_physical_start'] for r in pr))+'/2 repeated physical and external-camera starts exactly, and '+str(sum(r['identical_actions'] and r['identical_measured_state'] for r in pr))+'/2 repeated every arm action and robot state exactly.'
    audit=f"{summary['n']:,} simulator trajectories. All {summary['full_blocks']:,} completed twenty-control intervals used exactly two planner calls. Verified identical action and state prefixes on {summary['exact_pulse_prefixes']}/{summary['total_pulse_pairs']} clean/pulse pairs, and the original token and first applied command on {summary['exact_order_prefixes']}/{summary['total_order_pairs']} eligible ordering pairs."
    html=Path(__file__).with_name('reader.html').read_text()
    for word,v in dict(SOURCE=source,PARTIAL=partial,REACTION=reaction,RESULTS=counts,CONTRAST=contrasts,ORDER=order_table,STRENGTH=strength,SCENES=choices,MODELS=models,INTRO=summarytext,AUDIT=audit+" "+parity).items():html=html.replace('@@'+word+'@@',v)
    (root/'index.html').write_text(html)
    bundle=[root/n for n in ('index.html','summary.json','pairing.json','trial_table.json','protocol.json','lock.json')]+list((root/'films').glob('*.js'))+[root/'code/PROTOCOL.md',root/'parity/report.json']
    with zipfile.ZipFile(root/'transfer-study.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in bundle:z.write(p,p.relative_to(root))
    files=sorted(set(bundle+[root/'transfer-study.zip']+[p for folder in ['code','test','receipts','regimes','parity'] for p in (root/folder).rglob('*') if p.is_file() and p.suffix!='.part' and '__pycache__' not in p.parts]+[root/n for n in ('native_language.json','tasks.json','new_words.json','new_language.npz','original_dino.sha256','worker_dino.sha256')]))
    index=root/'evidence.sha256';index.write_text(''.join(sha(p)+'  '+str(p.relative_to(root))+'\n' for p in files))
    dump(root/'verified.json',dict(native=summary['n'],unique_native_starts=36,studied_instruction_names=18,new_instruction_names=12,continued_fits=18,full_reference_fits=9,
        archives=len(files),evidence_sha256=sha(index),summary_sha256=sha(root/'summary.json'),reader_sha256=sha(root/'index.html')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
