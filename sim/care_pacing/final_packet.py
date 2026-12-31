"""Assemble a flat, offline-readable packet and recheck all four physically verified studies."""
import hashlib
import json
from pathlib import Path
import zipfile
from register import ROOT,seal,sha
from confirmation import QROOT as CONFIRM
from queue_protocol import QROOT as QUEUE
from amplitude_protocol import QROOT as AMP

HERE=Path(__file__).resolve().parent

def load(path):return json.loads(path.read_text())

def paired(row):
    ci=row['ci']
    return (f"{row['treatment']['success']}/{row['treatment']['trials']} vs {row['reference']['success']}/{row['reference']['trials']}",
            f"{100*row['paired_task_mean']:+.1f}", f"{100*ci[0]:+.1f} to {100*ci[1]:+.1f}")

def deliver():
    primary=load(ROOT/'verified.json');phase=load(QUEUE/'verified.json');confirmation=load(CONFIRM/'verified.json');amp=load(AMP/'verified.json')
    assert primary['physical_episodes']==1841 and phase['physical_episodes']==624 and confirmation['new_native_episodes']==320 and amp['count']==80
    core=load(ROOT/'primary_native.json')['comparisons'];other=load(ROOT/'extensions/report.json');q=load(QUEUE/'test/verified.json')['comparisons'];re=load(CONFIRM/'repeat/verified.json')['comparisons'];stock=load(CONFIRM/'stock/verified.json')['comparisons']
    estimates=[('Fixed timing, learned pacing vs normal speed (seed 11)',core['fixed-weighted11__fixed-normal__all']),('Geometric timing, learned pacing vs normal speed (seed 11)',core['geom-weighted11__geom-normal__all']),('Live pacing vs other-layout pacing schedule',other['donor']['comparisons']['live__donated__all']),('Own-policy coverage vs nominal-only training, first panel',stock['coverage__nominal__all']),('Coverage vs stock, first panel',stock['coverage__stock__all']),('Coverage vs nominal-only training, fresh confirmation',re['coverage__nominal__all']),('Coverage vs stock, fresh confirmation',re['coverage__stock__all']),('Actual command queue vs elapsed-time queue',q['queue_original__wall_original__all']),('Geometric vs fixed source collection under actual-queue timing',q['queue_geomfit__queue_fixedfit__all']),('Damped arm increments vs slower ordered plan, same pulse tape',amp['comparisons']['fixed-weighted11'])]
    rows=''.join('<tr><td>'+name+'</td>'+''.join('<td>'+v+'</td>'for v in paired(r))+'</tr>'for name,r in estimates)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><title>Can a robot learn when to slow its current motor plan?</title><style>body{max-width:1050px;margin:3rem auto;padding:0 1.2rem;color:#182733;font:16px/1.6 system-ui}h1{max-width:28ch;line-height:1.15}table{width:100%;border-collapse:collapse}td,th{text-align:right;padding:.5rem;border-bottom:1px solid #dadfe3}td:first-child,th:first-child{text-align:left}a{color:#135c70}</style><h1>Can a robot learn when to slow its current motor plan?</h1><p>A frozen two-camera robot policy issued ordered 20-command plans. A second learned policy could advance normally, consume half a command per physical tick, or pause for four ticks. All complete 20-tick intervals paid for exactly two planner calls. Official task success and named-target lifts were measured in LIBERO simulation. Each comparison below pairs complete episodes from the same native starting states.</p><table><tr><th>Physical comparison</th><th>Goals solved</th><th>Difference, pp</th><th>95% task-cluster interval, pp</th></tr>'''+rows+'''</table><p>Three paired rate-head seeds were used in the primary task. The later controls and replication use the frozen seed 11 motor and rate heads. The one-opportunity fork assay is scored separately from repeated, whole-episode pacing. Named bilateral lifts and total plan calls can be inspected alongside completion in the linked reports.</p><ul><li><a href="reader/index.html">Primary factorial and paired camera replays</a></li><li><a href="queue_correction/reader/index.html">Wall-time versus executed phase, with chronological clock traces</a></li><li><a href="confirmation/reader/index.html">Baseline and fresh independent confirmation of own-policy training</a></li><li><a href="amplitude/verified.json">Same-pulse amplitude control, all case-level effects</a></li><li><a href="heldout_single_event.json">Blinded single-event native score, all three fit seeds</a></li><li><a href="source_replay/index.html">Matched source manipulation footage</a></li><li><a href="archive_receipts.json">Corpus counts, links and cryptographic file digests</a></li></ul></html>'''
    (ROOT/'index.html').write_text(page)
    receipts=dict(physical_episodes=2865,groups={'core':1841,'queue':624,'stock_and_confirmation':320,'amplitude':80},core=sha(ROOT/'verified.json'),queue=sha(QUEUE/'verified.json'),queue_reader=sha(QUEUE/'reader_verified.json'),confirmation=sha(CONFIRM/'verified.json'),amplitude=sha(AMP/'verified.json'),core_manifest=sha(ROOT/'physical_manifest.json'),source='The original raw episodes reside in the corresponding branches directories on the study disk. This packet carries SHA-indexed case-level evidence, controller code, source tables, fitted weights and selected native replays. The externally collected single-opportunity fork corpus is a separate sample and is not counted in these 2865 deployments.')
    def work(rows):
        return dict(episodes=len(rows),controls=sum(r['steps']for r in rows),plans=sum(r['calls']for r in rows))
    qrows=[r for stage in ('shadow','train','validation','test') for a in load(QUEUE/stage/'verified.json')['rows'].values() for r in a]
    crows=list(load(CONFIRM/'stock/verified.json')['rows']['stock'].values())+[r for a in load(CONFIRM/'repeat/verified.json')['rows'].values() for r in a.values()]
    budgets={'core':dict(episodes=primary['physical_episodes'],controls=primary['physical_controls'],plans=primary['all_calls']),
             'queue':work(qrows),'stock_and_confirmation':work(crows),'amplitude':work(amp['rows'])}
    assert {k:v['episodes']for k,v in budgets.items()}==receipts['groups']
    receipts['native_work']=budgets
    receipts['total_controls']=sum(s['controls']for s in budgets.values())
    receipts['total_motor_plans']=sum(s['plans']for s in budgets.values())
    seal(ROOT/'archive_receipts.json',receipts)
    packets=[(ROOT/'pacing_evidence.zip','',primary['bundle']),(QUEUE/'queue_evidence.zip','queue_correction/',load(QUEUE/'reader_verified.json')['bundle']),(CONFIRM/'confirmation_evidence.zip','confirmation/',confirmation['bundle'])]
    path=ROOT/'all_pacing_evidence.zip';working=path.with_suffix('.part');members={}
    with zipfile.ZipFile(working,'w',zipfile.ZIP_DEFLATED,compresslevel=3)as out:
        def put(name,raw):
            assert name not in members;members[name]=hashlib.sha256(raw).hexdigest();out.writestr(name,raw)
        for base,prefix,digest in packets:
            assert sha(base)==digest
            with zipfile.ZipFile(base)as src:
                for name in src.namelist():put(prefix+name,src.read(name))
        for item in [ROOT/'index.html',ROOT/'archive_receipts.json',ROOT/'verified.json',CONFIRM/'verified.json',QUEUE/'reader_verified.json',AMP/'protocol.json',AMP/'verified.json',*[(AMP/'amplitude'/k)for k in ('collected.json','transport.jsonl','lock.json')]]:
            put(str(item.relative_to(ROOT)),item.read_bytes())
        for item in sorted(HERE.glob('*')):
            if item.is_file() and item.suffix in ('.py','.md'):put('final_source/'+item.name,item.read_bytes())
    with zipfile.ZipFile(working)as check:
        assert check.testzip()is None and len(check.namelist())==len(members)
        for name,digest in members.items():assert hashlib.sha256(check.read(name)).hexdigest()==digest
    working.replace(path);seal(ROOT/'final_verified.json',dict(raw_native_trajectories=2865,bundle_sha256=sha(path),bundle_bytes=path.stat().st_size,portable_members=len(members),manifest=sha(ROOT/'archive_receipts.json'),reader=sha(ROOT/'index.html')))

if __name__=='__main__':deliver()
