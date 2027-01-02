"""Create a separate final-trajectory logging overlay; original frozen producer files stay intact."""
import hashlib,json,shutil
from pathlib import Path
root=Path('/workspace/standard_act');output=root/'capture/code'
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def substitute(s,old,new):assert s.count(old)==1,old;return s.replace(old,new)
receipt={}
for file,expected in [('physical.py','b99326662c9aaeeb1fb82c56795a87d2d2f953eb22b51d6c1305c0d0a7e670b2'),('engine.py','877cf6c817b5db2933c3cf0e549af94a02de282abd834748fd7c895deae31d2e')]:
    s=(root/'code'/file).read_text();assert digest(s)==expected,(file,digest(s))
    if file=='physical.py':
        s=substitute(s,'from sim_client import Sim','from sim_client import Sim\nimport trace_capture')
        s=substitute(s,"dump(R/'profiles/renderer_warm.json'","dump(R/'profiles/renderer_warm_final_capture.json'")
        s=substitute(s,'Sim(33700+i,','Sim(33720+i,')
        s=substitute(s,"f'sim{i}.log'","f'capture_sim{i}.log'")
        key='            motor_p=m.states(win,route=False) if m.geometric else None'
        s=substitute(s,key,key+"""
            if m.geometric and stage==2 and role in trace_capture.ROLES:
                for i in sense:
                    if trace_capture.active(tr[i],role,stage):
                        j=sense_index[i];trace_capture.record(tr[i],pst[j:j+1],tick)""")
        key="                        opened=common_noise(x['case']['noise'],stage,tick,'hazard')"
        s=substitute(s,key,"                        if '_capture' in x:x['_capture']['logits'][-1]=float(logit)\n"+key)
        key="            if tick%12==0:x['film'].append("
        s=substitute(s,key,"            if '_capture' in x:trace_capture.camera(x,tick)\n"+key)
        s=substitute(s,'    return tr\n','        trace_capture.save_trace(x,role,p)\n    return tr\n')
    else:
        s=substitute(s,"        for j,step in enumerate(schedule):","        import trace_capture\n        trace_capture.preflight(test,ens,pool)\n        for j,step in enumerate(schedule):")
        key='        for j,step in enumerate(schedule):\n'
        s=substitute(s,key,key+"""            if j<2 and (R/'profiles'/f'source_{step}.ready').exists():
                assert len(list((R/'runs/source').glob(f'*/{step}/*.json')))==120
                assert len(list((R/'runs/held').glob(f'*/{step}/*.json')))==240
                continue
""")
    (output/file).write_text(s);receipt[file]=dict(original=expected,overlay=digest(s))
for file in ('trace_capture.py','install_capture.py'):receipt[file]=digest((output/file).read_text())
(output/'capture_runtime_receipt.json').write_text(json.dumps(receipt,indent=2))
