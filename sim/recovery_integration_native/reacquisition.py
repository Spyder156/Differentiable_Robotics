"""Distinguish a visually plausible open/lift gesture from genuine subsequent reacquisition."""
import argparse
import json
from pathlib import Path
import numpy as np

def audit(a,fork):
    nt=int(a['steps']);obj=int(a['truth_target']);g=a['truth_grasp'][:,obj];z=a['truth_rise'][:,obj]
    touch=a['truth_touch'][:,obj].any(-1);actions=a['a'];q=a['q']
    if fork<0 or fork>=nt:return dict(eligible=False)
    end=min(fork+8,nt);grip=actions[fork:end,6];reached=np.flatnonzero(~g[fork:])+fork
    released=None
    for tick in reached:
        if tick+1<=nt and not g[tick+1]:released=int(tick);break
    reacquired=None;lift=None
    if released is not None:
        at=np.flatnonzero(g[released+2:])+released+2
        if len(at):
            reacquired=int(at[0]);valid=np.flatnonzero(g[reacquired:]&(z[reacquired:]>.025))+reacquired
            if len(valid):lift=int(valid[0])
    late_close=np.flatnonzero((actions[:,6]>0)&(np.r_[-1,actions[:-1,6]]<=0)&(np.arange(nt)>=fork+8))
    lastq=min(end,len(q)-1)
    return dict(eligible=True,initial_bilateral=bool(g[fork]),initial_held25=bool(g[fork]and z[fork]>.025),
        prefix_close_commands=int((grip>0).sum()),prefix_open_commands=int((grip<0).sum()),
        hand_dz_first8_mm=float((q[lastq,2]-q[fork,2])*1000),release=release_or_null(released),
        subsequent_first_close=None if not len(late_close)else int(late_close[0]),second_bilateral=reacquired,
        second_lift25=lift,subsequent_touch=bool(touch[min(fork+8,nt):].any()),terminal_goal=bool(a['success']))
def release_or_null(value):return None if value is None else int(value)
def main(root,phase):
    proto=json.loads((root/'protocol.json').read_text());results=[]
    for row in proto["rows"]:
        if row["split"]!=phase:continue
        rid=row["id"];parent=root/phase/("branches"if phase=="source"else"sealed")
        for stage in ("early","late"):
            stages=[("carry",parent/(rid+"_carry.npz")),(stage+"_refresh",parent/(rid+"_"+stage+"_refresh.npz")),
                    (stage+"_retry",parent/(rid+"_"+stage+"_retry.npz"))]
            if phase=="test":stages.append((stage+"_active",root/"intent/test"/(stage+"_active")/(rid+".npz")))
            for name,path in stages:
                with np.load(path)as a:
                    fork=int(a[stage]);out=audit(a,fork)
                results.append(dict(id=rid,stage=stage,method=name,**out))
    summary={}
    for row in results:
        if not row['eligible']:continue
        for subset in ('all','initially_bilateral'if row['initial_bilateral']else'initially_no_bilateral'):
            k=row['stage']+'/'+row['method']+'/'+subset
            acc=summary.setdefault(k,dict(n=0,reacquired=0,reacquired_and_held25=0,completed=0))
            acc['n']+=1;acc['reacquired']+=row['second_bilateral']is not None;acc['reacquired_and_held25']+=row['second_lift25']is not None;acc['completed']+=row['terminal_goal']
    dest=root/(phase+'_reacquisition.json');dest.write_text(json.dumps(dict(definition='After the supplied fork, require two consecutive true simulator samples without a bilateral target grasp, then a later bilateral grasp, then target lift >25 mm while actually held.',summary=summary,rows=results),indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items()if k.endswith('/all')}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=['source','test']);a=p.parse_args();main(a.root,a.phase)
