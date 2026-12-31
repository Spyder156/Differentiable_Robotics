"""Local decision brief linking both full-size native tests and the matched miniature."""
from pathlib import Path
import argparse,base64,io,json
import numpy as np
from PIL import Image


def read(p):return json.loads(p.read_text())
def picture(a):
    f=io.BytesIO();Image.fromarray(a).save(f,format='JPEG',quality=85)
    return 'data:image/jpeg;base64,'+base64.b64encode(f.getvalue()).decode()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);r=parser.parse_args().root
    enc=r.parent/'attention_inertia';expert=r.parent/'attention_expert';mini=r/'internal'
    e=read(enc/'native_scores.json');a=read(expert/'native_scores.json');m=read(mini/'native_scores.json')
    css='''body{max-width:980px;margin:40px auto;padding:0 20px 50px;background:#fbfaf6;color:#173237;font:17px/1.5 system-ui}h1,h2{font-family:Georgia,serif;line-height:1.08}h1{font-size:clamp(34px,6vw,60px)}h2{font-size:30px;margin-top:35px}table{border-collapse:collapse;width:100%}th,td{text-align:right;padding:7px 9px;border-bottom:1px solid #c7d3ce}th:first-child,td:first-child{text-align:left}.b{border-left:4px solid #348579;background:#eaf2ed;padding:13px 18px}.gallery{display:grid;grid-template-columns:120px repeat(3,1fr);align-items:center;gap:6px}.v{display:flex}.v img{width:50%}a{color:#03676c}small{color:#547074}.nav{display:flex;gap:22px;flex-wrap:wrap}'''
    html=f'<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Does motion history improve the next robot plan?</title><style>{css}</style><h1>Does motion history improve the next robot plan?</h1><p>A robot sees the same scene from two cameras and receives a goal. We ask whether the direction its internal representation has been moving can help choose the next ten arm and gripper commands. Every policy here executes eight commands before its next query. This isolates action quality at a common replanning cadence.</p><div class=nav><a href="index.html">Observed history and ordered action visualization</a><a href="internal/index.html">Synchronized physical replay</a></div>'
    html+='<h2>Full-size π0.5 action expert</h2><p>Three equally sized trainable adapters condition the released velocity field throughout denoising. They receive a repeated current observation, the latest state from an ordered history, or its full signed change of direction. All three use actual measured pose, finger state, previous commands, instruction and both cameras. Training used the same 864 source windows, with 132 separate validation windows; the three source training seeds were fitted and seed 11 was deployed.</p>'
    html+='<table><tr><th>Native group</th><th>Stock</th><th>Current observation</th><th>History state</th><th>Signed turn</th></tr>'
    for key,title in [('source','Source instructions'),('held','Excluded from adapter fit'),('all','All starts')]:
        v=a['results'][key];html+=f'<tr><td>{title}</td>'+''.join(f"<td>{v['arms'][x]['goals']}/{v['n']}</td>" for x in ('stock','current','state','turn'))+'</tr>'
    html+='</table>'
    d=a['results']['all']['arms']['turn'];lo,hi=d['paired']['interval95_pp']
    html+=f"<p class=b>Relative to stock, the signed-turn adapter gained {d['rescued']} physical starts and lost {d['lost']}. The task-clustered success difference was {d['paired']['mean_pp']:+.1f} percentage points [{lo:+.1f}, {hi:+.1f}]. The excluded-instruction designation applies to the adapter; the released motor had prior LIBERO training.</p>"
    modes=['stock','current','state','turn']
    html+='<table><tr><th>Native query cost</th><th>Stock</th><th>Current observation</th><th>History state</th><th>Signed turn</th></tr>'
    for field,label in [('median_motor_ms','Foundation motor'),('median_observer_ms','Additional observation encoder')]:
        html+=f'<tr><td>{label}</td>'+''.join(f"<td>{np.median([case['arms'][mode][field] for case in a['cases']]):.1f} ms</td>" for mode in modes)+'</tr>'
    html+='</table><small>Median over the 80 per-start medians, excluding the first query of each rollout. The stock motor already includes its own image processing.</small>'
    examples={}
    for row in sorted(a['cases'],key=lambda v:v['key']):
        by=row['arms'];delta=int(by['turn']['goal'])-int(by['stock']['goal'])
        if delta:examples.setdefault('Turn succeeds, stock misses' if delta>0 else 'Stock succeeds, turn misses',row)
    if not examples:examples['First registered start']=a['cases'][0]
    for label,row in examples.items():
        key=row['key'];html+=f"<h3>{label}</h3><p>{key.replace('_',' ')}. Each tile pairs exterior and wrist cameras. Columns use the same native control tick for all policies.</p>"
        data={}
        for arm in modes:
            path=expert/'native'/f'{key}_{arm}.npz'
            if not path.exists():path=expert/'native'/read(path.with_suffix('.alias'))['source']
            with np.load(path) as z:data[arm]=[z['front'],z['wrist'],z['ticks']]
        last=min(int(v[2][-1]) for v in data.values());times=[0,(last//16)*8,last]
        html+='<div class=gallery><span></span>'+''.join(f'<b>Tick {t}</b>' for t in times)
        for arm in modes:
            f,w,ticks=data[arm];html+=f'<b>{arm}</b>'
            for t in times:
                pos=np.searchsorted(ticks,t,side='right')-1;html+='<div class=v>'+''.join(f'<img alt="{k} camera" src="{picture(v[pos])}">' for k,v in [('exterior',f),('wrist',w)])+'</div>'
        html+='</div>'
    html+='<h2>Changing the camera encoder</h2><p>The released motor also supplied proposals to an observation-conditioned refiner. We compared a frozen INERTIA camera against a jointly tuned camera at the same test starts.</p>'
    ax=e['results']['all'];v=e['results']['held'];html+=f"<p class=b>Stock completed {ax['arms']['stock']['goals']}/{ax['n']}, frozen INERTIA {ax['arms']['frozen']['goals']}/{ax['n']}, and the jointly tuned camera {ax['arms']['joint']['goals']}/{ax['n']}. Both stock-to-joint gains came on two starts of the same long instruction. The 15 adapter-excluded starts gave {v['arms']['stock']['goals']}, {v['arms']['frozen']['goals']} and {v['arms']['joint']['goals']} completions, respectively.</p>"
    html+='<h2>Training inside the miniature action expert</h2><p>These attention passes enter before the two inherited action-transformer blocks. All three motor seeds received 2,400 matched updates. All methods start from the same identities, and the three seeds share the same physical initial states.</p>'
    g=m['task_strata']['all'];n=g['two_vs_one']['n'];scores=[g['continue_vs_parent']['goals'][1],g['continue_vs_parent']['goals'][0],g['one_vs_continue']['goals'][0],g['two_vs_continue']['goals'][0]]
    html+='<table><tr><th>Warm parent</th><th>Current-only continuation</th><th>One motion pass</th><th>Two motion passes</th></tr><tr>'+''.join(f'<td>{v}/{n}</td>' for v in scores)+'</tr></table>'
    html+='<p><a href="internal/index.html">Replay both cameras and inspect the paired outcomes by instruction exposure</a>. <a href="../attention_expert/native_scores.json">Full-size action expert raw scores</a>. <a href="../attention_inertia/native_scores.json">Camera encoder raw scores</a>.</p>'
    geometry=r/'selector/imitation/complete.json'
    if geometry.exists():
        measurement=read(geometry)['splits']['validation'];d=measurement['position']
        html+=f"<h2>A turn needs a common readout</h2><p>On {measurement['windows']} source validation windows spanning {measurement['tasks']} instructions, the median signed-tangent-change magnitude across three different transformer slots was {d['relative_bend']['median']:.2f} with real motion. Repeating the same image in all three slots produced {d['repeated_same_image_relative_bend']['median']:.2f}. Reading three successive observed histories from the same final slot instead gave {d['common_bend']['median']:.2f} with real motion and exactly {d['repeated_same_image_common_bend']['max']:.0f} for every stationary sequence. This separates position effects from visual change before attaching a cutter. <a href='selector/time_geometry.html'>See the time-coordinate evidence</a>.</p>"
    (r/'results.html').write_text(html)
if __name__=='__main__':main()
