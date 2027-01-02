"""Build the paired native and compute report from verified numeric receipts."""
from pathlib import Path
import html,json,sys
import numpy as np
from verify import grade
def read(path):return json.loads(path.read_text())
def write(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=grade(root);rows=d['complete_cohorts'];path=root/'report';path.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    curves=[('stock','fixed','Stock ACT','#28436f'),('mixed','fixed','Causal mixer + fixed','#248273'),('turn','turn','Learned signed timing','#d35c35'),('turn','fixed','Signed weights + fixed','#8966ad')]
    for m,clock,label,c in curves:
        rr=[]
        for tag,x in rows.items():
            mode,seed,step,schedule=tag.split('_')
            if mode==m and schedule==clock and seed=='11' and int(step)<=24000:rr.append((int(step),x))
        for ax,key in zip(axes,('steps','time','mae')):
            ys=sorted(rr)
            xs=([x[0] for x in ys] if key!='time' else [x[1]['gpu_seconds']/3600 for x in ys])
            vals=[x[1]['validation']['arm_mae'] if key=='mae' else x[1]['solved'] for x in ys]
            ax.plot(xs,vals,'o-',color=c,label=label,alpha=.9,lw=1.8,ms=4)
    for i,ax in enumerate(axes):
        ax.set_xscale('log');ax.grid(alpha=.2);ax.set_xlabel('Training GPU hours' if i==1 else 'Optimizer updates')
        ax.set_ylabel('Expert-frame arm MAE' if i==2 else 'Native task successes out of 16')
        if i<2:ax.set_ylim(-.5,16.5)
    axes[-1].legend(fontsize=7,loc='best');fig.savefig(path/'curves.png',dpi=165);plt.close(fig)
    def table(headers,rr):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rr)+'</tbody></table>'
    native=[]
    for tag,r in sorted(rows.items(),key=lambda x:(int(x[0].split('_')[1]),int(x[0].split('_')[2]),x[0])):
        m,seed,step,schedule=tag.split('_')
        native.append([seed,step,m,schedule,f"{r['solved']}/16",*[r['suite'][s] for s in ('spatial','object','goal','10')],round(r['gpu_seconds']/3600,3),round(r['validation']['arm_mae'],3),f"{100*r['calls']/r['controls']:.2f}"])
    sec=[]
    for tag,x in d.get('wide',{}).items():sec.append([tag,f"{x['solved']}/40",f"{x['new32']}/32",*[x['by_suite'][s] for s in ('spatial','object','goal','10')]])
    costs=[]
    if (root/'parity/latency.json').exists():
        record=read(root/'parity/latency.json')
        for tag,x in record['profiles'].items():costs.append([tag,x['camera_pairs'],x['ordered_motor_calls'],x['controls'],f"{x['mean_ms']:.2f}",f"{x['p95_ms']:.2f}"])
    causal=[[x['seed'],x['steps'],x['condition'],x['reference'],x['wins'],x['losses'],round(x['paired_pp'],1),tuple(round(v,1) for v in x['task_cluster_interval_pp'])] for x in d['contrasts']]
    text='''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Stock ACT and causal motion timing</title><style>body{max-width:1140px;margin:40px auto;padding:0 18px;font:16px/1.45 system-ui;color:#192637}img{width:100%}table{font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:13px}td,th{padding:5px 9px;border-bottom:1px solid #e0e6eb;text-align:left}th{background:#ebf0f4}h1,h2{letter-spacing:-.02em}a{color:#196977}</style><h1>Stock ACT and causal motion timing</h1><p>Each policy learned from the same 300 public demonstrations, covering 39,319 native control ticks. The model selection protocol fixed all update counts before measured native goals were opened. Fifty-four disjoint demonstrations supplied the fixed sampler for 128 validation openings at each checkpoint. Eight instructions and two common initial states per instruction comprise each 16-start test. The longer tasks had no motor training demonstrations.</p><p>The published LeRobot 0.3.3 ACT conditional VAE uses a fully random ResNet18 and a compact transformer. The effective learnable parameter counts are 11,960,679 for stock, 12,085,863 for mixer with fixed timing, and 12,124,071 for the signed clock. All three models predict ordered 20-command chunks with the same padded L1 and KL objective. The fixed baseline receives stereo, measured robot and fingers, and the requested task ID. The history arms also mix nine causal stereo frames. The signed clock learns whether refreshing a chunk improves expert-command prediction. Its native policy opens exactly six times in each complete 60 controls. Episodes ending mid-block can spend different total calls.</p><img src="curves.png" alt="Comparison of native successes versus optimizer updates and training GPU hours, with expert-frame arm error"><h2>Whole-task goals</h2>'''
    text+=table(['Seed','Updates','ACT','Clock','Solved','Spatial /4','Object /4','Goal /4','Long /4','GPU h','Arm MAE','Calls /100 controls'],native)
    if sec:text+='<h2>All forty instructions on placement 24</h2><p>Eight layout-24 starts overlap the primary cohort. The added 32 instruction identities were registered before reading the 24,000-update results. Seeds use the same placements.</p>'+table(['Model / clock','All','Added','Spatial /10','Object /10','Goal /10','Long /10'],sec)
    text+='<h2>Within-start comparisons</h2><p>The signed and fixed clocks can also be compared on the identical trained motor. Paired intervals resample eight instruction identities, retaining their two placements. A zero-width interval when all eight task differences are zero describes this finite roster only.</p>'+table(['Seed','Updates','Policy','Reference','Wins','Losses','Difference pp','Task bootstrap 95% pp'],causal)
    if costs:text+='<h2>Inference on actual 256-pixel validation frames</h2><p>Each timed step synchronizes the GPU and includes preprocessing. The eager stock executor matches the native implementation. Deferred sensing computes the same commands and encodes stereo only when requesting a new chunk. These timings exclude simulation.</p>'+table(['Policy','Stereo calls','Generator calls','Controls','Mean ms','95th percentile ms'],costs)
    text+='<h2>Records</h2><p>Training-only CUDA event times include forward, backward and optimizer operations. Native simulations shared the 4090 during some source updates. Setup, source decoding and validation are timed separately from training. All public camera, command and instruction normalizers came from source episodes only.</p><p><a href="../results.json">Paired numeric results</a> · <a href="../protocol.json">Original protocol</a> · <a href="../extended_protocol.json">Compute endpoints</a> · <a href="../cpu_parity.json">Stock implementation parity</a> · <a href="../parity/exposures_11_24000.json">Source exposure</a></p></html>'
    (path/'index.html').write_text(text)
if __name__=='__main__':write(Path(sys.argv[1]))
