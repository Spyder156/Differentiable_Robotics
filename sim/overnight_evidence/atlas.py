"""First three source-fitted axes of full signed turn vectors, linked to real camera views."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from bank import R
from packed_bank import Bank
from observer import Observer
from tangent_retrieval import scenarios
from train import savejson

PAGE='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Cross-object turn atlas</title><style>*{box-sizing:border-box}body{margin:0;background:#faf9f5;color:#1a2928;font:16px/1.5 system-ui}main{max-width:1180px;padding:28px 20px;margin:auto}h1{letter-spacing:-.045em;font-size:clamp(32px,4.5vw,52px);margin:0}p{max-width:81ch}select{font:inherit;padding:6px;border:1px solid #8ba49c;border-radius:5px}label{display:inline-block;margin:0 10px 8px 0}.grid{display:grid;grid-template-columns:minmax(300px,2fr) minmax(240px,1fr);gap:18px}canvas{background:white;width:100%;height:auto;border:1px solid #c8d5ce}#space{touch-action:none;cursor:crosshair}.teal{color:#007f68}.ochre{color:#a34f13}a{color:#075f62}figure{margin:0}figcaption,small{font-size:13px;color:#486059}#status{min-height:3em}@media(max-width:760px){.grid{grid-template-columns:1fr}}</style><main><a href="../reader/index.html">Paired camera reader</a><h1>Cross-object turn atlas</h1><p>Each point is the signed change of direction of one observed embedding trajectory, measured across a 400 ms window centered on the reference lift. Its color identifies <b class="teal">stable acquisition</b> or <b class="ochre">failure</b>. Drag to rotate. Select a point to inspect its exterior and wrist images.</p><label>Representation <select id="rep"></select></label><label>Population <select id="split"><option value="newtask">Held-out instructions</option><option value="newlayout">New layouts</option></select></label><label>Target <select id="object"></select></label><label>Physical condition <select id="mode"></select></label><div class="grid"><figure><canvas id="space" width="730" height="510"></canvas><figcaption id="basis"></figcaption></figure><section><h2 id="title"></h2><canvas id="sample" width="288" height="96"></canvas><small>Exterior at close · exterior at lift · wrist at lift</small><p id="status"></p><select id="rel" aria-label="Other execution from the same command group"></select><p id="coord"></p></section></div><p>The axes come from training trajectories only and remain fixed across both evaluations. The retrieval study uses every coordinate and excludes the query object family, task instruction and command tape from the source gallery. Apparent separation in a three-axis projection is descriptive.</p></main><script src="atlas.js"></script><script>
const $=k=>document.getElementById(k),a=window.ATLAS,cv=$('space'),c=cv.getContext('2d');let az=.15,el=.2,selected=0,shown=[],drag=null,images={};Object.keys(a.axes).forEach(k=>$('rep').add(new Option(a.axes[k].label,k)));for(let k of ['object','mode']){let el=$(k);el.add(new Option('All',''));[...new Set(a.points.map(v=>v[k]))].sort().forEach(o=>el.add(new Option(o.replaceAll('_',' '),o)))}function coords(){const k=$('rep').value;return a.points.map((v,i)=>{let p=v[k];if(!p)return null;let [x,y,z]=p;const xx=x*Math.cos(az)+z*Math.sin(az),zt=-x*Math.sin(az)+z*Math.cos(az);return [xx,y*Math.cos(el)-zt*Math.sin(el),zt*Math.cos(el)+y*Math.sin(el)]})}
function draw(){const k=$('rep').value;const pts=coords();const ids=a.points.map((v,i)=>i).filter(i=>pts[i]&&a.points[i].split===$('split').value&&(!$('object').value||a.points[i].object===$('object').value)&&(!$('mode').value||a.points[i].mode===$('mode').value));if(!ids.includes(selected))selected=ids[0];c.clearRect(0,0,730,510);shown=[];if(!ids.length){$('status').textContent='No valid observed turn in this subset.';return}const lim=a.axes[k].limit;for(const i of ids){const [x,y,z]=pts[i];shown.push({i,x:365+300*x/lim,y:250-210*y/lim,z})}const group=a.points[selected].group,H=shown.filter(v=>a.points[v.i].group===group);if(H.length>1){const base=H.find(v=>a.points[v.i].mode==='nominal')||H[0];c.strokeStyle='#b1bcb5';c.lineWidth=1;H.forEach(b=>{c.beginPath();c.moveTo(base.x,base.y);c.lineTo(b.x,b.y);c.stroke()})}shown.sort((x,y)=>x.z-y.z).forEach(p=>{const is=p.i===selected,member=a.points[p.i].group===group;c.globalAlpha=member?1:.45;c.fillStyle=a.points[p.i].held?'#007f68':'#aa5a21';c.beginPath();c.arc(p.x,p.y,is?7:member?5:3.5,0,7);c.fill();if(is){c.strokeStyle='#172922';c.lineWidth=2;c.stroke()}});c.globalAlpha=1;const b=a.points[selected];$('basis').textContent=ids.length+' executions shown · first three axes explain '+(100*a.axes[k].explained).toFixed(1)+'% of source variation in the normalized '+a.axes[k].width+'-coordinate turn vector.';$('title').textContent=b.object.replaceAll('_',' ');$('status').textContent=b.instruction+' · '+b.mode+' · init '+b.init+' · stable grasp '+(b.held?'yes':'no')+' · peak rise '+b.mm.toFixed(1)+' mm.';$('coord').textContent='PC coordinates '+b[k].map(t=>t.toFixed(3)).join(', ');const page=Math.floor(selected/72),pos=selected%72;let im=images[page];function thumb(){let s=$('sample').getContext('2d');s.drawImage(im,(pos%3)*288,Math.floor(pos/3)*96,288,96,0,0,288,96)}if(!im){im=new Image();images[page]=im;im.onload=()=>draw();im.src='camera_'+page+'.webp'}else if(im.complete&&im.naturalWidth)thumb();const rr=$('rel');rr.innerHTML='';a.points.forEach((u,j)=>{if(u.group===group&&u[k])rr.add(new Option(u.mode,j))});rr.value=selected}
for(const id of ['rep','split','mode','object'])$(id).onchange=draw;$('rel').onchange=()=>{selected=+$('rel').value;$('mode').value='';draw()};cv.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY,az,el,moved:false};cv.setPointerCapture(e.pointerId)};cv.onpointermove=e=>{if(!drag)return;let x=e.clientX-drag.x,y=e.clientY-drag.y;if(Math.abs(x)+Math.abs(y)>3){drag.moved=true;az=drag.az+x*.009;el=drag.el+y*.009;draw()}};cv.onpointerup=e=>{if(!drag)return;if(!drag.moved){const r=cv.getBoundingClientRect(),x=(e.clientX-r.left)*730/r.width,y=(e.clientY-r.top)*510/r.height;const nearest=shown.slice().sort((a,b)=>Math.hypot(x-a.x,y-a.y)-Math.hypot(x-b.x,y-b.y))[0];if(nearest)selected=nearest.i}drag=null;draw()};draw()</script></html>'''


def main():
    out=R/"atlas";out.mkdir(exist_ok=True);bank={k:Bank(k,"cuda") for k in ("train","newlayout","newtask")}
    points=[];axes={};images=[]
    for split in ("newlayout","newtask"):
        b=bank[split]
        for j,r in enumerate(b.rows):
            with np.load(R/"data"/split/(r["id"]+".npz")) as f:
                ticks=f["ticks"];close=int(f["ref_close"]);lift=int(f["ref_lift"]);ic=np.argmin(np.abs(ticks-close));il=np.argmin(np.abs(ticks-lift))
                rgb=f["rgb"];wr=f["wrist"];target=int(f["truth_target"]);z=f["truth_positions"][:,target,2]-f["truth_z0"][target]
                points.append(dict(id=r["id"],group=r["group"],task=r["task_name"],init=r["init"],mode=r["mode"],split=split,object=str(f["truth_objects"][target]),
                                  instruction=str(f["language"]),held=bool(b.outcomes[j,b.targets[j]]),mm=float(z.max()*1000)))
                pictures=[Image.fromarray(k).resize((96,96),Image.Resampling.LANCZOS) for k in (rgb[ic],rgb[il],wr[il])]
                strip=Image.new("RGB",(288,96))
                for k,p in enumerate(pictures):strip.paste(p,(96*k,0))
                images.append(strip)
    for j in range(0,len(images),72):
        im=Image.new("RGB",(864,2304))
        for i,v in enumerate(images[j:j+72]):im.paste(v,(288*(i%3),96*(i//3)))
        im.save(out/("camera_"+str(j//72)+".webp"),format="WEBP",quality=84,method=4)
    for mode,label in [("raw","Frozen two-camera DINO"),("causal_all","Causal enriched token"),("prefix_all","Observed-prefix enriched token")]:
        vectors={};mask={}
        net=None
        if mode!="raw":
            ck=torch.load(R/"observers_unpaired"/(mode+"_s11.pt"),map_location="cpu",weights_only=True)
            net=Observer(mode).cuda().eval();net.load_state_dict(ck["state"])
        for split,b in bank.items():
            if net is None:
                coords=[];ok=[]
                for r in b.rows:
                    with np.load(R/"turns/raw"/split/(r["id"]+".npz")) as f:
                        coords.append(f["turn"][2]);ok.append(bool(f["valid"][2]))
                vv=np.asarray(coords);ok=np.array(ok)
            else:
                vv,_,ok=scenarios(b,net);vv=vv[:,2];ok=ok[:,2]
            x=torch.nn.functional.normalize(torch.tensor(vv,dtype=torch.float32,device="cuda"),dim=-1)
            vectors[split]=x;mask[split]=ok
        tr=vectors["train"][torch.as_tensor(mask["train"],device="cuda")]
        ctr=tr.mean(0);tr=tr-ctr;torch.manual_seed(919)
        _,_,v=torch.pca_lowrank(tr,q=8,niter=5,center=False);v=v[:,:3]
        for j in range(3):
            if v[v[:,j].abs().argmax(),j]<0:v[:,j]=-v[:,j]
        pc=tr@v;explained=float(pc.square().sum()/tr.square().sum());lim=float(torch.linalg.norm(pc,dim=1).max())*1.1
        width=tr.shape[-1];axes[mode]=dict(label=label,width=width,explained=explained,limit=lim)
        np.savez_compressed(out/(mode+"_basis.npz"),mean=ctr.cpu().numpy(),vectors=v.cpu().numpy())
        start=0
        for split in ("newlayout","newtask"):
            xyz=((vectors[split]-ctr)@v).cpu().numpy().round(6)
            for j,p in enumerate(xyz):points[start+j][mode]=p.tolist() if bool(mask[split][j]) else None
            start+=len(xyz)
    (out/"atlas.js").write_text("window.ATLAS="+json.dumps(dict(points=points,axes=axes),separators=(",",":"))+";")
    (out/"index.html").write_text(PAGE)
    savejson(out/"receipt.json",dict(training_rows=bank["train"].N,displayed=len(points),axes=axes,selection="all held-out rows with a valid signed turn"))
    (R/"atlas.complete").touch()


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
