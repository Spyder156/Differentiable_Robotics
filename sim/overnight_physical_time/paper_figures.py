"""Make standalone publication figures with actual native camera frames and full-space readouts."""
from pathlib import Path
import json,sys,textwrap
import numpy as np
from PIL import Image,ImageDraw,ImageFont

BG='#fcfbf6';INK='#16312d';MUT='#4e635b';G='#167663';O='#b65b37';BLUE='#25558c'
def font(size,bold=False,serif=False):
    family='DejaVuSerif' if serif else 'DejaVuSans'
    for name in [Path('/usr/share/fonts/truetype/dejavu')/(family+('-Bold' if bold else '')+'.ttf'),Path('/usr/local/share/fonts')/(family+'.ttf')]:
        if name.exists():return ImageFont.truetype(str(name),size=size)
    return ImageFont.load_default(size=size)

def text(d,x,y,s,size=19,color=INK,bold=False,serif=False):d.text((x,y),s,font=font(size,bold,serif),fill=color,stroke_width=0)
def base(w,h):im=Image.new('RGB',(w,h),BG);return im,ImageDraw.Draw(im)
def save(im,out,tag):im.save(out/(tag+'.png'),optimize=True);im.save(out/(tag+'.pdf'),'PDF',resolution=150)
def photograph(im,img,x,y,size):im.paste(Image.fromarray(img).resize((size,size),Image.Resampling.LANCZOS),(x,y))
def trace(r,arm,id):
    with np.load(r/'native'/arm/(id+'.npz')) as f:
        return {k:f[k] for k in ['rgb','frames','steps','success','launch','task_name']}
def camera_grid(root,out):
    A='physical_turn_11_dynamic';B='physical_turn_11_duration_draw';records=[]
    for p in sorted((root/'native'/A).glob('*.npz')):
        with np.load(p) as a,np.load(root/'native'/B/p.name) as b:
            records.append((p.stem,bool(a['success']),bool(b['success'])))
    assert len(records)==80
    labels=[(True,False,'Geometric clock alone reached the goal'),(False,True,'Duration draw alone reached the goal'),
            (True,True,'Both clocks reached the goal'),(False,False,'Both clocks reached the horizon')]
    im,d=base(1800,1230);text(d,44,24,'What changes when only the clock changes?',46,serif=True)
    text(d,46,92,'Same motor weights, physical start and two action-sequence launches per complete 12 controls. Seed 11.',23,MUT)
    used=[]
    for j,(left,right,label) in enumerate(labels):
        matches=sorted(k for k,a,b in records if a==left and b==right);x=40+(j%2)*880;y=149+(j//2)*493
        d.rounded_rectangle((x,y,x+850,y+474),radius=14,outline='#bdc7bb',fill='#fffef9',width=2)
        text(d,x+15,y+12,label,24,bold=True)
        if not matches:text(d,x+15,y+62,'No matching case in the registered cohort.',18);continue
        key=matches[0];used.append(key);a=trace(root,A,key);b=trace(root,B,key)
        instruction=str(a['task_name']).replace('_',' ');wrapped=textwrap.wrap(key+' · '+instruction,83)
        for z,line in enumerate(wrapped[:2]):text(d,x+15,y+50+21*z,line,15,MUT)
        short=min(int(a['steps']),int(b['steps']));shared=[0,short//3,2*short//3]
        for jrow,(h,name,col) in enumerate([(a,'Geometric',G),(b,'Duration',O)]):
            yy=y+110+jrow*158
            text(d,x+15,yy+37,name,19,col,True);text(d,x+15,yy+67,'goal' if h['success'] else 'horizon',16,MUT)
            for n,t in enumerate(shared+[int(h['steps'])]):
                idx=max(0,int(np.searchsorted(h['frames'],t,'right')-1));xx=x+150+n*166
                photograph(im,h['rgb'][idx],xx,yy,124)
                text(d,xx,yy+124,('endpoint ' if n==3 else 'control ')+str(int(h['frames'][idx])),14,MUT)
        cuts1=set(map(int,a['launch']));cuts2=set(map(int,b['launch']));different=sorted(t for t in cuts1^cuts2 if t<short)
        note='First different launch at control '+str(different[0]) if different else 'Identical launch times throughout the common prefix'
        text(d,x+15,y+438,note+' · '+str(len(matches))+' of 80 in this outcome class',16,INK)
    text(d,45,1150,'One case per outcome class. The first alphanumeric case ID represents each class. Intermediate columns share elapsed control time.',19,MUT)
    text(d,45,1184,'Every displayed image is a recorded external simulator camera frame. Endpoint time can differ after the policies diverge.',18,MUT)
    save(im,out,'same_motor_native_pairs')
    return used

def visual_geometry(root,out):
    js=(root/'reader/geometry.js').read_text();info=json.loads(js[len('window.trajectoryGeometry='):-2]);case=info['cases'][0]
    p=root/'legacy_tapes/native/fixed_11_fixed'/(case['id']+'.npz')
    with np.load(p) as f:images=f['rgb'];frames=f['frames']
    im,d=base(1590,830);text(d,41,20,'Identical time should produce a single visual state',42,serif=True)
    text(d,45,86,'One frozen camera tape · '+case['task'].replace('_',' '),22,MUT)
    cols=['Actual camera','Raw camera features','Original revised path','Physical-time revised path'];w=[255,380,380,380];xx=[50,325,730,1130]
    for k,label in enumerate(cols):text(d,xx[k],143,label,20,INK,True)
    for row,seq in enumerate([case['seq'][0],case['seq'][next(i for i,r in enumerate(case['seq']) if r[0]>=48)]]):
        tick,bends=seq[:2];yp=197+row*245;idx=max(0,int(np.searchsorted(frames,tick,'right')-1));photograph(im,images[idx],50,yp,177)
        text(d,50,yp+184,'Control '+str(tick)+'  ·  '+f'{.05*tick:.2f} s',17,MUT)
        starts=[np.asarray(seq[2+v],float) for v in (0,1,3)];starts=[a-a[:1] for a in starts]
        M=np.array([[.77,.06],[-.1,.92],[.63,-.38]]);arr=[s@M for s in starts];allxy=np.concatenate(arr);ranges=max(.02,np.max(np.ptp(allxy,axis=0)));center=(allxy.max(0)+allxy.min(0))/2
        for col,(v,line,color) in enumerate(zip((0,1,3),arr,(MUT,O,G)),1):
            x=xx[col];d.rounded_rectangle((x,yp,x+356,yp+176),radius=5,fill='#eff3ec')
            pts=line-center;pts[:,1]*=-1;pts=(pts*(142/ranges)+np.array([x+178,yp+88])).tolist();pts=[tuple(v) for v in pts]
            d.line(pts,fill=color,width=4)
            for n,(a,b) in enumerate(pts):
                rad=5 if n==len(pts)-1 else 3;d.ellipse((a-rad,b-rad,a+rad,b+rad),fill=color if n==len(pts)-1 else BG,outline=color,width=2)
            text(d,x,yp+185,'Full-space bend  '+f'{bends[v]:.3f}',19,color,True)
    text(d,45,704,'Top: exactly the same RGB, prior action, measured state and timestamp occupy the eight historical input slots.',19,MUT)
    text(d,45,740,'Bottom: the same episode after 48 real controls. Every trace uses one common source-fitted basis and per-row scale.',19,MUT)
    text(d,45,776,'Bend is computed in all 2,304 coordinates. This two-dimensional view shows an oblique projection of the first three source components.',17,MUT)
    save(im,out,'stationary_and_moving_geometry');return case['id']
def main(root):
    out=root/'publication';out.mkdir(exist_ok=True);g=visual_geometry(root,out);p=camera_grid(root,out)
    (out/'selection.json').write_text(json.dumps(dict(geometry_source=g,example_ids=p,selection='First alphanumeric ID in each prespecified outcome class; full panel counts accompany all examples.'),indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
