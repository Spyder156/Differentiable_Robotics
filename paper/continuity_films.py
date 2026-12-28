"""Render synchronized video from both directions of the measured mug-placement disagreement."""
import json
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from continuity_examples import H,mug_cases

OUT=H/'continuity_study'

def font(size,bold=False):
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'+name,size)


def render():
    OUT.mkdir(exist_ok=True)
    for row,arms in mug_cases():
        dest=OUT/(row['id']+'.mp4')
        maxn=max(len(v['rgb']) for v in arms.values());W=912;H0=374
        with subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H0}','-r','15','-i','pipe:0','-an','-c:v','libx264','-crf','20','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE) as process:
            for t in range(maxn+15):
                image=Image.new('RGB',(W,H0),'#102029');draw=ImageDraw.Draw(image)
                draw.text((12,5),f"Mug to left plate     |     Control {min(t,maxn-1)}",font=font(21,True),fill='#f3f0db')
                for i,(name,trace) in enumerate(arms.items()):
                    x=i*304+6
                    label={'adaptive':'Adaptive smoothing','ema':'Uniform smoothing','fixed8':'Fixed retry at +8'}[name]
                    draw.text((x+6,40),label,fill='#c0d9de',font=font(18))
                    n=len(trace['rgb']);j=min(t,n-1);v=Image.fromarray(trace['rgb'][j]).resize((250,250),Image.Resampling.BILINEAR)
                    image.paste(v,(x+21,68))
                    if t>=n-1:
                        msg='PLACED' if trace['ok'] else 'FAILED TO PLACE';color='#76e1b4' if trace['ok'] else '#ffad98'
                    elif t>=trace['tick']:msg=f"Retry issued at +{trace['delay']}";color='#f4d18c'
                    elif t>=31:msg='Waiting';color='#92c8de'
                    else:msg='Shared approach';color='#c0d9de'
                    draw.text((x+8,326),msg,font=font(17,True),fill=color)
                    jaw=abs(trace['q'][j,6]-trace['q'][j,7])*1000
                    draw.text((x+8,349),f'Jaw {jaw:.1f} mm',font=font(14),fill='#aab9bd')
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait():raise RuntimeError('Movie encoding failed')
        poster=OUT/(row['id']+'.jpg')
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss','2.2','-i',str(dest),'-frames:v','1',str(poster)],check=True)
        print(dest.name,dest.stat().st_size)


if __name__=='__main__':render()
