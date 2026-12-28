"""Export a matched pair with both cameras, full applied controls and full-space turn timing."""
from pathlib import Path
import argparse,hashlib,subprocess
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from film import decode,pca

def replay(a,b,out,kind):
    rows=[decode(f,kind) for f in (a,b)]
    rec=rr.RecordingStream('Mecka · Learned robot timing')
    layout=bp.Blueprint(bp.Vertical(
        bp.Horizontal(*[bp.Spatial2DView(origin='/'+n+'/exterior',name=n+' exterior') for n in ('A','B')]),
        bp.Horizontal(*[bp.Spatial3DView(origin='/'+n+'/pose',name=n+' physical path') for n in ('A','B')]),
        bp.Horizontal(*[bp.TimeSeriesView(origin='/'+n+'/signals',name=n+' issued plans and applied commands') for n in ('A','B')]),
        row_shares=[4,3,2]),collapse_panels=True)
    tmp=out.with_name(out.stem+'.part.rrd')
    rec.save(tmp,default_blueprint=layout);rec.send_blueprint(layout)
    for n,row,path in zip(('A','B'),rows,(a,b)):
        p='/'+n
        rec.log(p+'/source',rr.TextDocument('## '+path.stem+'\n'+row['goal']+'\n\nNative success '+str(row['result'])+
            '\n\nArchive SHA-256 '+hashlib.sha256(path.read_bytes()).hexdigest()),static=True)
        for i,t in enumerate(row['ticks']):
            rec.set_time('control',sequence=int(t));rec.log(p+'/exterior',rr.Image(row['rgb'][i]).compress(jpeg_quality=89))
            if row['wrist'] is not None:rec.log(p+'/wrist',rr.Image(row['wrist'][i]).compress(jpeg_quality=89))
        pos=row['q'][:,:3];cuts=list(row['cuts'])+[len(pos)]
        for j,(s,e) in enumerate(zip(cuts,cuts[1:])):
            rec.set_time('control',sequence=int(s));rec.log(p+'/pose/issues/'+str(j),rr.Points3D(pos[s:s+1],radii=.003))
            for t in range(s,e,3):
                rec.set_time('control',sequence=t);rec.log(p+'/pose/chunk_'+str(j),rr.LineStrips3D([pos[s:t+1]],radii=.0015))
                rec.log(p+'/pose/hand',rr.Points3D(pos[t:t+1],radii=.005))
        def scalar(name,x,ticks):
            rec.send_columns(p+'/signals/'+name,indexes=[rr.TimeColumn('control',sequence=ticks)],columns=rr.Scalars.columns(scalars=x))
        launch=np.zeros(len(pos));launch[row['cuts']]=1
        scalar('new_plan',launch,np.arange(len(pos)))
        for i,name in enumerate(('dx','dy','dz','rx','ry','rz','jaw')):
            scalar(name,row['u'][:,i],np.arange(len(pos)))
        for key in ('turn','score','rev'):
            if key in row and len(row[key]):
                y=np.asarray(row[key]).reshape(len(row[key]),-1).mean(1)
                scalar(key,y,row['decision'])
        if row.get('z') is not None and len(row['z'])>=3:
            xy,_=pca([row['z']]);xy=np.asarray(xy[0]);ticks=row['decision'] if kind=='clock' else row['ticks']
            for i,t in enumerate(ticks):
                rec.set_time('control',sequence=int(t));rec.log(p+'/latent/path',rr.LineStrips3D([xy[:i+1]]))
                rec.log(p+'/latent/current',rr.Points3D(xy[i:i+1]))
    rec.flush();rec.disconnect()
    subprocess.run(['rerun','rrd','verify',str(tmp)],check=True);tmp.replace(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['reference','clock','joint']);p.add_argument('a',type=Path);p.add_argument('b',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();replay(a.a,a.b,a.out,a.kind)
