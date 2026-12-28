"""Audit the trained bandwidth actuator on separate physical starts."""
from pathlib import Path
import importlib.util,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
def load_base(r):
    file=r/'code/score.py';sys.path.insert(0,str(r/'code'));s=importlib.util.spec_from_file_location('continuity_base_score',file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def summarize(root):
    main=load_base(root);from protocol import checksum,save
    out=root/'adaptive';spec=json.loads((out/'protocol.json').read_text());ms=spec['conditions'];rows=[];files={};prefixes=[];bad=[]
    fits={}
    for s in (11,22):
        for m in ('constant','visual','sensor'):
            c=out/'models'/f'{m}_{s}.json';rec=json.loads(c.read_text());assert rec['weight']==checksum(c.with_suffix('.pt')) and rec['protocol']==checksum(out/'protocol.json');fits[f'{m}_{s}']=rec
    for c in spec['cases']:
        k=main.key(c);rec=dict(**c,conditions={});start=None;prefixbase=None
        for arm in ms:
            p=out/'native'/(k+'_'+arm+'.npz');files[p.stem]=checksum(p)
            with np.load(p)as b:
                assert b['protocol']==checksum(out/'protocol.json') and b['seed']==c['seed']
                if arm in ('constant','visual','sensor','mean_sensor'):
                    mode='sensor' if arm=='mean_sensor' else arm;assert b['gate_weight']==fits[f"{mode}_{c['seed']}"]['weight']
                if start is None:start=b['start'].tolist()
                else:assert start==b['start'].tolist()
                n=int(b['steps']);assert n==len(b['a']) and len(b['gate'])==n and b['gate'].shape==(n,17) and np.isfinite(b['gate']).all()
                first_cmd=b['a'][:10];state=b['q'][:11];images=b['imhash'][:11]
                if arm=='ema_reference':prefixbase=(first_cmd,state,images)
                elif arm!='raw_reference':
                    common=all(np.array_equal(a,v)for a,v in zip((first_cmd,state,images),prefixbase));prefixes.append(dict(key=k,mode=arm,first_ten_commands_and_eleven_observations_identical=common))
                    if not common:bad.append([k,arm])
                g=b['gate'].astype('f');assert g.min()>=0 and g.max()<=1
                ctrl=b['a'];close=ctrl[:,6]>0;touch=b['touch'];rise=np.r_[b['height'],float(b['terminal_height'])];active=np.flatnonzero(touch)
                during=main.finite_mean(g[touch]);away=main.finite_mean(g[~touch]);on=active[0]if len(active)else -1
                def ave(s):return main.finite_mean(g[s]) if on>=0 else None
                rec['conditions'][arm]=dict(success=int(b['success']),steps=n,calls=int(np.ceil(n/10)),gate_mean=float(g.mean()),gate_cls=float(g[:,0].mean()),temporal_variation=float(g.std(0).mean()),regional_variation=float(g[:,1:].std(1).mean()),regional_mean=g.mean(0).tolist(),gate_at_touch=during,gate_outside_touch=away,gate_at_first_contact=ave(slice(on,min(on+10,n))),gate_before_first_contact=ave(slice(max(0,on-10),on)),touch_at=int(on),close_at=int(np.flatnonzero(close)[0])if close.any()else -1,any_touch=bool(touch.any()or b['terminal_touch']),bilateral=bool((b['left']&b['right']).any()),lift25=bool(rise.max()>=.025),rise_mm=float(rise.max()*1000),close_ticks=int(close.sum()),innovation=float(b['innovation'].mean()),delivered_minus_raw=float(b['emitted_residual'].mean()))
        rows.append(rec)
    assert len(files)==252 and len(rows)==36
    tables={};paired={}
    for scope,se in [('primary',11),('replication',22),('all',None)]:
        rr=[r for r in rows if se is None or r['seed']==se];tables[scope]={};paired[scope]={}
        for arm in ms:tables[scope][arm]={m:main.stats(rr,[r['conditions'][arm][m] for r in rr])for m in ('success','steps','gate_mean','temporal_variation','regional_variation','any_touch','bilateral','lift25','close_ticks','delivered_minus_raw')}
        for a,bb in [('sensor','constant'),('sensor','ema_reference'),('sensor','mean_sensor'),('sensor','visual'),('sensor','raw_reference'),('visual','constant'),('constant','ema_reference'),('unfiltered','ema_reference')]:
            x=[r['conditions'][a]['success']-r['conditions'][bb]['success']for r in rr];paired[scope][a+' minus '+bb]=dict(change=main.stats(rr,x),wins=x.count(1),losses=x.count(-1),ties=x.count(0))
    save(out/'rows.json',rows);save(out/'prefixes.json',prefixes);save(out/'scores.json',dict(rollouts=len(files),native_control_ticks=sum(v['steps']for r in rows for v in r['conditions'].values()),unique_physical_starts=24,task_identities=12,fits=fits,tables=tables,paired=paired,shared_first_action_blocks=len(prefixes),prefix_mismatch=bad,files=files))
if __name__=='__main__':summarize(Path(sys.argv[1]))
