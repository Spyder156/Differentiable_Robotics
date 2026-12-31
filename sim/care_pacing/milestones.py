"""Publish prespecified whole-seed estimates only after all eighty starts in all four arms."""
import json
import time
from audit import check,comparison
from register import ROOT,SEEDS,cases,seal,sha


def data(group,arm):
    lock=sha(ROOT/group/'lock.json')
    return [check(ROOT/group/'branches'/(c['id']+'_'+arm+'.npz'),lock)for c in cases('final')]


def main():
    base=ROOT/'learned/branches'
    for seed in SEEDS:
        tags=[c+'-'+m+str(seed)for c in ('fixed','geom')for m in ('uniform','weighted')]
        while not all((base/(row['id']+'_'+tag+'.npz')).exists()for tag in tags for row in cases('final')):time.sleep(20)
        observed={k:data('learned',k)for k in tags}
        observed.update({k:data('reference',k)for k in ('fixed-normal','geom-normal')})
        output={}
        for c in ('fixed','geom'):
            for a,b in [(c+'-weighted'+str(seed),c+'-normal'),(c+'-uniform'+str(seed),c+'-normal'),
                        (c+'-weighted'+str(seed),c+'-uniform'+str(seed))]:
                aa,bb=observed[a],observed[b]
                assert [v['id']for v in aa]==[v['id']for v in bb]
                output[a+'__'+b]=comparison(aa,bb)
        for m in ('uniform','weighted'):
            a,b='geom-'+m+str(seed),'fixed-'+m+str(seed)
            output[a+'__'+b]=comparison(observed[a],observed[b])
        seal(ROOT/f'live_seed{seed}.json',dict(seed=seed,support=sha(ROOT/'weights_lock.json'),full_cohort=80,
          primary_and_secondary=output,goals={k:sum(v['success']for v in rows)for k,rows in observed.items()}))

if __name__=='__main__':main()
