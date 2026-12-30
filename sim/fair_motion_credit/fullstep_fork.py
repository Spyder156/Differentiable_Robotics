"""Apply already locked genuine-model thresholds to already sealed sensor-only final logits."""
import hashlib
import json
from protocol import ROOT,digest,record


def lock():
    models=ROOT/'models';out=ROOT/'fullstep/models'
    d=json.loads((models/'decisions.json').read_text());assert digest(models/'decisions.json')==json.loads((models/'decision_lock.json').read_text())['choices']
    w=json.loads((out/'weights_lock.json').read_text());rows={}
    for mode in ('direct','turn'):
        tag='full_'+mode;alias='joint_binary_'+mode+'_11.final240';head=d['unselected_full_update'][alias]
        c=json.loads((out/(tag+'.json')).read_text());assert c['file']==w['original'][tag]
        assert c['file']==digest(models/(alias+'.pt'))
        threshold=c['rate']['threshold'];rows[tag]=dict(threshold=threshold,scores=head['scores'],choice=[int(v>threshold)for v in head['scores']])
    record(out/'decisions.json',dict(ids=d['ids'],models=rows),True)
    record(out/'decision_lock.json',dict(scores=digest(models/'decision_lock.json'),weights=digest(out/'weights_lock.json'),choices=digest(out/'decisions.json')),True)
if __name__=='__main__':lock()
