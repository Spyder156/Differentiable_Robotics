"""Audit normalized LIBERO task definitions separately from instruction words."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()


def parse(text):
    tokens=re.findall(r'\(|\)|[^\s()]+',re.sub(r';[^\n]*','',text.lower()))
    stack=[[]]
    for token in tokens:
        if token=='(':stack.append([])
        elif token==')':
            node=stack.pop();stack[-1].append(node)
        else:stack[-1].append(token)
    assert len(stack)==1 and len(stack[0])==1
    return stack[0][0]


def norm(node):
    if isinstance(node,str):return node
    if not node:return []
    first=node[0] if isinstance(node[0],str) else None
    if first in (':fixtures',':objects'):
        names=[];pending=[];i=1
        while i<len(node):
            token=node[i]
            if token=='-':
                names.extend((name,node[i+1]) for name in pending);pending=[];i+=2
            else:pending.append(token);i+=1
        names.extend((name,'object') for name in pending)
        return [first,*sorted(names)]
    if first in (':init',':regions','and'):
        return [first,*sorted([norm(x) for x in node[1:]],key=lambda v:json.dumps(v))]
    return [norm(x) for x in node]


def audit(root):
    out=root/'confirm_reach';ref=json.loads((out/'roster.json').read_text());cat=json.loads((root.parent/'dec28_servo/task_metadata.json').read_text())
    archive=out/'task_definitions.tar.gz';hashes={}
    with tarfile.open(archive) as f:
        for k,m in cat.items():
            suite,i=k.split(':');raw=f.extractfile('libero_'+suite+'/'+m['filename']).read()
            assert hashlib.sha256(raw).hexdigest()==m['bddl_sha']
            node=parse(raw.decode());assert node[0]=='define'
            sections={n[0]:norm(n) for n in node[1:] if n[0] not in (':language',':obj_of_interest')}
            assert ':goal' in sections
            whole=[sections[k] for k in sorted(sections)]
            hashes[k]=dict(setup_and_goal=digest(whole),setup_only=digest([sections[k] for k in sorted(sections) if k!=':goal']),goal_predicates=digest(sections[':goal']))
    confirm=['90:'+str(i) for i in ref['all_confirm_ids']];fields=['setup_and_goal','setup_only','goal_predicates'];counts={};cases={}
    for k in confirm:
        cases[k]={}
        for group,others in [('source',ref['train_ids']),('previous_test',ref['prior_ids']),('within_confirmation',[x for x in confirm if x!=k])]:
            cases[k][group]={field:[x for x in others if hashes[x][field]==hashes[k][field]] for field in fields}
    for group in ('source','previous_test','within_confirmation'):
        counts[group]={field:sum(bool(cases[k][group][field]) for k in confirm) for field in fields}
    result=dict(roster=hashlib.sha256((out/'roster.json').read_bytes()).hexdigest(),archive=hashlib.sha256(archive.read_bytes()).hexdigest(),all_supplied_byte_hashes_checked=len(hashes),counts=counts,
       distinct={field:len({hashes[k][field] for k in confirm}) for field in fields},cases=cases,hashes=hashes,
       algorithm='Parse lowercased BDDL S-expressions. Remove comments, language and objects-of-interest annotations. Retain the problem/domain, explicit fixtures, object types, region coordinates, ordered predicate arguments, init and goal. Sort top-level sections, typed declarations, independent regions, init facts and conjuncts. Setup-only omits goal; goal-only omits setup. This establishes equality under these normalizations, not physical scene inequivalence when hashes differ.')
    (out/'bddl_overlap.json').write_text(json.dumps(result,indent=2));print(counts,result['distinct'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);audit(p.parse_args().root)

