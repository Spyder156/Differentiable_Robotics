import hashlib
import json
from pathlib import Path
import sys


def hash_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def enroll(registry):
    source=json.loads((registry/'source_starts.json').read_text())['cases']
    by_case={(r['suite'],r['task'],r['layout']):r for r in source}
    result={}
    for i,rung in enumerate((128,512,2048)):
        groups=[[],[]]
        for suite in ('spatial','object','goal','10'):
            labels=sorted(range(10),key=lambda t:hash_text(f'pi05/return/order/{i}/{suite}/{t}'))
            for j,task in enumerate(labels):
                offset=int(hash_text(f'pi05/return/layout/{suite}/{task}')[:8],16)%4
                layout=(3,13,23,33)[(offset+i)%4]
                groups[j//5].append(by_case[suite,task,layout])
        assert list(map(len,groups))==[20,20]
        result[str(rung)]=groups
    assert len({r['id'] for groups in result.values() for group in groups for r in group})==120
    return result


if __name__=='__main__':
    registry=Path(sys.argv[1]); target=Path(sys.argv[2]);target.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(enroll(registry),sort_keys=True,indent=2)+'\n'
    if target.exists():assert target.read_text()==text
    else:target.write_text(text)
