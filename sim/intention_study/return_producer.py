"""Sign the producer's own algorithm, fits and physical files before worker release."""
import hashlib
import json
from pathlib import Path
R=Path('/workspace/intention_study')


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def run():
    assert (R/'return/all_weights_lock.json').is_file() and (R/'return_gate/native_complete.json').is_file()
    files=set()
    for part in ('return','return_gate'):
        for p in (R/part).rglob('*'):
            if p.is_file() and p.suffix in ('.pt','.npz','.json'):files.add(p)
    for code in ('model.py','native_env.py','pixel_actor.py','prior_actor.py','sim_checked.py','sim_client.py'):
        files.add(R/'code'/code)
    files.update((R/'code').glob('return*.py'))
    for name in ('intention_11_300.pt','intention_11_300.json'):files.add(R/'models'/name)
    for name in ('design.json','tasks.json','text_clip.npz','fixed_11_9600.pt'):files.add(R/'inputs'/name)
    files.add(R/'features.ready.json')
    targets=sorted((R/'native/trials').glob('return_*/*.npz'));assert len(targets)==560,len(targets)
    for path in targets:
        receipt=R/'native/digests'/path.parent.name/(path.stem+'.json')
        assert json.loads(receipt.read_text())['sha256']==digest(path)
        files.add(path);files.add(receipt)
    data={str(p.relative_to(R)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)}
    out=R/'return.producer.json';tmp=out.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');tmp.replace(out)


if __name__=='__main__':run()
