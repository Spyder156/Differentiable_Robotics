"""Record each pre-repair likelihood implementation and atomically install the validated replay."""
import hashlib
import json
from pathlib import Path


ROOT = Path('/workspace/standard_act')
STAGED = ROOT / 'capture/code'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    fixture = ROOT / 'profiles/clock_precision_fixture.json'
    checked = json.loads(fixture.read_text())
    assert all(row['exact_logp_difference'] == 0 for row in checked['evidence'])
    receipt = {'source_only_fixture':digest(fixture.read_bytes()), 'impl':{}, 'before':{}}
    for name in ('credit.py', 'replay_clock.py'):
        data = (STAGED / name).read_bytes()
        receipt['impl'][name] = digest(data)
        for folder in (ROOT / 'code', ROOT / 'wide/code', ROOT / 'followup/code'):
            path = folder / name
            original = folder / (path.stem + '_before_online_shape' + path.suffix)
            if path.exists() and path.read_bytes() != data:
                if original.exists():
                    assert original.read_bytes() == path.read_bytes()
                else:
                    original.write_bytes(path.read_bytes())
            if original.exists():
                receipt['before'][str(original.relative_to(ROOT))] = digest(original.read_bytes())
            tmp = path.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(path)
            assert digest(path.read_bytes()) == receipt['impl'][name]
    out = ROOT / 'profiles/clock_precision_install.json'
    temp = out.with_suffix('.part')
    temp.write_text(json.dumps(receipt, indent=2))
    temp.replace(out)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
