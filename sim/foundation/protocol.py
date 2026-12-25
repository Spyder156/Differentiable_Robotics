"""Register foundation transfer cohorts and hash deployment sources before native scoring."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


def filehash(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(root):
    code = root/'code'
    prereg = root/'protocol.json'
    tasks = [('10', t) for t in range(10)] + [(s, t) for s in ('spatial', 'object', 'goal') for t in (0, 4)]
    conditions = ['fixed10', 'fixed8', 'geometry', 'free', 'gripper']
    # Keep suites represented throughout each complete, preregistered wave.
    order = [0, 10, 1, 12, 2, 14, 3, 11, 4, 13, 5, 15, 6, 7, 8, 9]
    tasks = [tasks[k] for k in order]
    files = [*sorted(code.glob('*.py')), root/'upstream/uv.lock', root/'assets/gcs_objects.json',
             root/'assets/tokenizer.json', root/'runtime.complete']
    files += [root.parent/'models'/f'{k}_s11.pt' for k in ('geometry','free')]
    files += [root.parent/'code'/n for n in ('anchor.py','multichunk.py','native_anchor.py')]
    plan = dict(
        source_sha256={str(f.relative_to(root.parent)):filehash(f) for f in files},
        model='Public Physical-Intelligence pi05_libero JAX release, LIBERO-finetuned, ten-step action horizon',
        upstream_commit=(root/'runtime.complete').read_text().strip(),
        conditions=conditions, validation=[['10', t, 45] for t in range(10)],
        waves=[[[suite, t, i] for suite, t in tasks] for i in (13,39)],
        validation_competence='At least 5 successful multi-step tasks out of 10 at fixed10 qualifies this panel as competent',
        primary='Native task success per paired start: geometry versus fixed8. Secondary free/gripper versus fixed8; fixed10 has a different query budget.',
        metric='Report success, paired wins/losses, exact paired two-sided binomial and starts per executed step; split by suite and wave. Summarize complete common prefixes.',
        clock='Every complete 32 actions use exactly 4 genuine policy calls under fixed8/geometry/free/gripper; 5–10 steps between adaptive launches. Partial terminal blocks counted separately. Fixed10 executes full horizon. Released example defaults to 5.',
        timing='Frozen seed11 clock, unchanged trained threshold and score; recenter existing .48 age prior from 10 to 8; mask by remaining chunk lengths and quota; gripper sign crosses trigger next permissible call, age8 fallback.',
        noise='NumPy PCG64, float32 Gaussian 10x32. First 8 bytes of SHA256 of pi05-libero-v1/suite/task/init/queryOrdinal (little endian). Same ordinal shared across arms.',
        sim='Fresh native environment, identical raw agent and wrist cameras, proprio and physical fingerprint required before any branch acts. Original 10 settle actions, original suite horizons; no crop beyond official camera resize.',
        exposure='All listed tasks are from LIBERO. The motor was finetuned on LIBERO. The frozen timing mixer saw LIBERO spatial/object/goal instructions; the 10 long-horizon task instructions were withheld in clock training. Pretraining demonstration overlap is unknown.',
        motor='Never clip, threshold or reuse spent actions; exact upstream simulator convention. An interrupted plan discards its suffix. No task-specific tuning.')
    if prereg.exists():
        old = json.loads(prereg.read_text())
        old.pop('utc')
        if old != plan:
            raise ValueError('Previously registered protocol differs')
    else:
        prereg.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **plan), indent=2))
    return plan


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('root', type=Path)
    setup(p.parse_args().root)
