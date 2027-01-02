"""Use the archived third 40k source group to validate the online-shape replay in isolation."""
import json

import torch

from credit import apply
from engine import load, read, stored
from fit import R, dump, sha


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    arm, step = 'geometry_return', 40000
    parent = R / 'models' / f'{arm}_{step}_bc.pt'
    model = load(parent)
    ledger = R / 'return' / f'{arm}_{step}'
    prev = ledger / 'group_8.pt'
    assert sha(prev) == read(prev.with_suffix('.json'))['after']
    state = torch.load(prev, map_location='cpu', weights_only=True)
    model.load_state_dict(state['delta'], strict=False)
    opt = torch.optim.AdamW(model.return_params(), lr=3e-4, weight_decay=0)
    opt.load_state_dict(state['opt'])
    roster = read(R / 'registry/source_starts.json')['cases']
    rows = [r for r in roster if r['layout'] == 23][16:24]
    folder = R / 'runs/source' / arm / str(step)
    for case in rows:
        assert read(folder / (case['id'] + '.json'))['checkpoint_sha256'] == sha(prev)
    result = apply(model, [stored(folder, c) for c in rows], opt)
    diagnostics = [x for row in result['episode_terms'] for x in row['online_shape_replays']]
    assert diagnostics and result['conditional_action_drift'] == 0
    receipt = dict(parent=sha(prev), source_tapes={r['id']:sha(folder/(r['id']+'.npz')) for r in rows},
                   evidence=diagnostics, group=result)
    dump(R / 'profiles/clock_precision_fixture.json', receipt)
    print(json.dumps(diagnostics), flush=True)


if __name__ == '__main__':
    main()
