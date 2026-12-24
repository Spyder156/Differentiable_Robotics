"""Extract cache entries as the train-only stopping dataset is generated."""
import argparse
import time
from pathlib import Path

from grasp_branch_features import BranchFeatures, extract


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    encoder = BranchFeatures()
    expected = 240 * 4
    seen = set()
    while len(seen) < expected:
        pending = sorted(set((root / 'prefixes').glob('f[0-9][0-9][0-9]_s[0-9][0-9]_t[0-9][0-9].npz')) - seen)
        if pending:
            extract(pending, root / 'features', encoder)
            seen.update(pending)
            print('Features', len(seen), '/', expected, flush=True)
        else:
            time.sleep(2)
