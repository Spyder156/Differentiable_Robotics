"""Rehash every mirrored source file before retiring the public-checkpoint worker."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def verify(root):
    manifest = json.loads((root / "producer_hashes.json").read_text())
    counts = Counter()
    for name, expected in manifest.items():
        path = root / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Source digest mismatch for {name}")
        if name.endswith(".npz"):
            counts[Path(name).parent.name] += 1
    required = {"trials": 160, "same_process": 4, "friction": 32, "lookup": 32}
    if not all(counts[panel] == size for panel, size in required.items()):
        raise ValueError(f"Incomplete native results: {counts}")
    receipt = {"verified_files": len(manifest), "native_files": dict(counts)}
    (root / "release_verified.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(verify(parser.parse_args().root))

