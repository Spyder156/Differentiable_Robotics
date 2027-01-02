"""Resolve the registered cohort and the separate paired, pre-action eligibility receipt."""
import hashlib
import json


def resolve(root, step, group, roster):
    path = root / "return_evidence/common_masks" / f"step{step:06d}" / f"batch{group}.json"
    ids = [r["id"] for r in roster]
    assert len(ids) == len(set(ids)) == 20
    if not path.is_file():
        return list(roster), None
    data = path.read_bytes()
    mask = json.loads(data)
    assert mask["registered_ids"] == ids and mask["denominator"] == 20
    assert mask["step"] == step and mask["group"] == group
    excluded = set(mask["inherited_ineligible"]).union(*mask["withheld_by_arm"].values())
    assert set(mask["excluded_ids"]) == excluded and excluded.issubset(ids)
    rows = [r for r in roster if r["id"] not in excluded]
    assert [r["id"] for r in rows] == mask["retained_ids"]
    return rows, hashlib.sha256(data).hexdigest()
