"""Frozen membership of the matched source optimizer groups."""
import json


ARMS = ("native_return", "geometry_return")


def ids(root, step, batch, require_release=False):
    tag = f"step{step:06d}"
    common = root / "return_evidence/common_masks" / tag
    plan_file = root / "return_evidence/source_plan.json"
    if not plan_file.exists():
        return
    registered = [c["id"] for c in json.loads(plan_file.read_text())[str(step)][batch]]
    assert len(registered) == len(set(registered)) == 20
    if require_release and not (common / "released.json").exists():
        return
    mask = common / f"batch{batch}.json"
    if step == 128 and batch == 0 and not mask.exists():
        return registered
    if not mask.exists():
        return
    m = json.loads(mask.read_text())
    assert m["registered_ids"] == registered
    retained = m["retained_ids"]
    assert retained == [cid for cid in registered if cid not in m["excluded_ids"]]
    assert len(registered) == len(set(retained) | set(m["excluded_ids"]))
    return retained


def expected(root):
    count = 0
    for step in (128, 512, 2048):
        for batch in (0, 1):
            names = ids(root, step, batch, require_release=True)
            if names is None:
                return
            count += 2 * len(names)
    return count
