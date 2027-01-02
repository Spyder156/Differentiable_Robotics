"""Test official read-only stereo resets before restarting the interrupted native cohort."""
import json
from pathlib import Path
from paired_env import start, ROOT


def run():
    rows = []
    for port in (33235, 33236):
        env = start(port)
        try:
            for suite, task, index in (("spatial", 0, 21), ("goal", 6, 17)):
                obs = env.fresh_reset(suite, task, index)
                m = obs["scene"]
                assert max(m["pixel_max"]) <= 1
                assert 1 <= len(m["raster_draws"]) <= 8
                assert all(draw["physics_before"] == draw["physics_after"] == m["physics"]
                           for draw in m["raster_draws"])
                rows.append({"engine":port,"suite":suite,"task":task,"layout":index,"metrics":m})
        finally:
            env.close()
    assert rows[0]["metrics"]["matched_initial_sha256"] == rows[2]["metrics"]["matched_initial_sha256"]
    assert rows[1]["metrics"]["matched_initial_sha256"] == rows[3]["metrics"]["matched_initial_sha256"]
    path = ROOT / "native/sanity/raster_preflight.json"
    path.with_suffix(".partial").write_text(json.dumps(dict(rows=rows, applied_actions=0, policy_queries=0), indent=2))
    path.with_suffix(".partial").replace(path)
    return [(row["suite"],len(row["metrics"]["raster_draws"])) for row in rows]


if __name__ == "__main__":
    print(run(), flush=True)
