"""Run the source-only suffix/hold comparison only after exact transfer qualification."""
from benchmark.rollin_control import check
from native_env import ROOT, start
import json
import time


if __name__=="__main__":
    status=ROOT/"extension/rollin_check.json"
    while not status.exists():
        time.sleep(4)
    env=start(33212)
    try:
        env.fresh_reset("spatial",0,21)
        rows=check(env,ROOT/"extension/rollins",ROOT/"extension")
        assert len(rows)==18
    finally:
        env.close()
