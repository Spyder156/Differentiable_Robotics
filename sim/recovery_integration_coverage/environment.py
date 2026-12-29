"""Use the archived 128 camera or the ordinary policy's 256 camera in one isolated engine."""
import sys
import environment as native
from collect import get_env, Physical, shift

original=native.fresh
def fresh(row):
    if row.get("coverage_resolution",256)==256:return original(row)
    assert row["coverage_resolution"]==128
    task=row["meta"];env,_,language=get_env(task["suite"],task["task"],row["init"])
    physical=Physical(env,task["object"]);obs=physical.settle(shift(row))
    return env,physical,obs,language

if __name__=="__main__":
    native.fresh=fresh
    native.serve(sys.argv[1])
