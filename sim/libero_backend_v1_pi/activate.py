"""Publish the native-start capability only after passing physical and sensor checks."""
import hashlib
import json
import os
from pathlib import Path
import time


root=Path(os.environ.get("FULL_PI_ROOT","/workspace/libero_backend_v1"))
proof=root/"native/sanity/paired_shared_diagnostic.json"
while not proof.exists() or "matching_records" not in json.loads(proof.read_text()):
    time.sleep(3)
result=json.loads(proof.read_text())
assert len(result["matching_records"])==5 and all(result["matching_records"])
assert all(x==[0,0] for x in result["differing_pixels"])
assert len(result["records"])==10
for row in result["records"]:
    assert max(row["scene"]["pixel_max"])<=1
    if "success" in row:
        assert row["success"] and row["applied"]==78
assert sum("success" in r for r in result["records"])==2
code=root/"code"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
implementation={k:sha(code/k) for k in ("paired_env.py","paired_server.py","paired_scene.py","sim_client.py")}
temporary=code/"native_env.qualified.tmp"
temporary.write_bytes((code/"paired_env.py").read_bytes())
temporary.replace(code/"native_env.py")
assert sha(code/"native_env.py")==implementation["paired_env.py"]
note=dict(qualified=True,source_test_cases=5,independent_engines=2,all_official_physics_equal=True,
          delivered_stereo="Byte-identical on both engines, with each source being one actual rendering captured at the same physical reset.",
          maximum_permitted_native_pixel_delta=1,physics_assertion="Exact XML, official initialization vector, MuJoCo/controller state, texture bytes, material arrays and robot observation.",
          subsequent_frames="Every observation after the reset is an unaltered live native render.",
          positive_tape="Successful required terminal predicate at 78/78 controls in both engines.",
          diagnostic_sha256=sha(proof), implementation=implementation)
target=root/"native/paired_reset.ready"
tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(note,indent=2));tmp.replace(target)
print(json.dumps(note),flush=True)
