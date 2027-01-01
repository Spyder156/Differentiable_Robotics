"""Send registered launch and arrival evidence directly to the remote training process."""
import hashlib,io,json,sys,zipfile
from pathlib import Path

base=Path("/media/raghav/HardDrive1/ActionTokenisation")
manifest=json.loads((base/"attention_motor/goal_fit/source.json").read_text())
arrived=base/"attention_motor/selector/imitation/arrival"
checks=json.loads((arrived/"verified.json").read_text())
with zipfile.ZipFile(sys.stdout.buffer,"w",compression=zipfile.ZIP_STORED) as archive:
    for name,sha in sorted({**manifest["train_files"],**manifest["validation_files"]}.items()):
        for folder,path,expected in (("calibration",base/"care_study/motor/foundation/calibration"/name,sha),("arrived",arrived/name,checks["arrival_files"][name])):
            data=path.read_bytes()
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError(path)
            archive.writestr(folder+"/"+name,data)
