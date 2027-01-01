from pathlib import Path
import hashlib,json,sys,zipfile
base=Path("/media/raghav/HardDrive1/ActionTokenisation");held=base/"attention_arrival/held_demo"
with zipfile.ZipFile(sys.stdout.buffer,"w") as z:
    for file,sha in sorted(json.loads((held/"verified.json").read_text()).items()):
        data=(held/file).read_bytes()
        assert hashlib.sha256(data).hexdigest()==sha
        z.writestr("arrived/"+file,data);z.write(base/"care_study/motor/foundation/calibration"/file,"calibration/"+file)
