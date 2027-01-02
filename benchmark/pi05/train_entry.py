"""Use the unmodified full-size optimizer and loss with a read-efficient local serving copy."""
import json
import runpy
import sys
import time
from pathlib import Path
started=time.monotonic()
import checkpoint
import fast_restore
from pilot_data import write

checkpoint.save=fast_restore.save
checkpoint.load_into=fast_restore.load
runpy.run_path(str(Path(checkpoint.__file__).with_name('train.py')), run_name='__main__')
root=Path(sys.argv[sys.argv.index('--root')+1]);mode=sys.argv[sys.argv.index('--mode')+1]
rung=int(sys.argv[sys.argv.index('--caps')+1]);out=root/'outputs'/mode
if (out/f'step{rung:06d}'/'receipt.json').is_file():
    write(out/f'lease_{rung:06d}.json',dict(mode=mode,rung=rung,exclusive_device_wall_seconds=time.monotonic()-started,
          scope='Inside exclusive GPU lease: imports, data preparation, model load/init, optimization, validation, serialization and optimizer save.'))
