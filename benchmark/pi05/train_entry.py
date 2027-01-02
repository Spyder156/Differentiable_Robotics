"""Use the unmodified full-size optimizer and loss with a read-efficient local serving copy."""
import runpy
from pathlib import Path
import checkpoint
import fast_restore

checkpoint.save=fast_restore.save
checkpoint.load_into=fast_restore.load
runpy.run_path(str(Path(checkpoint.__file__).with_name('train.py')), run_name='__main__')
