"""Optional LIBERO-only CPU loader. All policy computation remains in the main Python."""
import os
from pathlib import Path
import sys

if sys.version_info[:2]==(3,8) and os.environ.get('AKTOK_NATIVE_CPU_TORCH')=='1':
    root=Path('/workspace/aktok/multichunk/native_runtime/cpu')
    if not (root/'torch/__init__.py').is_file():
        raise RuntimeError('Requested exact-version native CPU runtime is unavailable')
    sys.path.insert(0,str(root))
