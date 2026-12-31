"""Manage only the receipted CARE motor worker through the project GraphQL API."""
import runpy
import sys
from pathlib import Path

operation = sys.argv[1]
if operation not in ('create','address','retire'):
    raise ValueError(operation)
sys.argv = [__file__, operation, 'policy']
definition = runpy.run_path('artifacts/dec28/workers.py', run_name='care_allocation')
api = definition['create'].__globals__
api['folder'] = api['old'].ROOT/'attention_motor/native/worker'
api['folder'].mkdir(parents=True,exist_ok=True)
api['receipt'] = api['folder']/'native_worker.json'
api['name'] = 'aktok-attention-native-20261231'
{'create':api['create'],'address':api['addr'],'retire':api['retire']}[operation]()
