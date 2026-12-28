from pathlib import Path
from hashlib import sha256
import json,sys
root=Path(sys.argv[1]);file=root/'actor_v2.json';lock=json.loads(file.read_text());a=lock['results'][lock['chosen']]
if min(a['conditions'][k][0]for k in ['nominal_none','empty_none'])<13 or a['success']<52:
    raise RuntimeError('The controller did not qualify for payoff collection')
root.joinpath('gate_actor.json').write_text(json.dumps(dict(chosen=lock['chosen'],actor_sha=lock['actor_sha'],locator_sha=lock['locator_sha'],validation_sha=sha256(file.read_bytes()).hexdigest()),indent=2))
