"""Validate the selected controller and cohort against its prospective registration."""
import json
from pathlib import Path


def verify_rollout(args,weight_hash):
    from rollout import digest
    record=json.loads(args.lock.read_text())
    fields={'model':args.model,'kind':args.kind,'schedule':args.schedule,'token':args.token,
            'weights_sha256':weight_hash,'inference_vision_batch':bool(args.vision_batch),'frame_stride':args.frame_stride}
    for key in ('inertia','mask_inertia'):
        if bool(record.get(key,False))!=bool(getattr(args,key)):
            raise ValueError(f'Prospective lock mismatch for {key}')
    for key,value in fields.items():
        if record[key]!=value:
            raise ValueError(f'Prospective lock mismatch for {key}')
    manifests=record['manifest_sha256s']
    if isinstance(manifests,dict):
        manifests=manifests.values()
    if digest(args.manifest) not in manifests:
        raise ValueError('Manifest was not included in the prospective lock')
    for filename,expected in record['source_sha256'].items():
        if digest(Path(filename))!=expected:
            raise ValueError('Changed registered runtime source: '+filename)
