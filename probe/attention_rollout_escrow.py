"""Preserve blind physical outcomes as OpenSSL CMS envelopes with a local-only decryption key."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import open_allowed,put

HOST=['bash','probe/attention_rollout_host.sh']
PRIVATE=NATIVE/'embargo_key'
SEALED=NATIVE/'sealed'
CERT=PRIVATE/'public.pem'
KEY=PRIVATE/'private.pem'
REMOTE='/workspace/attention_native'
ALLOWED={'test','disturbed','whole_11','stock','repeat_22','repeat_33','live','rolling','learned','budget'}


def setup():
    PRIVATE.mkdir(mode=0o700,exist_ok=True)
    if not KEY.exists():
        assert not CERT.exists()
        subprocess.run(['openssl','req','-x509','-newkey','rsa:3072','-sha256','-nodes','-days','3650','-subj','/CN=Native attention study evidence',
                        '-keyout',str(KEY),'-out',str(CERT)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        KEY.chmod(0o600)
    assert CERT.is_file() and KEY.is_file()
    with CERT.open('rb') as f:
        subprocess.run(HOST+[f'cd {REMOTE}; mkdir -p sealed; cat > sealed/recipient.pem'],stdin=f,check=True)
    # Verify compatibility on public text. Do not read any held trajectory.
    command=f"cd {REMOTE}; printf native-proof | openssl cms -encrypt -binary -aes-256-gcm -outform DER sealed/recipient.pem"
    sample=subprocess.check_output(HOST+[command])
    text=subprocess.check_output(['openssl','cms','-decrypt','-binary','-inform','DER','-inkey',str(KEY),'-recip',str(CERT)],input=sample)
    assert text==b'native-proof'
    put(SEALED/'setup.json',dict(public_sha256=digest(CERT.read_bytes()),format='OpenSSL CMS AES-256-GCM recipient certificate. Private key resides only on the HDD with restricted permissions. The independent verification uses public sample text.'))


def copy(stage,partial=False):
    if stage not in ALLOWED:raise ValueError(stage)
    receipt=SEALED/stage/'verified.json'
    if receipt.exists() and not partial:return json.loads(receipt.read_text())
    script="""set -euo pipefail
cd /workspace/attention_native
stage=$1
mkdir -p "sealed/$stage"
shopt -s nullglob
for p in "outputs/$stage/"*.npz; do
 n=${p##*/}; dest="sealed/$stage/$n.cms"
 if [[ ! -s "$dest" ]]; then
    openssl cms -encrypt -binary -aes-256-gcm -in "$p" -out "$dest.part" -outform DER sealed/recipient.pem
    mv "$dest.part" "$dest"
 fi
done
for p in "outputs/$stage/"*.npz; do
 n=${p##*/}; test -s "sealed/$stage/$n.cms" || continue
 a=$(sha256sum "$p"); b=$(sha256sum "sealed/$stage/$n.cms")
 echo "${a%% *} ${b%% *} $n"
done
"""
    output=subprocess.check_output(HOST+[f'bash -s -- {stage}'],input=script.encode()).decode()
    rows={}
    for line in output.splitlines():
        plain,opaque,name=line.split()
        if '/' in name or not name.endswith('.npz'):raise ValueError(name)
        rows[name]=dict(physical_sha256=plain,ciphertext_sha256=opaque)
    enrolled=json.loads((NATIVE/'manifests'/(stage+'.json')).read_text())['jobs']
    expected={j['case']['id']+'__'+j['arm']+'.npz' for j in enrolled}
    assert set(rows)<=expected
    if not partial:assert set(rows)==expected
    from attention_rollout_mirror import copy as rsync
    dest=SEALED/stage
    if rows:
        if rsync('sealed/'+stage,dest):raise OSError('Sealed archive transfer failed')
    for k,v in rows.items():
        assert digest((dest/(k+'.cms')).read_bytes())==v['ciphertext_sha256']
    info=dict(stage=stage,enrolled=len(expected),sealed=len(rows),files=rows,recipient=digest(CERT.read_bytes()),
              disposition='Opaque HDD copy. Physical goal values, model effects and target counts remain unavailable until independent prediction release.')
    put(dest/('verified.json' if not partial else f'partial_{len(rows)}.json'),info)
    return info


def unseal(stage):
    seal=SEALED/stage/'verified.json'
    if not seal.is_file():return False
    required=stage if stage in ('disturbed','test') else 'test'
    if not open_allowed(required):return False
    record=json.loads(seal.read_text());raw=NATIVE/'raw'/stage;raw.mkdir(parents=True,exist_ok=True)
    for name,sha in record['files'].items():
        p=raw/name
        if p.exists():
            assert digest(p.read_bytes())==sha['physical_sha256']
            continue
        data=SEALED/stage/(name+'.cms')
        assert digest(data.read_bytes())==sha['ciphertext_sha256']
        tmp=p.with_name(p.name+'.part_dec')
        subprocess.run(['openssl','cms','-decrypt','-binary','-inform','DER','-inkey',str(KEY),'-recip',str(CERT),
                        '-in',str(data),'-out',str(tmp)],check=True)
        assert digest(tmp.read_bytes())==sha['physical_sha256']
        tmp.replace(p)
    put(SEALED/stage/'released.json',dict(decoded=len(record['files']),sealed_manifest=digest(seal.read_bytes())))
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['setup','copy','unseal']);p.add_argument('stage',nargs='?')
    a=p.parse_args()
    if a.operation=='setup':setup()
    elif a.operation=='copy':copy(a.stage)
    else:unseal(a.stage)
