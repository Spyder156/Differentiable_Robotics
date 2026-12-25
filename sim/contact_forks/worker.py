"""Provision the specifically named, time-bounded contact-fork worker and log its receipt."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'artifacts/full_chunks'))
from finish_worker import ROOT,STUDY,api


def provision():
    folder=STUDY/'contact_worker'
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/'pod.json'
    if receipt.is_file():
        print(json.loads(receipt.read_text())['pod']['id'])
        return
    public=(Path.home()/'.runpod/ssh/runpodctl-ssh-key.pub').read_text().strip()
    if not public.startswith(('ssh-rsa ','ssh-ed25519 ','ecdsa-sha2-')):
        raise ValueError('Expected the RunPod public SSH key')
    name='aktok-contact-dec25'
    query='mutation {podFindAndDeployOnDemand(input:{name:'+json.dumps(name)+',cloudType:ALL,gpuCount:1,gpuTypeId:"NVIDIA GeForce RTX 5090",imageName:"runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",volumeInGb:90,containerDiskInGb:60,volumeMountPath:"/workspace",ports:"22/tcp",startSsh:true,supportPublicIp:true,env:[{key:"PUBLIC_KEY",value:'+json.dumps(public)+'}]}){id name desiredStatus costPerHr}}'
    pod=api(query)['podFindAndDeployOnDemand']
    if not pod or pod['name']!=name:
        raise RuntimeError('No matching contact worker was allocated')
    now=datetime.now(timezone.utc).isoformat()
    tmp=receipt.with_suffix('.part')
    tmp.write_text(json.dumps(dict(pod=pod,created=now,study='full_chunks_dec25',deadline_utc='2026-12-25T17:37:00+00:00'),indent=2))
    tmp.replace(receipt)
    with (ROOT/'runpod_ledger.log').open('a') as f:
        f.write(now+' CREATE '+pod['id']+' '+name+' full_chunks_dec25 hourly='+str(pod['costPerHr'])+'\n')
    print(pod['id'],pod['costPerHr'])


if __name__=='__main__':
    provision()
