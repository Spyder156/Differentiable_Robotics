import argparse,datetime,fcntl,json,os,subprocess,time
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('old',Path('artifacts/full_chunks/finish_worker.py'));old=module_from_spec(spec);spec.loader.exec_module(old)
import sys
role=sys.argv[2]
if role not in ('recovery','policy','vision','clock','chart','dualview'):raise ValueError(role)
study=os.environ.get('AKTOK_WORKER_STUDY','dec28')
if study not in ('dec28','dec29','continuity','continuity_encoder','overnight_physics'):raise ValueError(study)
folder=old.ROOT/(study+'_workers')/role;folder.mkdir(parents=True,exist_ok=True);receipt=folder/'native_worker.json'
name='aktok-'+study+'-'+role
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(line):
 with (old.ROOT/'runpod_ledger.log').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.write(stamp()+' '+line+'\n')
def lookup(uid):
 return old.api('{pod(input:{podId:'+json.dumps(uid)+'}){id name runtime{ports{privatePort publicPort isIpPublic ip}}}}')['pod']
def create():
 if receipt.exists():return
 key=(Path.home()/'.runpod/ssh/runpodctl-ssh-key.pub').read_text().strip()
 q='mutation {podFindAndDeployOnDemand(input:{name:'+json.dumps(name)+',cloudType:ALL,gpuCount:1,gpuTypeId:"NVIDIA GeForce RTX 5090",imageName:"runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",volumeInGb:210,containerDiskInGb:85,volumeMountPath:"/workspace",ports:"22/tcp",startSsh:true,supportPublicIp:true,env:[{key:"PUBLIC_KEY",value:'+json.dumps(key)+'}]}){id name desiredStatus costPerHr}}'
 gpus=['NVIDIA GeForce RTX 4090','NVIDIA L40S','NVIDIA RTX A6000','NVIDIA A40','NVIDIA RTX 6000 Ada Generation']
 preferred=os.environ.get('AKTOK_WORKER_GPU',gpus[0])
 if preferred not in gpus:raise ValueError('Unsupported research GPU')
 for gpu in [preferred]+[g for g in gpus if g!=preferred]:
  try:
   p=old.api(q.replace('NVIDIA GeForce RTX 5090',gpu))['podFindAndDeployOnDemand']
   break
  except RuntimeError as exc:
   if 'SUPPLY_CONSTRAINT' not in str(exc):raise
 else:raise RuntimeError('No 24–48 GB research worker available')
 if not p or p['name']!=name:raise RuntimeError('No research worker')
 receipt.write_text(json.dumps(dict(pod=p,created=stamp()),indent=2));log('CREATE '+p['id']+' '+name+' hourly='+str(p['costPerHr']));print(p)
def addr():
 p=lookup(json.loads(receipt.read_text())['pod']['id'])
 if not p or p['name']!=name:raise RuntimeError('Missing named worker')
 for item in ((p.get('runtime') or {}).get('ports') or []):
  if item['privatePort']==22 and item['isIpPublic']:print(item['ip'],item['publicPort']);return
 raise RuntimeError('SSH pending')
def retire():
 u=json.loads(receipt.read_text())['pod']['id'];p=lookup(u)
 if p and (p['name']!=name or u=='irm18g4r43vnmm'):raise RuntimeError('Mismatched worker identity')
 if p:old.api('mutation {podTerminate(input:{podId:'+json.dumps(u)+'})}')
 for _ in range(20):
  if lookup(u) is None:
   if not (folder/'worker_retired.json').exists():
    log('TERMINATE '+u+' '+name+' verified absent');(folder/'worker_retired.json').write_text(json.dumps(dict(id=u,utc=stamp())))
   return
  time.sleep(3)
 raise RuntimeError('Termination unconfirmed')
if __name__=='__main__':
 import sys
 {'create':create,'address':addr,'retire':retire}[sys.argv[1]]()
