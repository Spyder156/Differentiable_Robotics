"""Mirror committed producer artifacts, only heartbeat on observable file progress."""
import hashlib,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation/stock_act_pair')
REMOTE='/workspace/stock_act_pair'
def host(cmd,**kwargs):
    return subprocess.run(['bash','sim/stock_act_pair/host.sh',cmd],check=True,**kwargs)
def atomic(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(data);temp.replace(path)
def sync():
    cmd="cd "+REMOTE+"; find logs models native parity -type f -not -name '*.part' -printf '%p %s %T@\\n' 2>/dev/null; ls -l data.json *.ready 2>/dev/null; find data -name 'ep*.npz' 2>/dev/null | wc -l"
    stamp=host(cmd,stdout=subprocess.PIPE).stdout
    sig=hashlib.sha256(stamp).hexdigest();pulse=ROOT/'worker/activity.json'
    if not pulse.exists() or json.loads(pulse.read_text())['sha256']!=sig:
        atomic(pulse,json.dumps(dict(sha256=sig,time=time.time(),status=stamp.decode()[-5000:])).encode())
    paths=[l.split()[0] for l in stamp.decode().splitlines() if l.startswith(('models/','native/','parity/','logs/'))]
    ready=[s for s in paths if s.endswith('.json')]
    files=[]
    for p in ready:
        if (ROOT/p).exists():continue
        for ext in ('.pt','.npz'):
            c=p[:-5]+ext
            if c in paths:files.append(c)
        files.append(p)
    files += [p for p in paths if p.startswith('logs/') and (not (ROOT/p).exists() or (ROOT/p).stat().st_size!=int(next(l.split()[1] for l in stamp.decode().splitlines() if l.startswith(p+' '))))]
    if not (ROOT/'data.json').exists() and b'data.json' in stamp: files.append('data.json')
    if files:
        import shlex,tarfile
        transfer=subprocess.Popen(['bash','sim/stock_act_pair/host.sh','cd '+REMOTE+' && tar -cf - '+' '.join(shlex.quote(x) for x in files)],stdout=subprocess.PIPE)
        with tarfile.open(fileobj=transfer.stdout,mode='r|') as archive:
            for item in archive:
                if item.name not in files or not item.isfile():raise ValueError(item.name)
                path=ROOT/item.name;path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(path.suffix+'.partial')
                with tmp.open('wb') as f:
                    import shutil;shutil.copyfileobj(archive.extractfile(item),f)
                if tmp.stat().st_size!=item.size:raise ValueError(item.name)
                tmp.replace(path)
        if transfer.wait():raise RuntimeError('incomplete tar')
if __name__=='__main__':
    while not (ROOT/'worker/retired.json').exists():
        try:sync()
        except Exception as exc:print(type(exc).__name__,str(exc)[:150],flush=True)
        time.sleep(22)
