"""Build a completely local-file-compatible, signed dual-camera episode viewer."""
import hashlib,io,json,subprocess,time,zipfile
from pathlib import Path
from mirror import BASE,REMOTE,write
from optional import optional_lane
from demo_dispatch import send

HERE=Path(__file__).parent;OUT=BASE/'reader';TMP='/tmp/fair_motion_models'


def run():
    while not (BASE/'archive_verified.json').exists():time.sleep(5)
    OUT.mkdir(exist_ok=True);write(OUT/'index.html',(HERE/'reader.html').read_bytes());write(OUT/'reader.js',(HERE/'reader.js').read_bytes())
    if (OUT/'example_lock.json').exists():return
    code={}
    for n in ('example_extract.py','contact_extract.py'):
        p=HERE/n;code[n]=hashlib.sha256(p.read_bytes()).hexdigest();subprocess.run(REMOTE+[f'cat > {TMP}/{n}'],input=p.read_bytes(),check=True)
    modes=('turn','direct','fixed','conventional');weights={m:(BASE/'models'/f'{m}_11_9600.pt').read_bytes()for m in modes};hashes={k:hashlib.sha256(v).hexdigest()for k,v in weights.items()};lock=json.loads((BASE/'models/family_11_9600.json').read_text());assert hashes==lock['models']
    with optional_lane(),(OUT/'example.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {TMP} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u example_extract.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
        send(proc,json.dumps(dict(weights=hashes)).encode())
        for k in modes:send(proc,weights[k])
        hdr=proc.stdout.readline();assert hdr,'See example.log';meta=json.loads(hdr);assert meta['name']=='examples.zip' and 0<meta['bytes']<70_000_000
        blob=proc.stdout.read(meta['bytes']);assert hashlib.sha256(blob).hexdigest()==meta['sha'];proc.stdin.write((meta['sha']+'\n').encode());proc.stdin.flush();assert proc.wait()==0
    with zipfile.ZipFile(io.BytesIO(blob))as bundle:
        for item in bundle.infolist():
            path=Path(item.filename);assert not path.is_absolute() and '..'not in path.parts
            write(OUT/path,bundle.read(item))
    raw=(OUT/'examples.json').read_bytes();write(OUT/'episode_data.js',b'window.FAIR_MOTION_EXAMPLES = '+raw+b';\n')
    dat=json.loads(raw);write(OUT/'example_lock.json',(json.dumps(dict(source=code,weights=hashes,archive_sha=meta['sha'],examples_sha=hashlib.sha256(raw).hexdigest(),cases=[{'id':e['episode'],'ticks':e['ticks']}for e in dat['examples']],source_training_episodes=dat['source_examples']),indent=2)+'\n').encode())

if __name__=='__main__':run()
