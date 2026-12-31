"""Independently verify the delivered weights and native trial bytes before retiring this pod."""
import hashlib,json,subprocess,time,sys
from pathlib import Path
from score import sha
ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation/care_study/motor')
def main():
    while not all((ROOT/x).is_file() for x in ('foundation/verified.json','direction/verified.json','stages/verified.json','consequence/repeat_verified.json')):time.sleep(30)
    # Obtain the producer-side digest listing only after the native endpoints are closed.
    cmd="cd /workspace/care_motor && test -e all.complete && test -e fit.complete && test -e foundation/native.complete && find runs native direction foundation forecast_audit forecast_order stages consequence -type f ! -name '*.log' ! -name '*.part' -print0 | sort -z | xargs -0 sha256sum"
    raw=subprocess.check_output(['bash','sim/care_motor/host.sh',cmd])
    verified=0
    for line in raw.decode().splitlines():
        digest,path=line.split('  ',1)
        if sha(ROOT/path)!=digest:raise RuntimeError('Incomplete archive: '+path)
        verified+=1
    (ROOT/'producer.sha256').write_bytes(raw)
    subprocess.run([sys.executable,'sim/care_motor/reader.py',str(ROOT)],check=True)
    assert (ROOT/'reader/paired_0.webp').is_file()
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,target in attrs:
                if key in ('src','href'):
                    dest=(ROOT/'reader'/target).resolve()
                    if not dest.is_relative_to(ROOT.resolve()) or not dest.is_file():
                        raise RuntimeError('Missing local evidence: '+str(dest))
    Links().feed((ROOT/'reader/index.html').read_text())
    for p in (ROOT/'verified.json',ROOT/'foundation/verified.json'):
        j=json.loads(p.read_text());assert sha(p.parent/'scores.json')==(j.get('score_sha') or j.get('sha'))
    receipt=dict(verified_files=verified,weights_trials_sha=hashlib.sha256(raw).hexdigest(),epoch=time.time())
    (ROOT/'delivery.json').write_text(json.dumps(receipt,indent=2)+'\n')
    subprocess.run([sys.executable,'sim/care_motor/worker.py','retire'],check=True)
if __name__=='__main__':main()
