"""Collect the offline reader, its local exhibits and the numerical receipts it cites."""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote,urlsplit
from zipfile import ZipFile,ZIP_DEFLATED


# These galleries request their case scripts after the reader chooses a trial.
GALLERIES = {
    'dec28-forks/index.html': 'cases',
    'dec28_clock/continuous/viewer/index.html': 'cases',
    'dec28_timing_tree/viewer/index.html': 'cases',
    'dec28_straight/paired_camera/index.html': 'cases',
    'dec28_servo/index.html': 'viewer_cases',
    'dec28_servo/switches/index.html': 'camera',
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.local=set()

    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        for attr in ('href','src','poster'):
            uri=d.get(attr,'')
            if not uri or uri.startswith(('data:','#')):continue
            ref=urlsplit(uri)
            if not ref.scheme and not ref.netloc and ref.path:
                self.local.add(unquote(ref.path))


def build(hdd):
    start=hdd/'dec28-study.html';dest=hdd/'dec28-study-offline.zip';tmp=dest.with_suffix('.zip.part')
    queue=[start];digest={}
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=5) as z:
        while queue:
            f=queue.pop().resolve();k=str(f.relative_to(hdd))
            if k in digest:continue
            if not f.is_file():raise ValueError(f'Dangling internal exhibit {k}')
            if f.suffix not in ('.html','.js','.pdf','.svg','.png','.jpg','.json','.jsonl','.md','.css','.csv','.txt'):raise ValueError(f'Unintended payload {k}')
            b=f.read_bytes()
            if f.suffix=='.html':
                s=b.decode()
                if f==start:
                    s=s.replace(' · <a href="dec27-research.html">Previous evidence</a>','')
                    b=s.encode()
                links=Links();links.feed(s)
                queue.extend(f.parent/x for x in links.local)
                if k in GALLERIES:
                    cases=sorted((f.parent/GALLERIES[k]).glob('*.js'))
                    if not cases:raise ValueError(f'Gallery has no camera recordings: {k}')
                    queue.extend(cases)
            elif f.suffix=='.md':
                for target in re.findall(r'\[[^\]]+\]\(([^\s)]+)\)',b.decode()):
                    link=urlsplit(target)
                    if link.path and not link.scheme and not link.netloc:
                        queue.append(f.parent/unquote(link.path))
            digest[k]=sha256(b).hexdigest()
            z.writestr(k,b)
        z.writestr('evidence-manifest.json',json.dumps(digest,indent=1))
    with ZipFile(tmp) as z:
        if z.testzip() is not None:raise ValueError('Damaged exhibit')
        for k,v in digest.items():
            if sha256(z.read(k)).hexdigest()!=v:raise ValueError(k)
    tmp.replace(dest)
    out=dict(file=dest.name,bytes=dest.stat().st_size,exhibits=len(digest),sha256=sha256(dest.read_bytes()).hexdigest(),entry=start.name)
    (hdd/'dec28_clock/offline_bundle.json').write_text(json.dumps(out,indent=1));print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);build(p.parse_args().hdd.resolve())
