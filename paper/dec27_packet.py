"""Package the decision brief and its local linked evidence for offline review."""
import argparse
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        for key in ('href','src'):
            value = fields.get(key)
            if not value or value.startswith(('data:', '#')):
                continue
            parsed = urlsplit(value)
            if parsed.scheme or parsed.netloc:
                continue
            self.targets.append(unquote(parsed.path))


def export(root):
    root = root.resolve()
    brief = root/'dec27-research.html'
    text = brief.read_text().replace('href="pipeline-review.html"','href="prior-study.pdf"')
    entries = {'index.html':text.encode(),'prior-study.pdf':(root/'full_chunks_dec25/paper/manuscript.pdf').read_bytes()}
    queue = ['index.html']
    while queue:
        name = queue.pop()
        links = Links()
        links.feed(entries[name].decode())
        for link in links.targets:
            file = (root/Path(name).parent/link).resolve()
            key = str(file.relative_to(root))
            if key in entries:
                continue
            if not key.startswith(('dec27_outcome/','dec27_repr/','dec27_motor/','dec27_motor_long/','dec27_motor_long_zero/','dec27_credit/')):
                raise ValueError('Unexpected evidence path: '+key)
            entries[key] = file.read_bytes()
            if file.suffix == '.html':
                queue.append(key)
    checks = {k:hashlib.sha256(v).hexdigest() for k,v in entries.items()}
    entries['manifest.json']=json.dumps(checks,indent=2).encode()
    dest=root/'dec27-evidence.zip'
    tmp=root/'dec27-evidence.zip.part'
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=4) as packet:
        for name,content in sorted(entries.items()):
            packet.writestr(name,content)
    with ZipFile(tmp) as packet:
        for name,digest in checks.items():
            if hashlib.sha256(packet.read(name)).hexdigest()!=digest:
                raise ValueError('Archive mismatch: '+name)
    tmp.replace(dest)
    print(dest,len(checks),'verified entries',dest.stat().st_size,'bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    export(p.parse_args().root)
