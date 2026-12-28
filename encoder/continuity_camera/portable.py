"""Package both local reports and their actual linked evidence files for offline presentation."""
import argparse,hashlib,json,zipfile
from html.parser import HTMLParser
from pathlib import Path

class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        values=dict(attrs);attr='href' if tag=='a' else 'src' if tag=='img' else None
        if attr and values.get(attr):self.urls.append(values[attr])
def pack(root):
    pending=[root/'index.html'];paths=set()
    while pending:
        p=pending.pop().resolve()
        if p in paths:continue
        assert p.is_relative_to(root.resolve()) and p.is_file(),p
        paths.add(p)
        if p.suffix=='.html':
            links=Links();links.feed(p.read_text())
            for href in links.urls:
                assert not href.startswith(('https:','http:','/')),href
                pending.append(p.parent/href)
    for q in ['native_training/verification.json','native_training/browser_check.json','browser_check.json']:
        paths.add(root/q)
    archive=root/'camera-studies.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for p in sorted(paths):z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and 'native_training/index.html' in z.namelist() and 'index.html' in z.namelist()
    receipt=dict(files=len(paths),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),entry='Extract all files together and open index.html.')
    (root/'portable.json').write_text(json.dumps(receipt,indent=2));print(receipt)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();pack(a.root.resolve())
