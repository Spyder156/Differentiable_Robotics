"""Package the interactive camera reader, complete tables and paper figures for offline sharing."""
import hashlib,json,zipfile
from html.parser import HTMLParser
from pathlib import Path

class Links(HTMLParser):
    def __init__(self):super().__init__();self.refs=set()
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('src','href') and v and not v.startswith('#'):self.refs.add(v)

def pack(root):
    p=root/'physical-time-reader.zip';tmp=p.with_suffix('.part')
    routes=['index.html','protocol.json','report.md','validation_summary.json','native_trials.csv','native_summary.json','camera_parity.json',
            'clock_only/summary.json','common_hazards/published.json','common_hazards/matched_trials.csv',
            'fresh_replication/published.json','fresh_replication/amendment.json','fresh_replication/amendment_installed.json','fresh_replication/registration_v1/roster.json','fresh_replication/registration_v1/protocol.json','fresh_replication/roster.json','fresh_replication/protocol.json','fresh_replication/native_trials.csv','fresh_replication/prefix_audit.json','event_timing/summary.json','held_command.json','environment.json','publication/selection.json']
    if (root/'reader/direct.html').exists():
        routes.extend(['direct_fixed/published.json','direct_fixed/registered.json','direct_fixed/protocol.json','direct_fixed/native_trials.csv','direct_fixed/prefix_audit.json'])
    files={root/v for v in routes}
    for dirname in ('reader','publication'):
        files.update(x for x in (root/dirname).rglob('*') if x.is_file() and x.suffix in ('.html','.js','.json','.webp','.png','.pdf','.npz','.svg'))
    resolved={x.resolve() for x in files}
    for html in [x for x in files if x.suffix=='.html']:
        links=Links();links.feed(html.read_text())
        for ref in links.refs:
            path=(html.parent/ref).resolve()
            assert path in resolved,(html,ref)
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as out:
        for src in sorted(files):out.write(src,str(src.relative_to(root)))
    with zipfile.ZipFile(tmp) as inp:
        assert inp.testzip() is None and len(inp.namelist())==len(files)
    tmp.replace(p);doc=dict(file=p.name,bytes=p.stat().st_size,files=len(files),sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),open='Extract the ZIP, then open index.html. Recordings and estimates are included; full per-tick native controls remain in the scientific archive.')
    (root/'reader_package.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':pack(Path(__import__('sys').argv[1]))
