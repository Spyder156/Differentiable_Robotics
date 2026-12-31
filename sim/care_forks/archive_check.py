"""Open the delivered ZIP as a real directory of local files in a disconnected Chrome tab."""
import json
from html.parser import HTMLParser
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import zipfile
import sys
from study import ROOT,HERE,record,digest
sys.path.insert(0,str(HERE.parents[1]/'artifacts/overnight_physics'))
from check_bundle import browser
sys.path.pop(0)

class Assets(HTMLParser):
    def __init__(self):super().__init__();self.assets=set()
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src')and v and not v.startswith(('#','data:')):
                from urllib.parse import urlsplit
                self.assets.add(urlsplit(v).path)
def check():
    src=ROOT/'care-fork-reader.zip';provided=json.loads((ROOT/'archive_verified.json').read_text());assert digest(src)==provided['zip']
    qa=ROOT/'portable_qa';qa.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=qa)as tmp:
        folder=Path(tmp)/'unpacked';folder.mkdir()
        with zipfile.ZipFile(src)as z:
            for name in z.namelist():assert not Path(name).is_absolute()and '..'not in Path(name).parts
            z.extractall(folder)
        for p in folder.glob('*.html'):
            parser=Assets();parser.feed(p.read_text());missing=[v for v in parser.assets if not (p.parent/v).is_file()];assert not missing,(p,missing)
        with browser(Path(tmp)/'profile')as c:
            c.go((folder/'results.html').as_uri());assert c.evaluate('document.querySelectorAll("table").length')>=4
            cases={}
            for page in ('fit','validation','test'):
                c.go((folder/(page+'.html')).as_uri())
                probe="""(async()=>{const samples=[];for(let i of [0,cases.length-1]){
                  el('case').selectedIndex=i;choose();await Promise.all(imgs.map(x=>x.decode()));draw();el('time').value=el('time').max;draw();
                  if(imgs.length!==6||!imgs.every(x=>x.complete&&x.naturalWidth>=64)||document.querySelectorAll('.views canvas').length!==12)throw Error('Missing six dual-camera films');
                  samples.push({id:active.id,query_counts:active.arms.map(a=>a.calls),image_widths:imgs.map(i=>i.naturalWidth)})}
                  document.querySelector('details').open=true;await document.querySelector('details img').decode();
                  return {enrolled:cases.length,samples,local_figure_width:document.querySelector('details img').naturalWidth}})()"""
                cases[page]=c.evaluate(probe)
            assert not c.errors and not c.http_failures
            c.screenshot(qa/'disconnected.png')
        record(qa/'verified.json',dict(zip=digest(src),bytes=src.stat().st_size,entry='results.html',checked=cases,
            method='Verified the delivered copy under file:// with no server; every static local link resolved, each source/validation/target reader decoded its real exterior/wrist film strips in Chrome and sought to a shared terminal tick.'))
if __name__=='__main__':
    while not (ROOT/'archive_verified.json').is_file():time.sleep(30)
    check()
