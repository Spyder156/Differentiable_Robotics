"""Package the central study reader, actual movies, native replays and referenced score records."""
import hashlib,json,sys,zipfile
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from pathlib import Path

class LocalReferences(HTMLParser):
    """Collect relative resources used by a nested report."""
    def __init__(self):
        super().__init__()
        self.references = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"href", "src"} and value:
                ref = urlsplit(value)
                if not ref.scheme and not ref.netloc and ref.path:
                    self.references.add(unquote(ref.path))


def package(root):
    reader=root/'reader';html=(reader/'index.html').read_text()
    begin=html.index('const DATA=')+len('const DATA=')
    data,n=json.JSONDecoder().raw_decode(html[begin:]);files={}
    def add(src,dst):
        if not src.is_file():raise FileNotFoundError(src)
        files[dst]=src
    for name in ('architecture.png','architecture.pdf'):add(reader/name,name)
    for name in ('timing-failures.png','timing-failures.pdf','observed-attention.png','observed-attention.pdf','mixer-trace.png','mixer-trace.pdf','camera-motion.png','camera-motion.pdf','solver-geometry.png','solver-geometry.pdf','optical-sampling.png','optical-sampling.pdf','fixed-cutter-original.png','fixed-cutter-original.pdf','fixed-cutter-fresh.png','fixed-cutter-fresh.pdf'):
        if (reader/name).is_file():add(reader/name,name)
    for c in data['clips']:
        for p in c['paths']:
            for view in ('camera','wrist'):
                if content:=p.get(view):
                    name=content['url'];add(reader/name,name)
    # Each component's complete illustrated reader remains available separately on the HDD.
    # The portable center links those cards to the underlying numeric evidence.
    bases={'camera':'camera/analysis.json','actor':'actor/native_scores.json','evidence':'evidence/physics_inventory.json'}
    for card in data['parts']:
        href=card.get('href')
        if not href:continue
        src=(reader/href).resolve();rel=src.relative_to(root)
        if src.parent==reader and src.suffix=='.html':
            add(src,src.name);card['href']=src.name;continue
        if rel.parts[:2]==("encoder_ablation","motor_view") and src.suffix==".html":
            base=root/"encoder_ablation/motor_view"
            for asset in base.rglob("*"):
                if asset.is_file():add(asset,"studies/camera-deployment/"+asset.relative_to(base).as_posix())
            card["href"]="studies/camera-deployment/index.html"
            continue
        pictured = (
            ("physical_time", "reader"), ("joint","plan_context","report"), ("turn_transfer","reader"), ("token_maturity","reader"), ("encoder_ablation","recovery_replication","reader"), ("encoder_ablation","path_area","report"), ("encoder_ablation","recovery_credit","reader"),
            ("encoder_ablation","token_recall","report"), ("dualview","ordered","native_view"),
            ("dualview","static","native_view"), ("joint","joint_chart","report"), ("short_holdout","seed_panel_2","viewer"),
            ("encoder_ablation","sensor_readout","report"), ("encoder_ablation","sensor_readout","third","reader"), ("encoder_ablation","recovery_early","reader"), ("encoder_ablation","recovery_timing","reader"), ("encoder_ablation","recovery_surprise","reader"), ("encoder_ablation","recovery_third","reader"),
        )
        if src.suffix==".html" and any(tuple(rel.parts[:-1])==d for d in pictured):
            base=src.parent
            for asset in base.rglob("*"):
                if not asset.is_file():continue
                add(asset,"studies/"+asset.relative_to(root).as_posix())
                if asset.suffix==".html":
                    refs=LocalReferences()
                    refs.feed(asset.read_text())
                    for link in refs.references:
                        target=(asset.parent/link).resolve()
                        if target.is_dir():target=target/"index.html"
                        add(target,"studies/"+target.relative_to(root).as_posix())
            card["href"]="studies/"+rel.as_posix()
            continue
        if src.suffix=='.html':
            if 'contrast' in rel.parts:src=root/'actor/contrast/paired_camera/precision/summary.json'
            elif 'attention across observed time' in card['name']:src=root/'actor/revision/scores.json'
            else:src=root/bases[rel.parts[0]]
        if src.suffix=='.rrd':new=src.name
        else:new='results/'+src.relative_to(root).as_posix()
        add(src,new);card['href']=new
    if "morning-brief.html" in files:
        asset="encoder_ablation/recovery_surprise/input_figures/wrist.png"
        if (root/asset).is_file():add(root/asset,"studies/"+asset)
    for src in [root/'native_scores.json',root/'clock/demo_timing.json',root/'clock/time_protocol.json',root/'joint/protocol.json',reader/'replay_selection.json']:
        if src.exists():add(src,'results/'+src.relative_to(root).as_posix())
    html=html[:begin]+json.dumps(data,separators=(',',':')).replace('</','<\\/')+html[begin+n:]
    dest=root/'robot-timing-study.zip';tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
        bundle.writestr('index.html',html)
        for dst,src in sorted(files.items()):
            if dst=="morning-brief.html":
                child=src.read_text().replace('="../encoder_ablation/','="studies/encoder_ablation/')
                bundle.writestr(dst,child)
            else:bundle.write(src,dst)
    with zipfile.ZipFile(tmp) as bundle:
        err=bundle.testzip();assert err is None,err
        names=set(bundle.namelist());assert all(p['href'] in names for p in data['parts'] if p.get('href'))
        assert not any(k.startswith('/') or '..' in Path(k).parts for k in names)
    tmp.replace(dest);summary=dict(files=len(files)+1,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),snapshot=data['updated'])
    (root/'reader_package.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':package(Path(sys.argv[1]).resolve())
