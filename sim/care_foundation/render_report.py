"""Publish the measured report and the explicitly selected local evidence readers."""
import argparse
from pathlib import Path
from markdown_it import MarkdownIt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("markdown", type=Path)
    args=p.parse_args()
    reader=args.study/"foundation/reader"
    reader.mkdir(parents=True,exist_ok=True)
    links={"motor":"motor/reader","pace_replication":"pacing/confirmation/reader","pace":"pacing/reader","queue":"pacing/queue_correction/reader"}
    evidence=reader/"evidence";evidence.mkdir(exist_ok=True)
    source=args.markdown.read_text()
    scores=args.markdown.with_name("benchmarks.json")
    if scores.is_file():
        (reader/"benchmarks.json").write_bytes(scores.read_bytes())
    for label,part in links.items():
        target=(args.study/part).resolve()
        if not (target/"index.html").is_file():raise ValueError(target)
        public=evidence/label
        if not public.exists():public.symlink_to(target,target_is_directory=True)
        if public.resolve()!=target:raise ValueError(public)
        source=source.replace("("+str(target)+"/","(evidence/"+label+"/")
    body=MarkdownIt("commonmark",{"html":False}).enable("table").render(source)
    style="""
    :root{color-scheme:light;font-family:system-ui,sans-serif;color:#17292c;background:#f6f8f6}
    main{max-width:55rem;margin:0 auto;padding:3rem 1.35rem 5rem;background:#fff}
    h1,h2{line-height:1.12;letter-spacing:-.035em;text-wrap:balance}
    h1{font-family:Georgia,serif;font-size:clamp(2.1rem,5vw,3.7rem);font-weight:500;margin:0 0 1.5rem}
    h2{margin:3rem 0 .8rem;border-top:1px solid #cddbd7;padding-top:1.2rem;font-size:1.5rem}
    p{font-size:1rem;line-height:1.62}
    table{width:100%;border-collapse:collapse;margin:1.1rem 0;font-size:.93rem;font-variant-numeric:tabular-nums}
    th,td{padding:.62rem .5rem;border-bottom:1px solid #d9e1df;text-align:left}
    thead{background:#e9f0ed;color:#203e36}a{color:#006858;text-underline-offset:3px}
    @media(max-width:550px){main{padding:1.4rem .8rem}table{display:block;overflow-x:auto}td,th{min-width:4rem}}
    """
    page=f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LIBERO timing and pacing results</title><style>{style}</style><main>{body}</main></html>'
    temp=reader/"report.tmp";temp.write_text(page);temp.replace(reader/"index.html")


if __name__=="__main__":main()
