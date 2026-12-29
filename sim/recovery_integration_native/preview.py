"""Capture independently openable examples from the verified, local native player."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlencode


def capture(presentation,profile):
    browser=shutil.which("google-chrome") or shutil.which("chromium")
    if not browser:raise RuntimeError("A local Chrome or Chromium installation is required")
    data=json.loads((presentation/"scores.json").read_text());out=presentation/"previews";out.mkdir(exist_ok=True)
    records=[]
    for ex in data["examples"]:
        if ex["label"] not in ("option_rescues","option_harms"):continue
        row=next(r for r in data["rows"] if r["id"]==ex["id"])
        command=row["outcomes"]["early_active"];tick=min(command["steps"],command["fork"]+64)
        args={"case":row["id"],"left":"carry","right":"early_active","tick":tick}
        url=(presentation/"index.html").resolve().as_uri()+"?"+urlencode(args)+"#native-replay"
        image=out/(ex["label"]+".png")
        opts=[browser,"--headless","--no-sandbox","--disable-gpu","--disable-dev-shm-usage","--allow-file-access-from-files",
              "--hide-scrollbars","--user-data-dir="+str(profile.resolve()),"--window-size=1180,820",
              "--virtual-time-budget=1200","--screenshot="+str(image.resolve()),url]
        subprocess.run(opts,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        records.append(dict(example=ex["label"],condition=row["mode"],instruction=row["instruction"],**args,
                            carry_success=row["outcomes"]["carry"]["success"],option_success=command["success"]))
    (out/"cases.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("presentation",type=Path);p.add_argument("profile",type=Path)
    a=p.parse_args();capture(a.presentation,a.profile)
