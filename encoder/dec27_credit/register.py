"""Write the new-start native panel using the twelve previously registered unseen instructions."""
import json
from pathlib import Path
import argparse

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('previous',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();source=json.loads(a.previous.read_text())
    instructions=source['instructions']
    if len(instructions)!=12:raise ValueError('Expected twelve previously registered tasks')
    modes=['signed_1','direct_1','scalar_1','fixed8','shift_signed','signed_0']
    panel=[dict(suite=r['suite'],task=r['task'],init=i) for i in [11,29] for r in instructions]
    content=json.dumps(dict(instructions=instructions,native_panel=panel,modes=modes,primary='signed_1',primary_controls=['direct_1','fixed8']),indent=2)
    if a.dest.exists() and a.dest.read_text()!=content:raise ValueError('Registered panel changed')
    a.dest.write_text(content)
