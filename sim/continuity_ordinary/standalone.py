"""Run the ordinary-credit cohort on its own simulator port and released motor process."""
import sys
from pathlib import Path
from multiprocessing.connection import Client
import torch
from natural import Sim
from field import run
from ordinary_report import verify,manifest

root=Path(sys.argv[1]);torch.set_num_threads(2)
sim=Sim(port=22745,server=str(root.parent/'continuity_foundation/code/components_server.py'),log=str(root/'ordinary/sim.log'))
try:
    with Client(sys.argv[2],family='AF_UNIX') as conn:
        run(root,sim,conn)
        conn.send(None)
finally:sim.close()
verify(root/'ordinary');manifest(root/'ordinary')
