"""Preserve the original producer and hand its eight owned engines to the extended roster."""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def main(a):
    while time.time() < a.until:
        if all(len(list((a.root/"trials"/(m+"_11")).glob("*_i12.npz"))) == 40
               for m in ("fixed","direct","turn")):
            break
        time.sleep(2)
    else:
        raise TimeoutError("original primary roster did not finish before handoff")
    subprocess.run(["systemctl","--user","stop",a.original_unit],check=True)
    # An SSH connection without a TTY may leave its process executing until the next acknowledged packet.
    # Match exclusively our producer's exact entry, physical port and process name.
    ssh=["ssh","-o","BatchMode=yes","-i",str(a.identity.expanduser()),"-p",str(a.port),a.destination]
    pat=f"^python -u code/rollouts.py . --port {a.native_port} --width {a.original_width} "
    cmd=f"pids=$(pgrep -f '{pat}' || true); if [ -n \"$pids\" ]; then kill -TERM $pids; fi"
    subprocess.run(ssh+[cmd],check=True)
    time.sleep(3)
    code=Path(__file__).resolve().with_name("relay.py")
    args=[sys.executable,"-u",str(code),str(a.root),"--remote",a.remote,"--entry","rollouts_next.py",
          "--identity",str(a.identity),"--port",str(a.port),"--destination",a.destination,
          "--native-port",str(a.native_port),"--width",str(a.width),"--until",str(a.until)]
    subprocess.run(args,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--remote",required=True)
    p.add_argument("--original-unit",required=True)
    p.add_argument("--identity",type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--destination",required=True)
    p.add_argument("--native-port",type=int,default=27710)
    p.add_argument("--width",type=int,default=8)
    p.add_argument("--original-width",type=int,default=8)
    p.add_argument("--until",type=float,required=True)
    main(p.parse_args())
