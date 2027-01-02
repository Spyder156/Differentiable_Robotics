"""Disable withdrawn native queues without signalling a shared process group."""
import os
from pathlib import Path
import signal
import time


ROOT = Path("/workspace/libero_backend_v1")
TARGETS = (["bash","code/held_queue.sh"],["bash","code/timing_queue.sh"],["bash","code/confirmation_queue.sh"])


def processes():
    output = {}
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            args = (entry/"cmdline").read_bytes().decode().strip("\0").split("\0")
            parent = int((entry/"status").read_text().split("PPid:")[1].split()[0])
            if (entry/"cwd").resolve() == ROOT:
                output[int(entry.name)] = (parent, args)
        except (OSError, ValueError, IndexError, UnicodeError):
            pass
    return output


def main():
    owned = processes()
    selected = {pid for pid,(_,argv) in owned.items()
                if argv in TARGETS or (len(argv)==4 and argv[:2]==["bash","code/one_held.sh"] and argv[3]!="native")}
    for _ in range(8):
        selected |= {p for p,(parent,_) in owned.items() if parent in selected}
    for pid in selected:
        args=owned[pid][1]
        assert not ("--arm" in args and args[args.index("--arm")+1]=="native")
        assert not (args[:2]==["bash","code/one_held.sh"] and args[-1]=="native")
    for pid in sorted(selected):
        try: os.kill(pid, signal.SIGTERM)
        except ProcessLookupError: pass
    time.sleep(1)
    print("Stopped scoped native dispatchers",sorted(selected),flush=True)
    assert not (selected & set(processes()))


if __name__=="__main__":
    main()
