"""Run a frozen native detection-to-recovery loop on independent states."""
from multiprocessing.connection import Listener
import json
import torch
from recovery_reader import Reader,S,R
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");reader=Reader(False)
    s=R/"tracking";frozen=json.loads((S/"decision_lock.json").read_text());threshold=frozen["rules"]["prefix_all_decision_b50"]["threshold"]
    with Listener(("127.0.0.1",22597),authkey=b"paired-native-evidence") as server:
        (s/"live.ready").touch()
        server._listener._socket.settimeout(3);count=0
        while count<27:
            try:client=server.accept()
            except TimeoutError:
                if (s/"live.complete").exists():break
                continue
            count+=1
            with client as c:
                d=c.recv();x=reader.extract(d);score=reader.predict(x,d["close"],d["decision"])["prefix_all"][0]
                c.send(dict(score=score,threshold=threshold,retry=bool(score<threshold)))
    (s/"live_reader.complete").touch()
if __name__=="__main__":main()
