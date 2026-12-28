"""Deploy a frozen camera/state observer on an actual fresh LIBERO prefix before the next physical command."""
import os,sys,json,signal
from pathlib import Path
from multiprocessing.connection import Listener
import torch
from recovery_reader import Reader,R,S
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest");net=Reader(False);lock=json.loads((S/"decision_lock.json").read_text())
    threshold=lock["rules"]["prefix_all_decision_b50"]["threshold"];count=0
    with Listener(("127.0.0.1",22596),authkey=b"paired-native-evidence") as server:
        (S/"live_ready").write_text(str(os.getpid()))
        server._listener._socket.settimeout(3)
        while count<27:
            try:client=server.accept()
            except TimeoutError:
                if (S/"live_test.complete").exists():break
                continue
            with client as conn:
                d=conn.recv();x=net.extract(d);s=net.predict(x,d["close"],d["decision"])["prefix_all"][0]
                conn.send(dict(score=s,threshold=threshold,retry=bool(s<threshold)));count+=1
    (S/"live_reader.complete").write_text(str(count))
if __name__=="__main__":main()
