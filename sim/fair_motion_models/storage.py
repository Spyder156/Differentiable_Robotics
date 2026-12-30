"""Bounded in-memory artifact service for the disk-constrained original worker."""
import hashlib
import json
import socket
import threading
from pathlib import Path

SOCKET='/tmp/fair_motion_outputs_v1.sock'


class Artifacts:
    def __init__(self):
        self.values={};self.hashes={};self.lock=threading.Lock()
        self.server=socket.socket(socket.AF_UNIX);self.server.bind(SOCKET);self.server.listen(5)
        threading.Thread(target=self.serve,daemon=True).start()

    def put(self,name,data):
        if isinstance(data,dict):data=(json.dumps(data,indent=2,allow_nan=False)+'\n').encode()
        with self.lock:
            sha=hashlib.sha256(data).hexdigest()
            if name in self.hashes:assert self.hashes[name]==sha
            self.values[name]=data;self.hashes[name]=sha
        return sha

    def serve(self):
        while True:
            conn,_=self.server.accept()
            with conn:
                try:
                    f=conn.makefile('rb');key=f.readline(1024).decode().strip()
                    with self.lock:data=json.dumps(self.hashes).encode() if key=='list' else self.values[key]
                    conn.sendall(len(data).to_bytes(8,'little'));conn.sendall(data)
                except (BrokenPipeError,ConnectionResetError,KeyError):pass


def get(key):
    sock=socket.socket(socket.AF_UNIX);sock.connect(SOCKET)
    with sock:
        sock.sendall(key.encode()+b'\n')
        f=sock.makefile('rb');size=int.from_bytes(f.read(8),'little');raw=f.read(size);assert len(raw)==size
        return raw


if __name__=='__main__':
    import sys
    sys.stdout.buffer.write(get(sys.argv[1]))
