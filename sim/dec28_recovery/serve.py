"""Same-host RGB-only localization service shared by native physics processes."""
from pathlib import Path
from multiprocessing.connection import Listener
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import os,sys
import numpy as np
from vision import Locator
def main(root):
    sock=os.getenv('RECOVERY_VISION_SOCKET','/tmp/dec28_recovery_vision.sock')
    if os.path.exists(sock):os.unlink(sock)
    loc=Locator(root/os.getenv('RECOVERY_LOCATOR','locator.pt'));guard=Lock()
    def handle(conn):
        with conn:
            while True:
                try:payload=conn.recv()
                except EOFError:return
                if payload is None:return
                rgb=np.frombuffer(payload,dtype='uint8').reshape(-1,128,128,3).copy()
                with guard:xyz,c=loc(rgb)
                conn.send((xyz.tolist(),c.tolist()))
    with Listener(sock,family='AF_UNIX') as listener,ThreadPoolExecutor(12) as pool:
        while True:pool.submit(handle,listener.accept())
if __name__=='__main__':main(Path(sys.argv[1]))
