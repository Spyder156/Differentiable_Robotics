"""Stream published intact model bytes without loading another state dict on the worker."""
import socket,sys


def main(key):
    sock=socket.socket(socket.AF_UNIX);sock.connect('/tmp/fair_motion_intact_v1.sock')
    with sock:
        sock.sendall(key.encode()+b'\n');buf=sock.makefile('rb');size=int.from_bytes(buf.read(8),'little');assert size
        while size:
            chunk=buf.read(min(size,1<<20));assert chunk
            sys.stdout.buffer.write(chunk);size-=len(chunk)

if __name__=='__main__':main(sys.argv[1])
