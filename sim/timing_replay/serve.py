"""Local preview server with byte-range seeking for the exported recordings."""
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation/timing_replay')
FILES={'index.html','bowl.mp4','bottle.mp4','mug_timing.mp4','mug_continue.mp4','robot_timing.rrd'}


class Preview(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(body=False)

    def do_GET(self):
        self.serve(body=True)

    def serve(self, body):
        name=urlsplit(self.path).path.removeprefix('/') or 'index.html'
        if name not in FILES: return self.send_error(404)
        path=ROOT/name
        size=path.stat().st_size
        start,end=0,size-1
        range_header=self.headers.get('Range')
        if range_header:
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',range_header)
            if match and any(match.groups()):
                a,b=match.groups()
                if a:
                    start=int(a)
                    end=min(end,int(b)) if b else end
                else:
                    start=max(0,size-int(b))
            else:
                start=size
            if start>end:
                self.send_response(416)
                self.send_header('Content-Range',f'bytes */{size}')
                self.end_headers()
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if range_header else HTTPStatus.OK)
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Type',mimetypes.guess_type(name)[0] or 'application/octet-stream')
        self.send_header('Content-Length',str(end-start+1))
        if range_header: self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        if body:
            with path.open('rb') as source:
                source.seek(start)
                remaining=end-start+1
                while remaining:
                    chunk=source.read(min(remaining,131072))
                    if not chunk: break
                    try: self.wfile.write(chunk)
                    except (BrokenPipeError,ConnectionResetError): break
                    remaining-=len(chunk)


if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',8843),Preview).serve_forever()
