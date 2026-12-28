"""Serve the public-facing research artifacts, bound only to this workstation."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote,urlsplit

ROOT=Path('/media/raghav/HardDrive1/ActionTokenisation')
FOLDERS={'continuity_study','continuity_foundation','continuity_medium','continuity_wait','continuity_grip',
         'continuity_audit','continuity_control','continuity_motion','continuity_acquisition','continuity_events',
         'continuity_camera','continuity_approach','continuity_pose','continuity_reference','continuity_shift','continuity_transfer'}
FORMATS={'.html','.js','.css','.jpg','.jpeg','.png','.svg','.pdf','.webp','.mp4','.csv','.json','.md','.rrd','.zip','.webm'}


class Reader(SimpleHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path=='/':
            self.send_response(302);self.send_header('Location','/continuity_study/index.html');self.end_headers();return
        super().do_GET()

    def send_head(self):
        path=unquote(urlsplit(self.path).path).strip('/')
        parts=Path(path).parts
        if not parts or parts[0] not in FOLDERS or '..' in parts:
            self.send_error(404);return None
        real=(ROOT/path).resolve()
        if real.is_dir():real=real/'index.html'
        if not real.is_relative_to(ROOT/parts[0]) or real.suffix.lower() not in FORMATS or not real.is_file():
            self.send_error(404);return None
        return super().send_head()

    def list_directory(self,path):
        self.send_error(404)
        return None


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8850)
    port=parser.parse_args().port
    ThreadingHTTPServer(('127.0.0.1',port),functools.partial(Reader,directory=str(ROOT))).serve_forever()
