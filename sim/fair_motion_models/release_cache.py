"""Release only this run's verified reconstructible pixel memfd after both RGB fits finish."""
import array,ctypes,json,os,signal,socket,stat,struct
from pathlib import Path

ROOT=Path('/tmp/fair_motion_models');SOCK=Path('/tmp/fair_motion_rgb_v1.sock');KNOWN='cd52f4cfcc8c23e8bb497afe5ed2a6b39c390314147aae994674dc192a87b487'


def main():
    for marker in ('archive.verified','curvature.verified','compact_mirrored.ready','curvature_mirrored.ready'):
        assert len((ROOT/marker).read_text().strip())==64
    assert stat.S_ISSOCK(SOCK.stat().st_mode)
    with socket.socket(socket.AF_UNIX)as c:
        c.connect(str(SOCK));pid,uid,gid=struct.unpack('3i',c.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12));cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert any(Path(os.fsdecode(x)).name=='pixels.py'for x in cmd)
        assert Path(f'/proc/{pid}/cwd').resolve()==ROOT or os.fsencode(str(ROOT/'pixels.py'))in cmd
        raw,rights,*_=c.recvmsg(8,socket.CMSG_SPACE(12));fds=array.array('i');fds.frombytes(rights[0][2]);assert len(fds)==3
        h=json.loads(c.makefile('rb').read(int.from_bytes(raw,'little')));assert h['sha256']==KNOWN and h['shapes'][0]==[[171996,2,56,56,3],'uint8']
        fd=fds[0];old=os.fstat(fd);expected=171996*2*56*56*3;assert old.st_size==expected and os.readlink('/proc/self/fd/'+str(fd)).startswith('/memfd:fair-motion-source')
        SOCK.rename(str(SOCK)+'.closed');libc=ctypes.CDLL(None,use_errno=True);res=libc.fallocate(fd,3,ctypes.c_longlong(0),ctypes.c_longlong(expected));assert res==0,(res,ctypes.get_errno())
        new=os.fstat(fd);assert new.st_size==expected and new.st_blocks==0
        for f in fds:os.close(f)
    os.kill(pid,signal.SIGTERM)
    item=dict(scope='Only the derived 56x56 stereo uchar memfd. Source parquet untouched. Existing intact actor decodes real 112x112 directly from originals.',source_sha=KNOWN,logical_bytes=expected,physical_before=old.st_blocks*512,physical_after=new.st_blocks*512,broker_pid=pid)
    (ROOT/'pixel_cache_released.json').write_text(json.dumps(item));print(json.dumps(item,indent=2))

if __name__=='__main__':main()
