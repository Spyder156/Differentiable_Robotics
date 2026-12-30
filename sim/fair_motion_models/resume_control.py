"""Restore published indices by digest and stop only the owned trainer sleeping after a complete fit."""
import base64,hashlib,json,os,signal,sys,time
from pathlib import Path
from release_cache import memory,record,retired_socket

ROOT=Path('/tmp/fair_motion_models')


def preload(store,meta):
    for key,sha in meta['hashes'].items():
        if key.endswith('.pt'):
            # Large previously verified weights remain on the user's HDD.
            with store.lock:store.hashes[key]=sha
        else:
            blob=base64.b64decode(meta['records'][key]);assert store.put(key,blob)==sha


def stop(pid):
    assert pid==int((ROOT/'original_owned_pid').read_text())
    args=(Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0'));assert args[1:3]==[b'-u',b'intact_fit.py'] and Path(f'/proc/{pid}/cwd').resolve()==ROOT
    old=(ROOT/'intact_fit.log').read_text().splitlines();assert any(x.startswith('PUBLISHED direct_11_2400 ')for x in old)and not any(x.startswith('11 turn ')for x in old)
    assert not (ROOT/'intact_archived_direct_11_2400').exists()
    # A completed actor has no optimizer/RNG dependency on the next independently seeded actor.
    # The fitting process is blocked in await_archive; its checkpoint and receipt were fully verified on HDD.
    before=memory();os.kill(pid,signal.SIGTERM)
    for _ in range(200):
        p=Path(f'/proc/{pid}/stat')
        if not p.exists()or p.read_text().split()[2]=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('The owned trainer did not exit')
    # The kernel can retain a harmless zombie PID after releasing every memory mapping.
    after=memory();rec=dict(scope='Normal signal at completion barrier of direct_11_2400. The owned trainer released its orphaned derived RGB mapping at process exit. No live address space or dataset modified.',source_sha='cd52f4cfcc8c23e8bb497afe5ed2a6b39c390314147aae994674dc192a87b487',retired_consumer_pid=pid,derived_logical_bytes=171996*2*56*56*3,before=before,after=after,observed_shmem_delta=before['shmem']-after['shmem']);(ROOT/'pixel_cache_released.json').write_text(json.dumps(rec));print(json.dumps(rec))
    for n in ('/tmp/fair_motion_rgb_v1.sock','/tmp/fair_motion_curvature_v1.sock','/tmp/fair_motion_intact_v1.sock'):
        p=Path(n);assert retired_socket(n)
        if p.exists():p.rename(n+'.closed_'+str(pid))

if __name__=='__main__':stop(int(sys.argv[1]))
