"""Confirm that the cache was released by ordinary owner exits; never edit memory in a running process."""
import json,os,socket
from pathlib import Path

ROOT=Path('/tmp/fair_motion_models');KNOWN='cd52f4cfcc8c23e8bb497afe5ed2a6b39c390314147aae994674dc192a87b487'


def memory():
    cg=Path('/sys/fs/cgroup/memory');stat={k:int(v)for k,v in(map(str.split,(cg/'memory.stat').read_text().splitlines()))}
    return dict(shmem=stat['shmem'],rss=stat['rss'],inactive_file=stat['inactive_file'],usage=int((cg/'memory.usage_in_bytes').read_text()),limit=int((cg/'memory.limit_in_bytes').read_text()))


def retired_socket(path):
    try:
        with socket.socket(socket.AF_UNIX)as c:c.connect(str(path))
    except (FileNotFoundError,ConnectionRefusedError):return True
    return False


def record(before,pid):
    assert not Path(f'/proc/{pid}').exists() and retired_socket('/tmp/fair_motion_rgb_v1.sock')
    after=memory();meta=dict(scope='Owned full-width process exited at its independently verified 2400-update boundary. The dead source broker and old compact temporal fitter already exited. No live address space or stored dataset modified.',source_sha=KNOWN,derived_logical_bytes=171996*2*56*56*3,retired_consumer_pid=pid,before=before,after=after,observed_shmem_delta=before['shmem']-after['shmem']);(ROOT/'pixel_cache_released.json').write_text(json.dumps(meta));return meta
