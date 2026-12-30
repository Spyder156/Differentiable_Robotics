"""Measure native working-set headroom before admitting optional workers on the shared GPU."""
from pathlib import Path
import time


def host_free():
    old=Path('/sys/fs/cgroup/memory');new=Path('/sys/fs/cgroup')
    if (old/'memory.limit_in_bytes').is_file():
        stat={k:int(v) for k,v in (x.split() for x in (old/'memory.stat').read_text().splitlines())}
        return int((old/'memory.limit_in_bytes').read_text())-int((old/'memory.usage_in_bytes').read_text())+stat['total_inactive_file']
    stat={k:int(v) for k,v in (x.split() for x in (new/'memory.stat').read_text().splitlines())}
    limit=(new/'memory.max').read_text().strip()
    if limit=='max':
        mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
        return mem['MemAvailable']
    return int(limit)-int((new/'memory.current').read_text())+stat['inactive_file']


def capacity(bytes_needed,deadline,device_bytes=0):
    if device_bytes:
        import torch
    while time.time()<deadline:
        if host_free()>=bytes_needed and (not device_bytes or torch.cuda.mem_get_info()[0]>=device_bytes):return True
        time.sleep(10)
    return False
