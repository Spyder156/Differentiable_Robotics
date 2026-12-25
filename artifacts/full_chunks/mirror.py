"""Relay only research artifacts over SSH and merge disjoint native rows into the HDD archive."""
import argparse
import fcntl
from pathlib import Path
import shlex
import subprocess

REMOTE='/workspace/aktok/multichunk'


def transport(node,key):
    return shlex.join(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',str(key),'-p',node.rsplit(':',1)[1]])


def address(node):
    address,port=node.rsplit(':',1)
    if not port.isdigit():raise ValueError('Expected SSH target host:port')
    return address


def copy(source,destination,node,key,extra=()):
    subprocess.run(['rsync','-rtq','--safe-links','--omit-dir-times','--timeout=75',*extra,'-e',transport(node,key),source,destination],check=True)


def main(a):
    a.archive.mkdir(parents=True,exist_ok=True)
    with (a.archive/'.mirror.mutex').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _sync(a)


def _sync(a):
    first=address(a.primary)
    workers=[a.worker]+([a.shadow] if getattr(a,'shadow',None) else [])
    supplementary=getattr(a,'supplement',None)
    if supplementary:workers.append(supplementary)
    # Fitted models, cohort hashes and evaluation scripts are authorized project data.
    # No broader home directory, account configuration or authentication file is archived.
    for d in ('models','protocol','evaluation_code'):
        target=a.archive/d;target.mkdir(exist_ok=True)
        copy(f'{first}:{REMOTE}/{d}/',str(target)+'/',a.primary,a.key,('--exclude=__pycache__','--exclude=*.part'))
        for worker in workers:
            copy(str(target)+'/',f'{address(worker)}:{REMOTE}/{d}/',worker,a.key,('--exclude=__pycache__','--exclude=*.part'))
    if supplementary:
        for d in ('inertia_models','pixel_models'):
            target=a.archive/d;target.mkdir(exist_ok=True)
            copy(f'{first}:{REMOTE}/{d}/',str(target)+'/',a.primary,a.key,('--exclude=*.part',))
            copy(str(target)+'/',f'{address(supplementary)}:{REMOTE}/{d}/',supplementary,a.key)
    cache=a.archive/'cache';cache.mkdir(exist_ok=True)
    copy(f'{first}:{REMOTE}/cache/manifest.json',str(cache)+'/',a.primary,a.key)
    for worker in workers:
        copy(str(cache/'manifest.json'),f'{address(worker)}:{REMOTE}/cache/',worker,a.key)
    if a.include_native:
        for letter,node in zip(('a','b','c','d'),[a.primary,*workers]):
            host=address(node)
            local=a.archive/'devices'/letter;local.mkdir(parents=True,exist_ok=True)
            copy(f'{host}:{REMOTE}/native/',str(local)+'/',node,a.key,('--exclude=*.tmp','--exclude=*.mutex','--exclude=*.part'))
            if letter=='d' and (local/'val').is_dir():
                dst=a.archive/'native/val';dst.mkdir(parents=True,exist_ok=True)
                for trial in (local/'val').glob('pixel_*'):
                    subprocess.run(['rsync','-aq','--ignore-existing','--exclude=logs/',str(trial),str(dst)+'/'],check=True)
            if (local/'test').is_dir():
                dst=a.archive/'native/test';dst.mkdir(parents=True,exist_ok=True)
                subprocess.run(['rsync','-aq','--ignore-existing','--exclude=logs/',str(local/'test')+'/',str(dst)+'/'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',required=True,help='SSH user@host:port')
    p.add_argument('--worker',required=True,help='SSH user@host:port');p.add_argument('--key',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--include-native',action='store_true');p.add_argument('--shadow');p.add_argument('--supplement');main(p.parse_args())
