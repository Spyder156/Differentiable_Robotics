"""Mirror real-motor records and fit on a distinct GPU with test costs withheld."""
import argparse
from pathlib import Path
import shlex
import subprocess
import time


def run(root,finish_only=False):
    a='root@213.173.110.156';c='root@149.36.0.171';key=str(Path.home()/'.runpod/ssh/runpodctl-ssh-key')
    fitting='/dev/shm/expected_replacement';motor='/workspace/aktok/multichunk/foundation/expected_replacement'
    def ssh(port):
        return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-i',key,'-p',str(port)]
    def remote(host,port,command,check=True):
        return subprocess.run([*ssh(port),host,command],check=check)
    def move(port,src,dest):
        return subprocess.run(['rsync','-rt','--delay-updates','--exclude=*.part','-e',shlex.join(ssh(port)),src,dest],check=True)
    def poll(host,port,path):
        while remote(host,port,'test -s '+path,False).returncode:time.sleep(12)
    if finish_only:
        poll(a,28201,fitting+'/heads/lock.json')
    else:
        poll(c,23063,motor+'/train.complete')
        move(23063,c+':'+motor+'/train_draws',str(root)+'/')
        if len(list((root/'train_draws').glob('*.npz')))!=480:raise ValueError('Incomplete source collection')
        move(28201,str(root/'train_draws'),a+':'+fitting+'/')
        p=subprocess.Popen([*ssh(28201),a,f'cd {fitting} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0 python -u code/precise_fit.py . >fit.log 2>&1'])
        poll(c,23063,motor+'/complete')
        for name in ['test_draws','complete','test.complete','train.complete','run.log','worker.log']:
            move(23063,c+':'+motor+'/'+name,str(root)+'/')
        if len(list((root/'test_draws').glob('*.npz')))!=160:raise ValueError('Incomplete target collection')
        print('All 3360 new released-motor proposals archived',flush=True)
        if p.wait():raise RuntimeError('Inspect A fitting log')
    move(28201,a+':'+fitting+'/heads',str(root)+'/')
    move(28201,a+':'+fitting+'/fit.log',str(root)+'/')
    if not (root/'heads/lock.json').is_file():raise ValueError('Missing prospective policy lock')
    move(28201,str(root/'test_draws'),a+':'+fitting+'/')
    remote(a,28201,f'cd {fitting} && python -u code/score.py . >score.log 2>&1')
    for name in ['score.log','results.json']:move(28201,a+':'+fitting+'/'+name,str(root)+'/')
    print('Blind predictions and independent two-draw outcome archived',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--finish-only',action='store_true');args=cli.parse_args();run(args.root,args.finish_only)

