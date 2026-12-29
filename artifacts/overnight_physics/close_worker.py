"""Verify independent local digests and native trial accounting before retiring our worker."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from score import read_case

H=Path('/media/raghav/HardDrive1/ActionTokenisation')
BASE=H/'overnight_physics'
def runremote(role,cmd):return subprocess.check_output(['bash','artifacts/dec28/remote.sh',role,cmd],text=True)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while block:=f.read(2**20):h.update(block)
    return h.hexdigest()
def audit(kind):
    role={'joint':'policy','clock':'clock'}[kind];dest=BASE/kind
    rec=H/'overnight_physics_workers'/role
    if (rec/'worker_retired.json').exists():return True
    worker='/workspace/overnight_'+kind
    if kind=='joint' and not (BASE/'short_holdout/policy_release.json').is_file():return False
    specfile=dest/'protocol.json'
    if not specfile.exists():return False
    spec=json.loads(specfile.read_text())
    if kind=='clock':
        if not all((dest/f'{phase}_{i}.complete').exists() for i in (0,1) for phase in ('all_rollout','replication','credit','active_eval','metric_eval','time_eval')):return False
        if not (dest/'heldout_credit.json').exists():return False
        ncases=sum(c['split']=='test' for c in spec['cases'])
        lock=json.loads((dest/'fit.lock.json').read_text());methods=set(lock['modes'])|{'fixed6','full10','geo_flow','blind'}
        expected={m:ncases for m in methods}
        folder=dest/'rollout'
        refs=list((dest/'reference').glob('*.npz'))
        assert len(refs)==sum(c['split']!='test' for c in spec['cases'])
        forks=sum(2*len(np.load(f)['chosen']) for f in refs)
        assert len(list((dest/'forks').glob('*.npz')))==forks
        rep=json.loads((dest/'replication_protocol.json').read_text())
        for m in rep['methods']:
            files=sorted((dest/'replication'/m).glob('*.npz'))
            if len(files)!=len(rep['cases']):return False
            for f in files:read_case(f,'clock')
        credit=json.loads((dest/'heldout_credit.json').read_text());nc=credit['physical_reference_cases'];nfk=len(credit['pairs'])
        assert len(list((dest/'credit_test/reference').glob('*.npz')))==nc
        assert len(list((dest/'credit_test/forks').glob('*.npz')))==2*nfk
        active=json.loads((dest/'active_protocol.json').read_text())
        for cohort,mode in active['policies']:
            files=sorted((dest/'active_rollout'/cohort/mode).glob('*.npz'))
            if len(files)!=len(active['test']):return False
            for f in files:read_case(f,'clock')
        if not (dest/'active_sampling_results.json').exists() or not (dest/'active_heldout_credit.json').exists():return False
        metrics=json.loads((dest/'metric_protocol.json').read_text())
        for metric in metrics['cohorts']:
            physical=sorted((dest/'metric_rollout'/metric/'prefix_turn').glob('*.npz'))
            if len(physical)!=len(active['test']):return False
            for f in physical:read_case(f,'clock')
        if not (dest/'metric_heldout_credit.json').exists():return False
        corrected=json.loads((dest/'time_protocol.json').read_text())
        for panel in ('comparison','new'):
            pairs=[('measured',m) for m in (corrected['modes'] if panel=='comparison' else ('prefix_turn','prefix_direct'))]
            if panel=='new':pairs.append(('nominal','prefix_direct'))
            for label,m in pairs:
                files=sorted((dest/'time_rollout'/panel/label/m).glob('*.npz'))
                if len(files)!=len(corrected[panel]):return False
                for f in files:read_case(f,'clock')
        dirs='alias_check.json time_fit time_rollout models reference forks rollout replication credit_test active_source active_fit active_rollout metric_fit metric_rollout'
    else:
        if not all(p.is_file() for p in (BASE/'clock_transfer/verified.json',dest/'joint_chart/verified.json')):return False
        if not all((dest/f).exists() for f in ('native.complete','renewal_native.complete','strong_native.complete','seconds/native.complete','pick_transfer/complete','gentle_transfer/complete','representation_parts/traces.json','plan_context/verified.json')):return False
        expected={f'{m}_{s}_{timing}':len(spec['cases']) for m in spec['methods'] for s in spec['seeds']
                  for timing in ([m,'duration_draw'] if m in ('turn','inertial_turn') else [m])}
        folder=dest/'native';totals={}
        for family in ('renewal','strong'):
            free=json.loads((dest/(family+'_protocol.json')).read_text());count=0
            for rule in free['rules']:
                for seed in free['seeds']:
                    for timing in ([rule,'duration_draw'] if rule=='turn' else [rule]):
                        files=sorted((dest/(family+'_native')/f'{rule}_{seed}_{timing}').glob('*.npz'))
                        if len(files)!=len(free['cases']):return False
                        for f in files:read_case(f,family)
                        count+=len(files)
            totals[family]=count
        measured=json.loads((dest/'seconds/protocol.json').read_text())
        for seed in measured['seeds']:
            for mode in ('inertial_turn','duration_draw'):
                files=sorted((dest/'seconds/native'/f'inertial_turn_{seed}_{mode}').glob('*.npz'))
                if len(files)!=len(measured['cases']):return False
                for f in files:read_case(f,'joint')
        dirs='representation_parts gentle_transfer plan_context transfer_turns pick_transfer seconds/models seconds/native seconds/locks models locks native renewal_models renewal_native strong_models strong_native strong_source'
    for name,n in expected.items():
        files=sorted((folder/name).glob('*.npz'))
        if len(files)!=n:return False
        for f in files:read_case(f,kind)
    # All independent producer digests must match the persisted local records.
    remote=runremote(role,f'cd {worker} && find {dirs} -type f ! -name "*.part" ! -name "*.pyc" ! -path "*/__pycache__/*" -print0 | sort -z | xargs -0 -r sha256sum')
    checked=0
    for line in remote.splitlines():
        checksum,name=line.split('  ',1);f=dest/name
        if not f.exists() or digest(f)!=checksum:return False
        checked+=1
    assert checked>=sum(expected.values())
    (dest/'producer_sha256.txt').write_text(remote)
    (dest/'closure.json').write_text(json.dumps(dict(native_trials=sum(expected.values()),replication_trials=(len(rep['methods'])*len(rep['cases']) if kind=='clock' else 0),free_running_trials=(totals if kind=='joint' else {}),methods=expected,
       matched_remote_digests=checked,verified_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())),indent=2))
    subprocess.run([sys.executable,'artifacts/dec28/workers.py','retire',role],check=True)
    return (rec/'worker_retired.json').exists()
if __name__=='__main__':
    os.environ['AKTOK_WORKER_STUDY']='overnight_physics'
    kind=sys.argv[1]
    if '--wait' in sys.argv:
        while True:
            try:
                if audit(kind):break
            except (FileNotFoundError,subprocess.CalledProcessError) as e:print(type(e).__name__,str(e)[:180],flush=True)
            time.sleep(45)
    else:print(audit(kind))
