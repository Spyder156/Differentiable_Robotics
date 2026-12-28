"""Freeze native sources, independent tasks, scheduled forces and training comparisons."""
import hashlib,json
from pathlib import Path

H=Path('/media/raghav/HardDrive1/ActionTokenisation')
DEST=H/'overnight_physics/clock'
def stamp(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def register():
    words=json.loads((H/'dec29_path_actor/transfer/native_language.json').read_text())
    medium=json.loads((H/'continuity_medium/protocol.json').read_text())
    lex={s:{i:v for i,v in enumerate(vs)} for s,vs in words.items()}
    lex['90']={v['task']:v['instruction'] for v in medium['instructions']}
    groups={
       'train':{'object':[0,1,2,3],'spatial':[0,1,2,3],'10':[0,1,2,3,5],'90':[2,14,29,59,64]},
       'val':{'object':[4],'spatial':[4],'10':[4],'90':[28]},
       'test':{'object':[6,8],'spatial':[7,9],'10':[6,7,8,9],'90':[12,50,63,72]}}
    phrases={k:{lex[s][i] for s,arr in g.items() for i in arr} for k,g in groups.items()}
    assert not (phrases['train'] & phrases['val'] or phrases['train'] & phrases['test'] or phrases['val'] & phrases['test'])
    rows=[]
    for split,g in groups.items():
        for init in {'train':[16,38], 'val':[21,42], 'test':[9,27,46]}[split]:
            for suite,ids in g.items():
                for task in ids:
                    for condition in (['clean','force'] if suite in ('spatial','object') else ['clean']):
                        rows.append(dict(suite=suite,task=task,init=init,condition=condition,split=split,
                            instruction=lex[suite][task],id=f'{suite}_t{task:02}_i{init:02}_{condition}'))
    spec=dict(geometry_dims=medium['geometry_dims'],alpha=medium['alpha'],k_min=medium['k_min'],cases=rows,
        methods=['fixed6','full10','geo_flow','blind','causal_direct','causal_turn','prefix_direct','prefix_turn','physical_turn','retrieval_turn','predictive_surprise'],
        confirm='Primary pair is enriched full-space prefix_turn vs parameter-matched prefix_direct on matched whole-task success. Report basic causal vs revisable prefix paired effects, constant schedules, contingencies and source credit. Learned methods have two π0.5 plan calls per complete 12 controls. Full10 executes all ten issued controls; GeoAAC is restricted to the same block budget. Keep all trials.',
        model='Each decision uses a window of previously observed exterior images, measured robot, applied commands, instruction, current held plan and timestamps. No future evaluation image, simulator object pose or native outcome is input. Earlier tokens may attend to later elements inside the observed prefix only. Curvature uses all 2304 representation coordinates; projection for plotting cannot affect a boundary. Replan benefit is supervised with continuations from identical native physical states. Full ordered actions and multi-horizon state change are auxiliary targets.',
        data='52 native training reference and 12 validation reference trajectories; four physical binary forks per episode when duration permits. Training and validation task IDs and exact instruction strings independent. Two of the training scenes share an instruction. Public released motor exposure to LIBERO is uncontrolled.',
        force='Short suites include a clean twin and a fixed-time bounded lateral force for three physical control intervals. World direction is seeded by initial state, identical across controllers. Integrate native rigid-body physics throughout. Record displacement as a manipulation check; no instantaneous scene translation. Quantify complete goal separately by condition.',
        source_credit='For each early (phase2) and late (phase10) action, change only the target block, then resume fixed6. Score complete goal plus time-integrated official task predicates and elapsed time. Report counts of actual terminal changes. Use common motor noise by query ordinal. Source-only thresholds, validation-only selection, no test fine tuning.',
        extra_words=stamp(H/'continuity_medium/new_language.npz'),seeds=[11,22,33])
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:path.write_text(json.dumps(spec,indent=2))
    print({g:sum(c['split']==g for c in rows) for g in groups})
if __name__=='__main__':register()
