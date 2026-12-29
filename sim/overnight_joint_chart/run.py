"""Run the registered ACT optimizer and native evaluator with a charted actor."""
import json
import os
from pathlib import Path
import sys
import strong
import native_renewal
from chart import ChartActor
from protocol import sha


def register(root):
    original=root.parent
    source=json.loads((original/'strong_protocol.json').read_text())
    cases=[c for c in source['cases'] if c['init']==(2 if c['suite']=='goal' else 9)]
    assert len(cases)==40
    spec=dict(source,cases=cases,rules=['turn','direct'],steps=3000,batch=10,
        comparison="Primary charted turn vs the original StrongActor turn at 40 previously recorded physical starts. Own three-seed source-duration control and secondary identically charted directly scored policy; all use identical physical initialization and 18k parent within seed. Baseline outcomes were inspected before enrollment. Current chart started from identity and all experimental choices precede its outcomes.",
        chart="Apply two smoothly bounded 64-to-64 signed shears and a positive diagonal scale on normalized 128-vectors, shared over 18 blocks: two halves of CLS followed by 16 spatial cells. No coordinates discarded. Model can neither mix cells nor alter the original camera backbone. Changes feed ordinary motor mixer and full-space action cut. Theoretical and sampled Jacobian extrema reported on the same held validation image cells.",
        credits="Reuse original ACT+ordered-action optimizer and validation code verbatim. All original random seeds, mini-batch and dropout sequencing are identical; all chart parameters initialize from zeros without drawing RNG. Inspect gradients from isolated timing allocation, holding ordered candidate costs numerically fixed, separately from gradients of the original ACT action loss. One historical raw strong ACT per rule and fit seed.",
        inputs={p:sha(original/p) for p in ('strong_protocol.json','code/strong.py','code/native_renewal.py',
            'code/joint.py','code/renewal.py','code/train_renewal.py','actor/actor.py','actor/fit.py','actor/data.py',
            'data/multichunk/cache/manifest.json')},
        code={p.name:sha(p) for p in sorted((root/'code').glob('*.py')) if p.name in ('chart.py','run.py','audit.py')},
        baseline={f'{rule}_{s}':sha(original/'strong_models'/f'{rule}_{s}.pt') for rule in ('turn','direct') for s in (11,22,33)},
        parents={str(s):sha(original/'strong_source'/f'bidi_{s}.pt') for s in (11,22,33)})
    dst=root/'strong_protocol.json'
    if dst.exists():assert json.loads(dst.read_text())==spec
    else:
        assert not list((root/'strong_models').glob('*.pt'))
        dst.write_text(json.dumps(spec,indent=2))
    return spec


def run(root,mode):
    spec=register(root)
    if mode=='register':return
    # Bind the constructor only inside this study's new process; the registered
    # training and execution functions on disk are unchanged.
    strong.StrongActor=ChartActor
    strong.RULES=tuple(spec['rules'])
    if mode=='fit':
        strong.register=lambda _:spec
        strong.main(root)
    elif mode=='native':
        import sim_client
        original=sim_client.Sim
        def isolated_sim(*,port,**kwargs):
            return original(port=26340+port-25520,**kwargs)
        sim_client.Sim=isolated_sim
        native_renewal.main(root,8,'strong')
    elif mode=='audit':
        from audit import diagnostics
        diagnostics(root)
    else:raise ValueError(mode)


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
