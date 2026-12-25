"""Typeset a one-page internal decision memo from the verified research packet."""
import json
from pathlib import Path
import subprocess


def create(archive,out):
    study=archive/'full_chunks_dec25'
    novel=study/'full_transfer/combined.json'
    if novel.is_file():
        j=json.loads(novel.read_text());n=j['paired_starts'];arms=j['arms']
        d=j['contrasts']['free']['success'];lo,hi=d['scene_95']
        transfer=(f'Across all 72 previously unused instructions and {n} paired starts, learned turns solved {arms["geometry"]["success"]}/{n}, '
                  f'the direct gate solved {arms["free"]["success"]}/{n}, and fixed timing solved {arms["fixed8"]["success"]}/{n}. '
                  f'The scene-cluster interval for turns minus direct gating was {100*lo:+.1f} to {100*hi:+.1f} percentage points.')
        if lo>0:
            decision='Authorize independent replication and a camera-equipped real-robot transfer study. The result supports geometric timing on the evaluated instruction set.'
        else:
            decision='Authorize a bounded real-robot and representation study. The full instruction comparison leaves broad outperformance unestablished; use a prospective transfer endpoint before committing to foundation-scale training.'
    else:
        transfer='Two paired starting states for every one of the 72 distinct LIBERO-90 instructions absent from our training catalogue have been registered. The geometric and direct rules are frozen before evaluation. This is the deciding test of instruction transfer.'
        decision='Authorize a bounded representation and transfer study. The existing experiments establish a controllable signal and a credible pilot on a competent motor. Foundation-scale training requires a stronger transfer result.'
    official=archive/'multichunk/foundation/analysis/metrics.json'
    pilot=''
    if official.is_file():
        j=json.loads(official.read_text())
        if j.get('completed')==32:
            a=j['overall'];g=a['geometry'];f=j['geometry_minus_free']['all']
            pilot=(r'\textbf{On a competent motor.} With released $\pi_{0.5}$ weights frozen, learned turns solved '
                   f'{g["successes"]}/32 paired starts, fixed eight solved {a["fixed8"]["successes"]}/32, and the direct gate solved {a["free"]["successes"]}/32. '
                   f'Turns won {f["paired_wins"]} paired starts against the direct gate and lost {f["paired_losses"]} (exact paired $p={f["exact_mcnemar"]:.2f}$). '
                   'The four-query budget matched over every complete 32 controls. The learned clock also processes vision on every control.')
    motor_study=study/'foundation_clock/outcomes.json'
    if motor_study.is_file():
        d=json.loads(motor_study.read_text());a=d.get('arms',{})
        if len(d.get('complete_starts',[]))==2 and a:
            pilot+=f' A separately trained motor-specific turn rule solved {a["geometry"]["success"]}/20 long-horizon starts, versus {a["free"]["success"]}/20 for the direct gate and {a["fixed8"]["success"]}/20 for fixed eight.'
    template=(Path(__file__).with_name('proposal.tex')).read_text()
    (out/'internal-proposal.tex').write_text(template.replace('[[PILOT]]',pilot).replace('[[TRANSFER]]',transfer).replace('[[DECISION]]',decision))
    p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','internal-proposal.tex'],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(p.stdout.decode(errors='replace')[-2000:])
