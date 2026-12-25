"""Build an offline paper from verified project evidence. Store figures and PDFs on the study HDD."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from build_figures import build


def load(p):
    return json.loads(p.read_text())


def table(headers,records):
    columns='l'+'r'*(len(headers)-1)
    lines=['\\begin{center}\\small\\begin{tabular}{'+columns+'}\\toprule',
           ' & '.join(headers)+r' \\ \midrule']
    for row in records:lines.append(' & '.join(str(x).replace('_',r'\_') for x in row)+r' \\')
    return '\n'.join(lines+['\\bottomrule\\end{tabular}\\end{center}'])


def primary(archive):
    root=archive/'multichunk'
    body=r"""The principal native comparison starts each episode from reset and repeatedly predicts actions until task completion or the suite horizon. It includes 30 familiar instruction names and ten LIBERO-10 instructions excluded from controller training. Physical starts are paired across methods and seeds. The native decision rule and the exact-quota intervention are separate deployments. The anchor reference on three sentinel starts reproduced 485 archived applied control commands, pre-action states and sampled camera images exactly. At the same observations, the zero-adaptation streaming controller differed by at most $2.38\times10^{-7}$ in native action units.

On a separate full-demonstration replay of the 379 omitted-task demonstrations, the unmodified anchor had normalized action MAE 0.8254. The matched fixed, geometric and free policies achieved 0.7832, 0.7934, and 0.8015. With the same quota the geometric and free policies achieved 0.7922 and 0.8030, respectively. These are imitation errors with observed histories. They do not measure native episode completion."""
    complete=[]
    for p in (root/'analysis').rglob('*.json'):
        j=load(p)
        if 'groups' not in j:continue
        for group,g in j['groups'].items():
            if not isinstance(g,dict) or not g.get('arms'):continue
            arms=g['arms']
            if set(arms)!={'fixed','geometry','free'}:continue
            if group.lower() not in ('familiar','seen','unseen','held_out','heldout','10','all','trained','omitted'):continue
            sample=min(x['rollouts'] for x in arms.values())
            complete.append((sample,group,arms,p.name))
    if complete:
        lines=[];used={}
        for n,group,arms,name in sorted(complete,key=lambda x:-x[0]):
            if group in used:continue
            used[group]=name
            for arm in ('fixed','geometry','free'):
                a=arms[arm];lines.append([group,arm,a['successes'],a['rollouts'],f"{a.get('calls_per_100',a.get('calls_per_100_steps',0)):.2f}"])
        body+='\n\nComplete matched native waves available at rendering time are reported below.\n'
        body+=table(['Cohort','Policy','Solved','Rollouts','Calls/100'],lines)
    else:body+='\n\nThe preregistered native scoreboard is still accumulating complete paired cohorts at this revision.'
    return body


def anticipation(study):
    body=r"""\paragraph{Anticipatory token content.} A separate planner predicts a piecewise-linear latent path from the current enriched history and the prior high-level displacement. At the beginning of a 20-control block, a geometric head reads predicted turns at durations 6, 10 and 14. Its selected endpoint supplies the displacement to the feedback decoder. A second segment fills the rest of the block. Thus every complete block uses two plans. A free head directly scores durations from the same context; the fixed arm uses ten. Training enumerates the three possible segmentations, compares their decoded action costs, and anchors the predicted path to demonstration state displacements. Future states enter only as training targets. A content intervention uses a common predetermined alternating clock and exchanges the selected endpoint for the ten-step prediction."""
    folder=study/'forecast/models'
    reports=sorted(folder.glob('*.json'))
    if len(reports)==9:
        lines=[]
        for mode in ('fixed','geometry','free'):
            rows=[load(folder/f'{mode}_{seed}.json')['metrics']['test'] for seed in (11,22,33)]
            mean=lambda k:sum(r[k] for r in rows)/len(rows)
            lines.append([mode,f"{mean('normalized_action_l1'):.4f}",f"{mean('fixed10_l1'):.4f}",f"{mean('hindsight_l1'):.4f}"])
        body+='\n\nThe following normalized imitation errors average three seeds on 240 sampled held-out windows per seed. Hindsight selects the lowest-cost candidate after observing the expert controls.\n'
        body+=table(['Planner','Own schedule','Force 10','Hindsight'],lines)
    path=study/'forecast/native_summary.json'
    if path.exists():
        result=load(path);lines=[]
        for stage in result.get('complete',[]):
            for mode,stats in stage['arms'].items():
                lines.append([stage['seed'],stage['init'],stage['cohort'],mode,stats['success'],stats['n']])
        if lines:body+='\n\n'+table(['Seed','Start','Task set','Arm','Solved','Trials'],lines[:40])
    return body


def forks(study):
    body=r"""\paragraph{A physical intervention on one interior token.} The competent controller executes from reset. A preassigned block begins at step 20, 40, 60 or 80. From a verified common state, one branch opens the second token after five controls and the other after fifteen, with the compensating duration completing the same 20-control block. Both then resume the original ten-step clock. Each branch uses independent single-image inference. The split excludes task names from the fitted gate; the anchor itself previously saw the 30 familiar names. LIBERO-10 is also excluded from anchor fitting. Binary terminal task success determines the learning target. Trials ending before the intervention remain in the intention-to-treat denominator."""
    path=study/'token_forks_singleton/comparison.json'
    if path.exists():
        j=load(path);lines=[]
        for s in ('train','calibration','test','novel_suite'):
            q=j[s];lines.append([s,q['n'],q['early_only'],q['late_only'],q['success']['geometry'],q['success']['free'],q['oracle']])
        body+='\n\n'+table(['Split','Trials','Only early','Only late','Turn','Free','Oracle'],lines)
    return body


def main(archive):
    scripts=Path(__file__).resolve().parent;study=archive/'full_chunks_dec25';out=study/'paper'
    build(archive,out)
    shutil.copyfile(scripts/'manuscript.tex',out/'manuscript.tex')
    for name,body in [('native',primary(archive)),('forecast',anticipation(study)),('fork',forks(study))]:
        (out/f'{name}_results.tex').write_text(body+'\n')
    for _ in range(2):
        p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(p.stdout.decode(errors='replace')[-2000:])
    print(out/'manuscript.pdf')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    main(p.parse_args().archive)
