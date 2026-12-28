"""Switch off ordinal slots ONLY in the clock of a frozen historical actor."""
import argparse,json,os,sys,time
from pathlib import Path
import torch
from data import Bank
from fit_joint import batch,eligible
from joint import JointActor,distribution
from native import atomic_json
from protocol_time import sha

class NoSlotClock(JointActor):
    def observe(self,z,q,prev,tick,lang):
        mem,_=super().observe(z,q,prev,tick,lang)
        zn=(z-self.vm)/self.vs
        x=self.visual(zn,(q-self.qm)/self.qs,prev,tick.float(),lang)
        h=self.context(x)
        return mem,zn+self.expand(h)

def register(root,base):
    for d in ('models','locks','native','logs'): (root/d).mkdir(parents=True,exist_ok=True)
    inputs=root/'inputs'
    if not inputs.exists():inputs.symlink_to(base/'inputs',target_is_directory=True)
    d=json.loads((base/'protocol.json').read_text());spec=dict(cases=d['cases'],seeds=d['seeds'],methods=['turn'],registered_as='Secondary native intervention following identification of ordinal-only bend on fixed histories. All 80 cases from the original comparative study reused. The historical trained motor sees identical recalculated original memory; only the path passed to the old geometric gate is recalculated with ordinal slot positions removed. All other clock inputs, weights, thresholds and noise retained. For each seed compare the source-window duration distribution of this ablated clock and existing ordinary old turn, with two motor launches per 12 controls. No new network fit or target-outcome choice.',parent=sha(base/'protocol.json'),wrapper=sha(base/'code/positional_clock.py'),native_runtime=sha(base/'legacy/code/native_joint.py'))
    p=root/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==spec
    else:atomic_json(p,spec)
    return spec

@torch.inference_mode()
def prepare(root,base,spec):
    bank=Bank(base,('validation',));va=eligible(bank,'validation')[::19]
    for s in spec['seeds']:
        weight=base/'legacy/models'/f'turn_{s}.pt';blob=torch.load(weight,map_location='cpu',weights_only=True)
        net=NoSlotClock('turn').cuda().eval();net.load_state_dict(blob['state'])
        ref=JointActor('turn').cuda().eval();ref.load_state_dict(blob['state'])
        rates=[];err=0.;bends=[];original=[]
        for t in va.split(24):
            x,_,_=batch(bank,t)
            with torch.autocast('cuda',torch.bfloat16):
                mem,z=net.observe(*x);orig_mem,z_orig=ref.observe(*x)
                plan=net.plan(mem)[0];orig_plan=ref.plan(orig_mem)[0]
                prob,b=net.hazard(mem,z);_,ob=ref.hazard(orig_mem,z_orig)
            err=max(err,float((plan-orig_plan).abs().max()));bends.append(b);original.append(ob)
            rates.append(distribution(prob.reshape(len(t),6)[:,1:],'turn'))
            assert torch.equal(mem,orig_mem) and torch.equal(plan,orig_plan)
        durations=torch.cat(rates).mean(0).tolist();pt=root/'models'/f'turn_{s}.pt'
        # Store an unchanged state plus the prospectively measured no-slot duration calibration.
        updated=dict(blob);updated['selected']=dict(blob['selected'],duration_weights=durations)
        tmp=pt.with_suffix('.part');torch.save(updated,tmp);tmp.replace(pt)
        receipt=dict(weight=sha(pt),protocol=sha(root/'protocol.json'),original_weight=sha(weight),validation_windows=len(va),original_motor_plan_max_error=err,
                     source_duration=durations,original_bend=float(torch.cat(original).median()),clock_without_slot_bend=float(torch.cat(bends).median()))
        atomic_json(root/'locks'/f'turn_{s}.json',receipt)
    (root/'locked').touch()

def main(base,mode):
    root=base/'clock_only';spec=register(root,base)
    if mode=='prepare':
        if not (root/'locked').exists():prepare(root,base,spec)
        return
    import native_joint
    native_joint.JointActor=NoSlotClock
    native_joint.main(root,8)
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
