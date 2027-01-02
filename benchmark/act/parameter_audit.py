"""Parameter populations for upstream ACT, the imitation path, and native return updates."""
import torch
from fit import R,ARMS,dump
from model import Policy
def main():
    result={}
    for a in ARMS:
        torch.manual_seed(11);m=Policy(a)
        pts=dict(m.named_parameters())
        native={n for n in pts if n.startswith(('stock.','vision.'))}
        bc=set(native)
        if m.geometric:bc|={n for n in pts if n in ('view','relative') or n.startswith(('attention.','norm.','norm2.','feed.','fuse.'))}
        ret={id(p) for p in m.return_params()} if a!='native' else set()
        result[a]=dict(upstream=sum(pts[k].numel() for k in native),stored=sum(p.numel() for p in pts.values()),
                       demo_likelihood_and_action_graph=sum(pts[k].numel() for k in bc),
                       policy_gradient_optimizer=sum(p.numel() for p in pts.values() if id(p) in ret),
                       policy_gradient_tensor_names=[k for k,p in pts.items() if id(p) in ret])
    dump(R/'profiles/parameter_counts.json',result)
if __name__=='__main__':main()
