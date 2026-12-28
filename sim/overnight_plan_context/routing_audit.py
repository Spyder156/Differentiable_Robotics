"""Trace only the ordered action-cost gradient that passes through timing."""
from pathlib import Path
import sys
import torch
from data import Bank
from joint import distribution,ordered_cost
from fit import aligned
from context import ContextActor,source_forward
from plan_register import ARMS,SEEDS,sha,save

def run(root):
    torch.set_num_threads(2);bank=Bank(root,('train','validation'));windows=aligned(bank,'validation')[::19][:48]
    report={}
    for arm,(rule,vis) in ARMS.items():
        for seed in SEEDS:
            p=root/'models'/f'{arm}_{seed}.pt';net=ContextActor(rule,vis).cuda().eval()
            net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
            realized_energy=forecast_error=0.
            for t in windows.split(12):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    plans,y,scores,bend,_,prediction_error,_,_=source_forward(net,bank,t)
                realized_energy+=float((2*bend.detach()).square().mean())*len(t)
                forecast_error+=float(prediction_error.detach())*len(t)
                c=ordered_cost(plans.detach(),y).detach();w=distribution(scores,rule)
                # Centering removes numerical cancellation from arbitrary common costs.
                loss=(w*(c-c.mean(1,keepdim=True))).sum()/len(windows)
                loss.backward()
            params=dict(net.named_parameters());g={}
            for k in ('expand.weight','to_path.weight','command_key.weight','command_value.weight','expected_direction.weight','expected_size.weight','boundary.0.weight','cut_gain','action.weight'):
                grad=params[k].grad;g[k]=0. if grad is None else float(grad.float().norm())
            assert g['action.weight']==0 and g['expand.weight']>0 and g['to_path.weight']>0
            assert (g['expected_direction.weight']>0)==(arm=='visible_signed')
            if not vis:assert g['command_value.weight']==0
            report[arm+'_'+str(seed)]=dict(weight=sha(p),gradient=g,expected_turn_squared_error=forecast_error/len(windows),
                                          zero_turn_squared_error=realized_energy/len(windows),
                                          expected_turn_improvement_over_zero=1-forecast_error/max(1.e-12,realized_energy))
    save(root/'source/routing_gradients.json',dict(method="Frozen 48 deterministic source-validation windows. Only probability-weighted, detached factual ordered action costs enter this backward pass; auxiliary prediction and direct decoder losses are excluded. The controlled gradient into the decoder head is exactly zero.",source_indices=windows.tolist(),code=sha(Path(__file__)),models=report))
if __name__=='__main__':run(Path(sys.argv[1]))

