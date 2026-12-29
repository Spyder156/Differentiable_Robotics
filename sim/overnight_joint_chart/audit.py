"""Measure invertibility and the independent action and timing gradient routes."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from chart import ChartActor
from data import Bank
from fit import objectives
from renewal import marginal
from strong import LENGTH,WARM,INTERVAL
from train_renewal import fields,eligible
from protocol import sha


def chart_measure(chart, states):
    with torch.no_grad():
        z=states.reshape(-1,128).double().cpu();a,b,s=(v.double().cpu() for v in chart.parameters_of_map())
        n=min(len(z),72);z=z[torch.linspace(0,len(z)-1,n).long()]
        y,w=z.chunk(2,dim=-1);d1=(y@a.T).tanh();u=w+d1;d2=(u@b.T).tanh()
        A=(1-d1.square())[:,:,None]*a;B=(1-d2.square())[:,:,None]*b
        eye=torch.eye(64,dtype=z.dtype).expand(n,64,64)
        J=torch.cat([torch.cat([eye+B@A,B],2),torch.cat([A,eye],2)],1)*s[None,:,None]
        vals=torch.linalg.svdvals(J)
        norms=[float(torch.linalg.matrix_norm(v,2)) for v in (a,b)]
        L=np.prod([(v+np.sqrt(v*v+4))/2 for v in norms])
        lower=float(s.min()/L);upper=float(s.max()*L)
        assert float(vals.min())>=lower-1e-9 and float(vals.max())<=upper+1e-9
        transformed=chart(states);recovered=chart(transformed,inverse=True)
        return dict(source_cells=len(z),components_per_cell=128,global_width=2304,
                    shear_spectral=norms,guaranteed_min=lower,guaranteed_max=upper,
                    observed_min=float(vals.min()),observed_max=float(vals.max()),
                    absolute_logdet_per_cell=float(s.log().sum().abs()),
                    standardized_displacement_rms=float((transformed-states).square().mean().sqrt()),
                    inverse_max_abs=float((recovered-states).abs().max()),
                    scale_min=float(s.min()),scale_max=float(s.max()))


def grad_norm(params,loss):
    grad=torch.autograd.grad(loss,params,allow_unused=False)
    return float(torch.stack([g.float().square().sum() for g in grad]).sum().sqrt())


def diagnostics(root):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    spec=json.loads((root/'strong_protocol.json').read_text());bank=Bank(root,('train','validation'))
    val=eligible(bank,'validation',LENGTH)[::263][:24]
    d=bank.fields
    out={}
    for seed in spec['seeds']:
        for rule in spec['rules']:
            p=root/'strong_models'/f'{rule}_{seed}.pt';ck=torch.load(p,map_location='cpu',weights_only=True)
            model=ChartActor(rule).cuda().eval();model.load_state_dict(ck['state'])
            valcost,logit,bend,_=fields(model,bank,val,LENGTH)
            loss,*_=marginal(valcost.detach(),logit,bend,rule,model.cut_bias,model.cut_gain,warm=WARM,fixed_interval=INTERVAL)
            params=tuple(model.chart.parameters())
            route=grad_norm(params,loss)
            # A deterministic zero-noise seed is shared across all audited source ACT estimates.
            torch.manual_seed(843);ctrl=objectives(model,bank.batch(val,12,20),True)[0]
            act=grad_norm(params,ctrl)
            stats=chart_measure(model.chart,(d['visual'][val].float()-model.vm)/model.vs)
            assert route>0 and act>0 and stats['standardized_displacement_rms']>0
            out[f'{rule}_{seed}']=dict(weight=sha(p),timing_only_gradient_norm=route,
                original_ACT_loss_gradient_norm=act,source_validation_windows=len(val),**stats)
    (root/'chart_audit.json').write_text(json.dumps(out,indent=2))
