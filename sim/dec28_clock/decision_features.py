"""Archive causal observations for both possible futures of one execution decision."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def identifier(case):
    return "{suite}_t{task:02}_i{init:02}".format(**case)


def intervals(actions, stats):
    values = torch.zeros(1, len(actions), 29, device=actions.device)
    mu, sd = stats
    values[0, :, :7] = (actions - mu) / sd
    values[0, :, 28] = .25
    return values


def describe(z):
    # Preserve global appearance and layout while limiting the supervised fit to 48 forks.
    cells = z[..., 1:, :].reshape(-1, 4, 4, z.shape[-1])
    regions = cells.reshape(-1, 2, 2, 2, 2, z.shape[-1]).mean((2, 4)).flatten(1)
    return torch.cat((z[:, 0], regions), dim=1)


@torch.no_grad()
def extract(root, dest, assets, streams, worlds):
    protocol = json.loads((root/'protocol.json').read_text())
    dest.mkdir(exist_ok=True, parents=True)
    for part, cases in protocol['forks'].items():
        for case in cases:
            key = identifier(case)
            for shock in range(2):
                early = root/('branches_'+part)/(key+f'_s{shock}_early.npz')
                late = early.with_name(key+f'_s{shock}_late.npz')
                out = dest/(part+'_'+key+f'_s{shock}.npz')
                if out.exists() or not (early.is_file() and late.is_file()):
                    continue
                with np.load(early) as e, np.load(late) as l, np.load(root/'prefixes'/(key+'.npz')) as p:
                    assert str(e['post']) == str(l['post'])
                    for field in ('decision_rgb','decision_wrist','decision_q'):
                        if not np.array_equal(e[field],l[field]):raise ValueError(f'Unmatched pre-action sensor {field} in {key}')
                    rgb = np.concatenate((p['rgb'][-8:-1], e['decision_rgb'][None,::2,::2]))
                    q = np.concatenate((p['state'][-8:-1], e['decision_q'][None]))
                    actions = p['action'][-(len(q)-1):]
                    # A case already solved at the decision is accounted for as a tie.
                    if len(actions)+1 != len(q):
                        raise ValueError(f'Action chronology error in {key}')
                    task = assets.task_id(str(p['name']))
                    mask = assets.wordmask[task].bool()
                    text = assets.words[task][mask].mean(0).cpu().numpy()
                    fields = dict(part=part,key=key,shock=shock,task=case['suite']+'_'+str(case['task']),
                                  success=np.array([l['success'], e['success']], dtype=np.int8),
                                  lengths=np.array([l['n'], e['n']], dtype=np.int32), horizon=int(p['max_steps']), q=q,
                                  controls=np.vstack((np.zeros((1,7),dtype=np.float32), actions)),
                                  plan=p['plan'][-1], language=text, eligible=bool(e['eligible']), near_approach=bool(p['eligible']),
                                  clock=int(p['geo'][-1]), issued_profile=p['profile'][-1], issued_motion=float(p['motion'][-1]), pre_queries=len(p['query']))
                    visual=assets.vision_batch(rgb)
                    a=torch.as_tensor(actions,dtype=torch.float32,device=visual.device)
                    for name, stream in streams.items():
                        z=stream.from_raw(visual,native=True)
                        fields[name]=describe(z).cpu().numpy()
                        if name in worlds and len(a)>=4:
                            world,stats=worlds[name]
                            zi=z[-5:][None]; act=intervals(a[-4:],stats)
                            # Predict the decision image using only the prior four images and commands.
                            pred=world.predict(zi[:,:4],act)[:,0]
                            fields['expected_'+name]=describe(pred).flatten().cpu().numpy()
                            per_region=(pred-zi[:,4]).square().mean(-1)
                            fields['error_'+name]=per_region.flatten().cpu().numpy()
                            fields['persist_'+name]=(zi[:,3]-zi[:,4]).square().mean(-1).flatten().cpu().numpy()
                    tmp=out.with_suffix('.part')
                    with tmp.open('wb') as file:
                        np.savez_compressed(file,**fields)
                    tmp.replace(out)


def main():
    p=argparse.ArgumentParser()
    for k in ('root','dest','models','projection','encoder_code'):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(args.encoder_code))
    from native_anchor import AnchorAssets
    from straight_model import World
    from straight_runtime import VisualStream
    assets=AnchorAssets()
    streams={'dino':VisualStream(None,args.projection)}
    worlds={}
    for name in ('prediction','straight'):
        path=args.models/('small_'+name+'_11.pt')
        ck=torch.load(path,map_location='cuda',weights_only=True)
        world=World(ck['large']).cuda().eval()
        world.load_state_dict(ck['world'])
        worlds[name]=(world,ck['action_norm'])
        streams[name]=VisualStream(path,args.projection)
    extract(args.root,args.dest,assets,streams,worlds)


if __name__=='__main__':
    main()
