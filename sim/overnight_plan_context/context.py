"""An active plan conditions both ordered feedback and full-dimensional timing."""
import math
import torch
from torch import nn
from joint import JointActor, CANDIDATES

class ContextActor(JointActor):
    def __init__(self, rule, visible):
        super().__init__(rule)
        self.visible = visible
        width = self.cfg.width
        self.command_key = nn.Linear(7, 48)
        self.command_value = nn.Linear(7, 48)
        self.slot = nn.Parameter(torch.zeros(11, 48))
        nn.init.normal_(self.slot, std=.02)
        self.query_plan = nn.Linear(width, 48)
        self.plan_goal = nn.Linear(512, 48)
        self.age_readout = nn.Linear(3, 48)
        self.plan_norm = nn.LayerNorm(48)
        self.to_path = nn.Linear(48, 2304, bias=False)
        nn.init.zeros_(self.to_path.weight)
        self.expected_direction = nn.Linear(width, 2304)
        self.expected_size = nn.Linear(width, 1)
        self.register_buffer("slots", torch.arange(10))

    def condition(self, raw_visual, hidden, language, plan, history_age, active):
        # All queries share the currently unexecuted suffix. A sentinel makes
        # the empty suffix at age ten and the start of a block well-defined.
        age = history_age.clamp(0, 10)
        observed = (history_age >= 0) & active[:, None]
        end_age = age[:, -1:]
        eligible = (self.slots[None, :] >= end_age) & active[:, None]
        commands = ((plan - self.am) / self.astd) * eligible[:, :, None]
        if not self.visible:
            commands = torch.zeros_like(commands)
        sentinel = torch.zeros_like(commands[:, :1])
        commands = torch.cat([commands, sentinel], dim=1)
        key = self.command_key(commands) + self.slot
        value = self.command_value(commands) + self.slot
        age_features = torch.stack([age / 10, (10-age) / 10, observed.float()], dim=-1)
        query = self.query_plan(hidden) + self.plan_goal(language)[:, None] + self.age_readout(age_features)
        logits = (query @ key.transpose(1, 2)) / math.sqrt(key.shape[-1])
        mask = torch.cat([eligible, torch.ones_like(eligible[:, :1])], 1)
        weight = logits.masked_fill(~mask[:, None], -1.e4).softmax(-1)
        context = self.plan_norm(weight @ value + self.age_readout(age_features))
        context = context * observed[..., None]
        path = (raw_visual-self.vm)/self.vs + self.expand(hidden) + self.to_path(context)
        return self.integrate(hidden + self.gather(path)), path

    def observe_plan(self, x, plan, block_start, active):
        visual, q, prev, tick, language = x
        hidden = self.mix(visual, q, prev, tick, language)
        return self.condition(visual, hidden, language, plan, tick-block_start[:, None], active)

    def motor(self, memory):
        return self.plan(memory)[0].float()

    def decision(self, memory, path, preceding, remove_alignment=False):
        incoming = nn.functional.normalize((path[:, -2]-path[:, -3]).float(), dim=-1, eps=1e-5)
        outgoing = nn.functional.normalize((path[:, -1]-path[:, -2]).float(), dim=-1, eps=1e-5)
        change = outgoing-incoming
        bend = .5*change.norm(dim=-1)
        earlier = preceding[:, -1]
        expected = nn.functional.normalize(self.expected_direction(earlier).float(),dim=-1)
        expected = expected*(2*self.expected_size(earlier).float().sigmoid())
        residual = .5*(change-expected).norm(dim=-1)
        independent = .5*(change.square().sum(-1)+expected.square().sum(-1)).clamp_min(1.e-8).sqrt()
        if self.method == "direct":
            score = self.boundary(torch.cat([memory[:, -1],memory[:, -1]-memory[:, -2]],dim=-1)).flatten()
        else:
            metric = bend if self.method == "turn" else (independent if remove_alignment else residual)
            score = self.cut_bias + nn.functional.softplus(self.cut_gain)*(metric-.5)
        loss = (expected-change.detach()).square().sum(-1)
        return score.float(), bend, residual, independent, loss, expected

def source_forward(model, bank, starts):
    """Counterfactual candidate plans along actual measured expert histories."""
    d = bank.fields
    index = starts[:, None] + starts.new_tensor((0,) + CANDIDATES)
    absolute = (index - d['begin'][starts, None]).flatten()
    flat = index.flatten()
    hist = (flat[:, None] + torch.arange(-7, 1, device=flat.device)).maximum(d["begin"][flat, None])
    tick = hist-d['begin'][flat, None]
    previous = d['action'][(hist-1).clamp_min(0)] * (tick>0)[..., None]
    language = bank.language[d['task'][flat]]
    visual = d['visual'][hist].float()
    hidden = model.mix(visual, d['pose'][hist], previous, tick, language)
    count = len(starts)
    first = torch.arange(count, device=starts.device)*6
    rest = (first[:, None]+starts.new_tensor([1, 2, 3, 4, 5])).flatten()
    block = absolute[first]
    empty = visual.new_zeros(count,10,7)
    active = torch.ones_like(block, dtype=torch.bool)
    m0,_ = model.condition(visual[first],hidden[first],language[first],empty,tick[first]-block[:,None],~active)
    p0 = model.motor(m0)
    # The physical command interface clips the arm and binarizes the gripper.
    # A plan is a recorded message from the earlier observation; no cross-time
    # gradient lets the motor use its proposal as a private timing channel.
    native = model.native(p0.detach())
    repeated = lambda x: x.repeat_interleave(5,dim=0)
    mem,z = model.condition(visual[rest],hidden[rest],language[rest],repeated(native),
                            tick[rest]-repeated(block)[:,None],repeated(active))
    # Re-encode an actually shorter prefix. Slicing a bidirectional latent
    # from the long prefix would allow the current image into the expectation.
    earlier_hidden = model.mix(visual[rest,:-1],d['pose'][hist[rest,:-1]],previous[rest,:-1],
                               tick[rest,:-1],language[rest])
    earlier,_ = model.condition(visual[rest,:-1],earlier_hidden,language[rest],repeated(native),
                                tick[rest,:-1]-repeated(block)[:,None],repeated(active))
    logits,bends,residual,independent,loss,_ = model.decision(mem,z,earlier)
    other = model.motor(mem)
    plans = torch.cat([p0[:,None],other.reshape(count,5,10,7)],dim=1)
    target = (d['action'][starts[:,None]+torch.arange(12,device=starts.device)]-model.am)/model.astd
    return plans,target,logits.reshape(count,5),bends.reshape(count,5),native,loss.mean(),residual,independent

