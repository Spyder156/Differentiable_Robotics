"""Reproduce a recorded clock choice with the exact online batch and single-candidate head."""
import math

import numpy as np
import torch
from torch.nn import functional as F


def exact_candidate(model, group, episode, tick, age, left, log_prior, opened, due):
    active = [row for row in group if len(row['body']) > tick]
    index = next(i for i, row in enumerate(active) if row is episode)
    windows = []
    for row in active:
        prefix = row.get('prefix_body', [])
        body = np.asarray(row['body'], dtype='f')
        if len(prefix):
            body = np.concatenate((prefix, body), axis=0)
        end = tick + len(prefix)
        windows.append(body[np.maximum(np.arange(end - 4, end + 1), 0)])
    windows = torch.as_tensor(np.stack(windows), device=due.device)
    states = model.states(windows, route=True)[index:index + 1]
    logit = model.clock(states, due.reshape(1, 7), age.reshape(1), left.reshape(1))[0] + float(log_prior)
    logp = F.logsigmoid(logit if opened else -logit)
    with torch.no_grad():
        norms = (states[0, 1:] - states[0, :-1]).norm(dim=-1).tolist()
    return logp, dict(online_state_shape=list(windows.shape), online_head_shape=[1, 3, 512],
                      batch_index=index, incoming_norm=norms[0], outgoing_norm=norms[1],
                      replay_open_probability=float(logit.detach().sigmoid()), tick=int(tick))


def verify_choices(model, group, episode, indices, age, left, log_prior, chosen, due, logp, acquired):
    differences = (logp.detach() - acquired).abs()
    replacements = torch.nonzero(differences >= .008, as_tuple=True)[0]
    evidence = []
    if len(replacements):
        values = []
        for i in replacements.tolist():
            tick = indices[i]
            opened = bool(chosen[i])
            value, detail = exact_candidate(model, group, episode, tick, age[i], left[i], log_prior[i], opened, due[i])
            actual_chosen = math.exp(float(acquired[i]))
            vector_chosen = math.exp(float(logp[i].detach()))
            detail.update(id=episode['case']['id'], opened=opened,
                          vectorized_state_shape=[len(episode['body']), 5, 512],
                          vectorized_head_shape=[len(indices), 3, 512],
                          acquired_open_probability=actual_chosen if opened else 1 - actual_chosen,
                          vectorized_open_probability=vector_chosen if opened else 1 - vector_chosen,
                          vectorized_logp_difference=float(differences[i]),
                          exact_logp_difference=abs(float(value.detach()) - float(acquired[i])))
            evidence.append(detail)
            values.append(value)
        logp = logp.index_copy(0, replacements, torch.stack(values))
    error = float((logp.detach() - acquired).abs().max())
    assert error < .008, ('clock replay after native-batch reconstruction', error, evidence)
    return logp, error, evidence
