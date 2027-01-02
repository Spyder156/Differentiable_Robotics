"""A scoreable base-noise law and signed opening hazard for full-size π0.5."""
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


WIDTH = 2048
HORIZON = 10
NOISE_DIMS = 32
RETURN_SCALE = 100.


def initial():
    return {key: jnp.zeros(shape, jnp.float32) for key, shape in {
        'mix': (WIDTH, WIDTH), 'noise': (WIDTH, HORIZON * NOISE_DIMS),
        'bias': (HORIZON * NOISE_DIMS,), 'direction': (WIDTH,), 'clock_bias': (),
    }.items()}


def unit(x):
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x*x, axis=-1, keepdims=True), 1.e-10))


def mix(params, histories):
    # All observations preceding each output are available at that observation time.
    # Repeated current vectors on the conventional arm expose no new history.
    normalized = unit(histories) * jnp.sqrt(WIDTH)
    prefix = jnp.cumsum(normalized, axis=-2) / jnp.arange(1, histories.shape[-2]+1)[:, None]
    state = histories + (prefix @ params['mix']) / jnp.sqrt(WIDTH)
    if 'attention_out' in params:
        normalized = unit(state) * jnp.sqrt(WIDTH)
        q=normalized @ params['attention_q'];k=normalized @ params['attention_k']
        value=normalized @ params['attention_v']
        logits=jnp.einsum('...td,...sd->...ts',q,k)/jnp.sqrt(WIDTH)
        causal=jnp.tril(jnp.ones(logits.shape[-2:],bool))
        weights=jax.nn.softmax(jnp.where(causal,logits,-1.e30),axis=-1)
        state=state+(weights @ value) @ params['attention_out']
    return state


def mean(params, histories):
    z = unit(mix(params, histories)[..., -1, :]) * jnp.sqrt(WIDTH)
    mu = .25 * jnp.tanh(z @ params['noise'] + params['bias'])
    return mu.reshape(*mu.shape[:-1], HORIZON, NOISE_DIMS)


def hazard(params, paths, orientation, age, threshold, model_bias):
    z = mix(params, paths)
    a, b = z[..., 1, :] - z[..., 0, :], z[..., 2, :] - z[..., 1, :]
    valid = (jnp.sum(a*a, axis=-1) > 1.e-10) & (jnp.sum(b*b, axis=-1) > 1.e-10)
    turn = jnp.where(valid[..., None], unit(b) - unit(a), 0.)
    direction = unit(orientation + params['direction'])
    projected = jnp.sqrt(WIDTH) * jnp.sum(direction * turn, axis=-1) + model_bias
    # The uniform-phase baseline has hazard 1/(9-age) over ages 2..8.
    prior = -jnp.log(jnp.maximum(8.-age, 1.))
    return prior + 2.*jnp.tanh((projected - threshold)/2.) + params['clock_bias']


def gaussian_log_prob(params, histories, realized):
    residual = jax.lax.stop_gradient(realized) - mean(params, histories)
    return -.5 * jnp.sum(residual**2 + jnp.log(2*jnp.pi), axis=(-2,-1))


def bernoulli_log_prob(params, paths, orientation, age, threshold, bias, realized):
    logits = hazard(params, paths, orientation, age, threshold, bias)
    return -jax.nn.softplus(jnp.where(realized, -logits, logits))


def digest(params):
    total = hashlib.sha256()
    for k in sorted(params):
        a = np.ascontiguousarray(params[k]); total.update(k.encode()); total.update(a.tobytes())
    return total.hexdigest()


def save(path, params):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f, **{k: np.asarray(v) for k,v in params.items()})
    temp.replace(path)
    return digest(params)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:jnp.asarray(data[k]) for k in data.files}
