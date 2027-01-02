"""Functional proof checks for latent-sample credit and censored duration likelihood."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import return_law as law


def run(output):
    head=law.initial();rng=np.random.default_rng(7231)
    h=jnp.array(rng.normal(size=(3,3,law.WIDTH)),jnp.float32)
    samples=jnp.array(rng.normal(size=(3,10,32)),jnp.float32)
    direction=jnp.array(rng.normal(size=(3,law.WIDTH)),jnp.float32)
    ages=jnp.array([2,3,4]);answers=jnp.array([False,True,False]);zero=np.zeros(3,'f')
    assert np.count_nonzero(law.mean(head,h))==0
    def loss_bias(b,reward):
        return -reward*law.gaussian_log_prob({**head,'bias':b},h,samples).sum()/law.RETURN_SCALE
    grad=np.asarray(jax.grad(loss_bias)(head['bias'],1))
    expected=-.25*np.asarray(samples).sum(0).ravel()/law.RETURN_SCALE
    np.testing.assert_allclose(grad,expected,atol=1.e-7)
    np.testing.assert_array_equal(grad,-np.asarray(jax.grad(loss_bias)(head['bias'],-1)))
    def clock(b):
        return -law.bernoulli_log_prob({**head,'clock_bias':b},h,direction,ages,zero,zero,answers).sum()/law.RETURN_SCALE
    p=jax.nn.sigmoid(law.hazard(head,h,direction,ages,zero,zero));cg=float(jax.grad(clock)(0.))
    expected_clock=float((p-answers.astype(jnp.float32)).sum()/law.RETURN_SCALE)
    np.testing.assert_allclose(cg,expected_clock,atol=1.e-7)
    changed=h.at[:,-1].add(4.)
    mod={**head,'mix':jnp.eye(law.WIDTH)*.1}
    early=float(jnp.max(jnp.abs(law.mix(mod,h)[:,:2]-law.mix(mod,changed)[:,:2])))
    assert early==0
    output.write_text(json.dumps(dict(synthetic_unit_check=True,zero_initial_noise_shift=True,success_failure_gradient_sign_reversal=True,
        analytic_gaussian_bias_gradient_max_error=float(np.max(np.abs(grad-expected))),
        learned_and_censored_choice_gradient=cg,analytic_choice_gradient=expected_clock,
        causal_future_effect_on_past=early,gaussian_samples=3,stochastic_duration_decisions=3),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);run(p.parse_args().output)
