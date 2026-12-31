#!/usr/bin/env bash
set -euo pipefail
cd /workspace/attention_internal
export PYTHONPATH="/workspace/attention_internal:/workspace/attention_native/code:/opt/aktok_recovery_sim/LIBERO"
export OPENPI_DATA_HOME=/opt/aktok_openpi_recovery/assets/openpi-cache
export JAX_COMPILATION_CACHE_DIR=/workspace/attention_internal/jit
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/opt/aktok_openpi_recovery/venv/bin/python
if [[ $1 == train ]];then
    until test -e data.ready && test -e parents.ready && test -e fit_authorized;do sleep 4;done
    exec "$py" -u attention_motor_internal_fit.py
fi
if [[ $1 == smoke ]];then
    export JAX_PLATFORMS=cpu
    exec "$py" -u -c "from attention_motor_internal import *;g,p,r,s=load_parent(11);b=nnx.merge(g,p,r);x=jnp.ones((1,64,64,3));v=b.spatial(x);sp=jnp.broadcast_to(v,(1,5,2,16,D));q=jnp.zeros((1,5,8));prev=jnp.zeros((1,5,7));ids=jnp.ones((1,5,P),jnp.int32);m=jnp.ones((1,5,P),bool);w=initialize(11);prefix,mask,memory=contexts(b,w,sp,q,prev,ids,m,'two');a=jnp.ones((1,H,32));t=jnp.ones(1);orig=b.velocity(prefix,mask,a,t);adapt=velocity(b,w,prefix,mask,memory,a,t,2);print('initial parity',np.abs(orig-adapt).max(),'parameters',sum(v.size for v in w.values()),flush=True);assert np.abs(orig-adapt).max()<1e-5"
fi
until test -e fits/weights_lock.json && test -e /workspace/mechanism/public.ready;do sleep 5;done
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/attention_inertia/libero_cfg
exec "$py" -u attention_motor_internal_native.py
