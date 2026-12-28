#!/usr/bin/env bash
set -euo pipefail
export AKTOK_WORKER_STUDY=overnight_physics
remote=(bash artifacts/dec28/remote.sh policy)
root=/workspace/overnight_joint/plan_context
"${remote[@]}" "test -d /workspace/overnight_joint/actor && mkdir -p $root/{code,logs,locks,models,native,source} && cd $root && if [[ ! -e data ]];then ln -s ../data data;fi && if [[ ! -e inputs ]];then ln -s ../inputs inputs;fi"
tar -C sim/overnight_plan_context -cf - context.py plan_register.py fit.py deploy.py score.py launch.sh | "${remote[@]}" "tar --no-same-owner -C $root/code -xf -"
"${remote[@]}" "bash $root/code/launch.sh register"
for phase in fit native; do
    "${remote[@]}" "cd $root; nohup bash code/launch.sh $phase >logs/${phase}_supervisor.log 2>&1 </dev/null &"
done

