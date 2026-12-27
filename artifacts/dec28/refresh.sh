#!/bin/bash
set -u
cd /home/raghav/workspace/research-vault-projects/Action-Tokenisation || exit 1
h=/media/raghav/HardDrive1/ActionTokenisation
while true;do
 if [[ -s "$h/dec28_clock/natural.complete" && ! -s "$h/dec28_clock/natural_report.json" ]];then python sim/dec28_clock/natural_report.py "$h/dec28_clock";fi
 if [[ -s "$h/dec28_segmental/results/protocol.json" ]];then python sim/dec28_segmental/report.py "$h/dec28_segmental/results";fi
 if [[ -s "$h/dec28_clock/readers.json" && ! -s "$h/dec28-forks/index.html" ]];then python paper/dec28_fork_view.py "$h";fi
 if [[ -s "$h/dec28_clock/continuous/protocol.json" ]];then python sim/dec28_action_tangent/report.py "$h/dec28_clock/continuous";fi
 if [[ -s "$h/dec28_clock/continuous/numerical_summary.json" && ! -s "$h/dec28_clock/continuous/viewer/index.html" ]];then python paper/dec28_tangent_view.py "$h/dec28_clock/continuous";fi
 if [[ -s "$h/dec28_clock/options/protocol.json" ]];then python sim/dec28_options/report.py "$h/dec28_clock/options";fi
 if [[ -s "$h/dec28_clock/metric_replication/protocol.json" ]];then python sim/dec28_metric_confirmation/report.py "$h/dec28_clock/metric_replication";fi
 if [[ -s "$h/dec28_clock/metric_controls/protocol.json" ]];then python sim/dec28_metric_controls/report.py "$h/dec28_clock/metric_controls";fi
 python sim/dec28_clock/cohort_report.py "$h/dec28_clock"
 python paper/dec28_study.py "$h"
 if [[ -s "$h/dec28_workers/clock/worker_retired.json" && -s "$h/dec28_workers/recovery/worker_retired.json" && -s "$h/dec28_workers/vision/worker_retired.json" && -s "$h/dec28_workers/policy/worker_retired.json" ]];then break;fi
 sleep 60
done
