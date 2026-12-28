#!/usr/bin/env bash
set -eu
cd /workspace/dec28_recovery
until test -s destination/complete;do sleep 5;done
sha256sum -c destination/deployment.lock
python code/followup_report.py .
python code/followup_check.py .
date -u >followup.complete
