#!/usr/bin/env bash
set -eu
recording=/media/raghav/HardDrive1/ActionTokenisation/timing_replay/robot_timing.rrd
exec /home/raghav/miniconda3/bin/rerun --bind 127.0.0.1 --new "$recording"
