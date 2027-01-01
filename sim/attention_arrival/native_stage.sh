#!/usr/bin/env bash
set -euo pipefail
h=/media/raghav/HardDrive1/ActionTokenisation/attention_arrival
remote='bash sim/attention_resume/host.sh'
until $remote 'mkdir -p /workspace/attention_arrival/{code,fit,logs}';do sleep 4;done
key="$h/native/embargo_key";mkdir -p "$key";chmod 700 "$key"
if [[ ! -s "$key/public.pem" ]];then
  umask 077
  openssl req -x509 -newkey rsa:3072 -sha256 -nodes -days 3650 -subj '/CN=Arrival native protected endpoints' -keyout "$key/private.pem" -out "$key/public.pem" >/dev/null 2>&1
fi
$remote 'cat >/workspace/attention_arrival/recipient.pem' <"$key/public.pem"
$remote 'cd /workspace/attention_arrival; printf arrival-private | openssl cms -encrypt -binary -aes-256-gcm -outform DER recipient.pem' | openssl cms -decrypt -binary -inform DER -inkey "$key/private.pem" -recip "$key/public.pem" | grep -qx arrival-private
tar -C sim/attention_arrival -cf - native.py adapter.py native_seal.py native_launch.sh | $remote 'tar --no-same-owner -C /workspace/attention_arrival/code -xf -'
tar -C "$PWD/probe" -cf - attention_rollout_native.py attention_motor.py -C "$PWD/sim" sim_client.py -C "$PWD/sim/care_motor" foundation_data.py | $remote 'tar --no-same-owner -C /workspace/attention_arrival/code -xf -'
tar -C "$h/native" -cf - deployment.json | $remote 'tar --no-same-owner -C /workspace/attention_arrival -xf -'
tar -C "$h/fit" -cf - arrival_11.pt arrival_11.json stale_11.pt stale_11.json | $remote 'tar --no-same-owner -C /workspace/attention_arrival/fit -xf -'
$remote 'cd /workspace/attention_arrival; nohup flock -n seal.lock python -u code/native_seal.py >logs/seal.log 2>&1 </dev/null & nohup bash code/native_launch.sh >logs/native.log 2>&1 </dev/null &'
