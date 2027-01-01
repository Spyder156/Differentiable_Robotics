#!/usr/bin/env bash
# RunPod GraphQL call on the funded account. Loads RUNPOD_API_KEY from the Mecka .env inside this shell only;
# never prints it. Usage: rp.sh '<graphql document>'   (the document is sent as the "query" field)
set -euo pipefail
set +x
Q=$(python3 -c 'import json,sys; print(json.dumps({"query": sys.argv[1]}))' "$1")
(
    set -a
    . /home/raghav/workspace/MeckaAI/MECKA_GITHUB/temporal-trigger/.env >/dev/null 2>&1
    set +a
    printf 'Authorization: Bearer %s\n' "$RUNPOD_API_KEY"
) | curl -sS --max-time 60 https://api.runpod.io/graphql -H "Content-Type: application/json" -H @- -d "$Q"
echo
