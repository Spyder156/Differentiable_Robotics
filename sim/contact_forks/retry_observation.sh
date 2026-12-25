#!/usr/bin/env bash
set -euo pipefail
root=/workspace/aktok/multichunk/contact_forks
cd "$root"
exec 9>observation_retry.mutex
flock -n 9 || exit 0
failures=logs/wrist-stops.tsv
record_stop() {
    local file="$1" error
    error=$(tail -1 "$file")
    [[ "$error" =~ ^ValueError:\ Observed\ wrist\ differs\ at\ [a-zA-Z0-9_]+/[0-9]+$ ]] || return 1
    printf '%s\t%s\t%s\n' "$(date -u -r "$file" +%FT%TZ)" "$file" "$error" >>"$failures"
    local n
    n=$(awk -F'\t' -v e="$error" '$3==e{n++}END{print n+0}' "$failures")
    (( n < 4 ))
}
if [[ ! -e "$failures" ]]; then
    for log in logs/first-wrist-stop.log logs/study-retry.log; do
        [[ ! -s "$log" ]] || record_stop "$log"
    done
fi
while [[ ! -s complete ]]; do
    log="logs/fresh-engines-$(date -u +%Y%m%dT%H%M%SZ).log"
    if bash code/launch.sh >"$log" 2>&1; then
        test -s complete
        exit
    fi
    record_stop "$log"
done
