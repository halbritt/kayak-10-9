#!/usr/bin/env bash
# Short test of the search ON a host before the real one: throughput, and the stop / resume path.
#   rehearse.sh PROFILE REPO [PYTHON]      (as start.sh; RUNS_OVERRIDE=n is passed on)
# Runs the profile in ROOT=<kit>/rehearsal/ beside the real results, five iterations a stage:
# FIRST_SECONDS (default 660), then stop.sh in the middle of a stage, start again (the cut-off
# stage must resume), SECOND_SECONDS (default 600), stop. Every 5 s it writes to samples.csv the
# load average, the CPU time this container has used so far (in a container the load average is
# the whole machine's, other tenants included) and each GPU's busy share and memory.
# Read the result with rehearsal_report.py.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); PROFILE=${1:?profile}; REPO=${2:?repo}; PY=${3:-}; RR=${ROOT:-$K/rehearsal}
mkdir -p "$RR"
( while true; do
    echo "$(date -u +%s),$(cut -d' ' -f1 /proc/loadavg);$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat 2>/dev/null),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | paste -sd';' -)"
    sleep 5
  done ) >> "$RR/samples.csv" 2>/dev/null &
SAMPLER=$!
mark() { echo "$1 $(date -u +%s) $(date -u +%FT%TZ)" >> "$RR/marks.txt"; }
DL=$(date -u -d "+$(( (${FIRST_SECONDS:-660} + ${SECOND_SECONDS:-600}) / 60 + 30 )) min" +%Y-%m-%dT%H:%M)
go() { ROOT=$RR ITER=5 FIRST_STAGE_SECONDS=300 "$K/start.sh" "$PROFILE" "$DL" "$REPO" ${PY:+"$PY"} >> "$RR/rehearsal.log" 2>&1; }
mark start; go || { echo "start.sh refused: see $RR/rehearsal.log"; tail -n 5 "$RR/rehearsal.log"; kill $SAMPLER; exit 1; }
sleep "${FIRST_SECONDS:-660}"
mark kill; for d in "$RR"/arm_*; do echo "$d: $(ls "$d" | tr '\n' ' ')" >> "$RR/rehearsal.log"; done
"$K/stop.sh" >> "$RR/rehearsal.log" 2>&1
sleep 5
mark restart; go
sleep "${SECOND_SECONDS:-600}"
mark stop; "$K/stop.sh" >> "$RR/rehearsal.log" 2>&1
kill $SAMPLER
echo "REHEARSAL DONE $(date -u +%FT%TZ)" >> "$RR/rehearsal.log"
echo "done: $PY $K/rehearsal_report.py $RR"
