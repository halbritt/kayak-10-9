#!/usr/bin/env bash
# One health check of a search on a node, for a watcher that runs it every few minutes. It
# copies the node's results to this host first, so what the check saw is what is kept.
#   health.sh [--after SECONDS] NODE      (--after waits first: one call is one cycle)
# Prints one line per seed chain and a last line HEALTHY, ALARM or STOP RULE MET.
# Exit code: 0 healthy; 10 healthy and the stop rule is met; 1 something needs attention
# (every such line starts with ALARM). A chain is quiet when it wrote no hull for QUIET_SECONDS
# (default 420): a stage start is quiet for about three minutes; a wave solve that went from the
# GPU to the host was quiet for fifty (2026-12-01). Ages are read on the node, by its own clock.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib.sh"
if [ "${1:-}" = --after ]; then sleep "${2:?seconds}"; shift 2; fi
NODE=${1:?node}; O=$(ssh_opts "$NODE"); QUIET=${QUIET_SECONDS:-420}; alarm=0
echo "check $(date -u +%FT%TZ)"
if out=$("$HERE/pull.sh" "$NODE" 2>&1); then
  echo "results copied to $LOCAL_KIT/$(node_dir "$NODE") ($(echo "$out" | grep -c '^arm_') chains with a finished stage)"
else
  echo "ALARM results not copied: $(echo "$out" | tail -n 1)"; alarm=1
fi
live=$(ssh $O "$NODE" "REMOTE_KIT='$REMOTE_KIT' QUIET='$QUIET' bash -s" <<'N'
cd "$HOME/$REMOTE_KIT" 2>/dev/null || { echo "ALARM no kit directory on the node"; exit 0; }
now=$(date +%s)
runner=$(pgrep -fc "$(basename "$PWD")/run_arms[.]py" || true)
if [ "${runner:-0}" -ge 1 ]; then echo "runner up, $(pgrep -fc '[r]si run' || true) searches running"; else echo "ALARM no runner on the node"; fi
for d in arm_*; do
  [ -d "$d" ] || continue
  s=$(ls -d "$d"/stage[0-9][0-9] 2>/dev/null | tail -n 1)
  if [ -z "$s" ]; then echo "$d: not started"; continue; fi
  if [ -f "$s/ledger.jsonl" ]; then rows=$(wc -l < "$s/ledger.jsonl"); age=$(( now - $(stat -c %Y "$s/ledger.jsonl") ))
  else rows=0; age=$(( now - $(stat -c %Y "$s") )); fi
  fails=$(grep -c "GPU attempt" "$s.log" 2>/dev/null || true); host=$(grep -c "solving on the host" "$s.log" 2>/dev/null || true)
  line="$d ${s##*/}: $rows rows, last hull ${age} s ago"
  [ "${fails:-0}" -gt 0 ] && line="$line, $fails failed GPU attempts in this stage's log"
  [ "${host:-0}" -gt 0 ] && line="$line, $host solves sent to the host"
  if [ "${runner:-0}" -ge 1 ] && [ "$age" -gt "$QUIET" ]; then line="ALARM $line: quiet for more than $QUIET s"; fi
  echo "$line"
done
# a chain that the runner gave up on since its last start
awk '/"start": true/{n=0; delete stop} /"stop"/{stop[n++]=$0} END{for(i=0;i<n;i++) print "ALARM chain stopped: " substr(stop[i],1,200)}' arms.log 2>/dev/null
echo "GPUs (busy %, MiB used): $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\n' ';')"
echo "disk free at home: $(df -h --output=avail "$HOME" | tail -n 1 | tr -d ' ')"
N
) || { echo "ALARM the node did not answer"; alarm=1; }
echo "$live"
echo "$live" | grep -q '^ALARM' && alarm=1
rule=$(python3 "$HERE/stop_rule.py" "$LOCAL_KIT" 2>&1); met=$?
echo "$rule" | tail -n 1
if [ $alarm -ne 0 ]; then echo "ALARM"; exit 1; fi
if [ $met -eq 0 ]; then echo "STOP RULE MET"; exit 10; fi
echo "HEALTHY"
