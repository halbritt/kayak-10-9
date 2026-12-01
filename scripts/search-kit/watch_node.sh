#!/usr/bin/env bash
# On the home host: pull a node's results every few minutes until the search is over or the node
# is gone. A rented node can disappear without notice; what was pulled is what is kept.
#   watch_node.sh NODE [SECONDS_BETWEEN_PULLS]     (default 300)
# Ends with one of four lines, and writes every pull to LOCAL_KIT/watch_<node>.log:
#   STOP RULE MET        every chain has settled (stop_rule.py); the search is still running: stop it
#   RUNNER ENDED         no runner on the node any more (deadline reached, or it failed: see arms.log)
#   CHAIN STALLED        the runner is up but a chain wrote no hull for STALL_SECONDS (default 1200):
#                        look at that chain's stage log on the node, then start this watcher again
#   NODE GONE            four pulls in a row could not reach the node
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib.sh"
NODE=${1:?node}; EVERY=${2:-300}; O=$(ssh_opts "$NODE"); LOG=$LOCAL_KIT/watch_$(node_dir "$NODE").log
mkdir -p "$LOCAL_KIT"; miss=0
while true; do
  if out=$("$HERE/pull.sh" "$NODE" 2>&1); then
    miss=0; { date -u +%FT%TZ; echo "$out"; } >> "$LOG"
    if python3 "$HERE/stop_rule.py" "$LOCAL_KIT" >> "$LOG" 2>&1; then echo "STOP RULE MET $(date -u +%FT%TZ)"; tail -n 12 "$LOG"; exit 0; fi
    if ! ssh $O "$NODE" "pgrep -f '$CAMPAIGN/run_arms[.]py' >/dev/null"; then
      "$HERE/pull.sh" "$NODE" >> "$LOG" 2>&1
      echo "RUNNER ENDED $(date -u +%FT%TZ)"; ssh $O "$NODE" "tail -n 5 $REMOTE_KIT/arms.log" 2>&1; exit 3
    fi
    if quiet=$(python3 "$HERE/stalled_chains.py" "$LOCAL_KIT/$(node_dir "$NODE")" "${STALL_SECONDS:-1200}"); then :; else
      echo "$quiet" >> "$LOG"; echo "CHAIN STALLED $(date -u +%FT%TZ)"; echo "$quiet"; exit 5
    fi
  else
    miss=$((miss + 1)); echo "$(date -u +%FT%TZ) pull failed ($miss): $(echo "$out" | tail -n 1)" >> "$LOG"
    if [ $miss -ge 4 ]; then echo "NODE GONE $(date -u +%FT%TZ): last good pull $(cat "$LOCAL_KIT/$(node_dir "$NODE")/last_pull.txt" 2>/dev/null)"; exit 4; fi
  fi
  sleep "$EVERY"
done
