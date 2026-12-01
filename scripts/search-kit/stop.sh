#!/usr/bin/env bash
# Stop this kit's runner on this host (run the deployed copy), with everything it started: stage drivers, their
# `rsi run` processes, evaluation workers, forkservers and GPU solver processes. start.sh starts the
# runner as the leader of its own session, so everything it started shares that session id; killing
# the session leaves no orphan holding GPU memory (the v16 runner's spawn workers outlived it).
# Results already written stay; the next start.sh continues from them.
# The runner is found by a bracketed pattern that cannot match this script's own command line.
set -u
KIT=$(cd "$(dirname "$0")" && pwd); RUNNER_PATTERN="$(basename "$KIT")/run_arms[.]py"
for leader in $(pgrep -f "$RUNNER_PATTERN"); do
  sid=$(ps -o sid= -p "$leader" | tr -d ' ')
  if [ "$sid" != "$leader" ]; then  # not started by start.sh: do not touch the session it shares
    echo "runner $leader is not a session leader (session $sid); killing it alone"; kill "$leader"; continue
  fi
  echo "runner $leader, session $sid: $(pgrep -s "$sid" | wc -l) processes"
  pkill -TERM -s "$sid"
  for _ in $(seq 20); do pgrep -s "$sid" >/dev/null || break; sleep 1; done
  pkill -KILL -s "$sid" 2>/dev/null || true
done
sleep 1
echo "runners left in this kit: $(pgrep -fc "$RUNNER_PATTERN" || true)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true
