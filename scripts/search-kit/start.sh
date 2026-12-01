#!/usr/bin/env bash
# Start (or continue) the deep search of this kit ON the host named by the profile. Run the deployed
# copy (deploy.sh puts the kit in ~/.cache/kayak-10-9/campaigns/<campaign>/; results go next to it).
#   start.sh PROFILE DEADLINE_UTC [REPO] [PYTHON]
#   PROFILE       peecee | proximal | rented   (settings below; see profiles.json for the reasons)
#                 rented: derived from the node's threads, memory and GPUs by node_profile.py
#   DEADLINE_UTC  YYYY-MM-DDTHH:MM; no stage is started that cannot end by then
#   REPO          checkout at gates version 18 (default ~/git/kayak-10-9)
#   PYTHON        interpreter with kayak-gen and CuPy (default ~/git/kayak-10-9/.venv/bin/python)
# Running it again after a stop or a crash continues every chain: finished stages are kept, a stage
# that was cut off resumes from its checkpoint (stage_driver.py), the pose guides are reused.
# It does not start or stop any service. The GPU must have the room the profile needs, or it refuses.
set -euo pipefail
PROFILE=${1:?profile: peecee, proximal or rented}; DEADLINE=${2:?deadline YYYY-MM-DDTHH:MM (UTC)}
REPO=${3:-$HOME/git/kayak-10-9}; PY=${4:-$HOME/git/kayak-10-9/.venv/bin/python}
KIT=$(cd "$(dirname "$0")" && pwd)
# The runner is found by its path, with a bracket so that the pattern cannot match the command
# line of the shell that carries it.
RUNNER_PATTERN="$(basename "$KIT")/run_arms[.]py"
R=${ROOT:-$KIT}  # where the runs write; ROOT=... for a rehearsal beside the real search
mkdir -p "$R"
case $PROFILE in
  peecee)   # 3090 Ti, 24 threads; about 13 GiB of the card is free beside the Windows host's own users
    RUNS=2; WORKERS=12; POP=24; PROCS=1; GPUS=0; CAP_GIB=5; NEED_GIB=12; PIN="" ;;
  proximal) # RTX 3090, 12 threads shared: 8 threads at most; the local LLM service normally holds the GPU
    RUNS=1; WORKERS=6; POP=24; PROCS=2; GPUS=0; CAP_GIB=5; NEED_GIB=14; PIN="taskset -c 0-7"
    export CUDA_PATH=/usr/local/cuda-12.8 ;;
  rented)   # whatever the node has: node_profile.py reads it (RUNS_OVERRIDE=n asks for n chains)
    SETTINGS=$("$PY" "$KIT/node_profile.py" --shell ${RUNS_OVERRIDE:+--runs "$RUNS_OVERRIDE"}) || exit 1
    eval "$SETTINGS"; RUNS_OVERRIDE="" ;;
  *) echo "unknown profile $PROFILE"; exit 2 ;;
esac
# RUNS_OVERRIDE=n start.sh ... runs fewer chains (chain 0 first); the GPU room needed shrinks in proportion.
# On WSL a card that is over-committed stalls instead of refusing memory (2026-12-01: both chains
# stopped for 25 min when the Windows desktop's use of the card grew to 13.5 GiB).
if [ -n "${RUNS_OVERRIDE:-}" ]; then NEED_GIB=$(( (NEED_GIB * RUNS_OVERRIDE + RUNS - 1) / RUNS )); RUNS=$RUNS_OVERRIDE; fi
ITER=${ITER:-40};SEED=${SEED:-2026120118}; FIRST=${FIRST_STAGE_SECONDS:-1800}  # env overrides

if pgrep -f "$RUNNER_PATTERN" >/dev/null; then echo "a runner of this kit is already going"; exit 1; fi
# The card must have the room: never start or stop a service to make it.
for d in ${GPUS//,/ }; do
  free=$(nvidia-smi -i "$d" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$free" -lt $((NEED_GIB * 1024)) ]; then
    echo "GPU $d has ${free} MiB free; profile $PROFILE needs ${NEED_GIB} GiB. Not starting."
    nvidia-smi -i "$d" --query-compute-apps=pid,process_name,used_memory --format=csv || true
    exit 1
  fi
done
cd "$REPO"
git log --oneline -1 2>/dev/null || cat COMMIT 2>/dev/null || true
$PY -c "
from rsi.gates import GATES_VERSION; from rsi.baseline import load_baseline_reference; from pathlib import Path
import rsi; assert GATES_VERSION == '18', GATES_VERSION
ref = load_baseline_reference(Path(rsi.__file__).resolve().parents[1]); print('gates', GATES_VERSION, 'reference ok', ref.panel_wave.grid_name, rsi.__file__)"

# Solver processes and their memory (rsi.loop KAYAK_RSI_GPU_PANEL_PROCS, rsi.panel_batch streams).
export KAYAK_RSI_GPU_PANEL_PROCS=$PROCS KAYAK109_PANEL_GPU_STREAMS=2 CUPY_GPU_MEMORY_LIMIT=$((CAP_GIB * 2**30))
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$REPO
echo "{\"profile\": \"$PROFILE\", \"repo\": \"$REPO\", \"runs\": $RUNS, \"workers\": $WORKERS, \"population\": $POP, \"solver_procs_per_run\": $PROCS, \"gpus\": \"$GPUS\", \"cupy_cap_gib\": $CAP_GIB, \"started_utc\": \"$(date -u +%FT%TZ)\"}" >> "$R/launches.jsonl"
setsid -f nohup $PIN $PY "$KIT/run_arms.py" --root "$R" --repo "$REPO" --python "$PY" --deadline-utc "$DEADLINE" \
  --arms strict --runs $RUNS --gpus $GPUS --seed $SEED --population $POP --workers $WORKERS --iterations $ITER \
  --first-stage-seconds $FIRST "--common-args=--search-loads gated" >> "$R/arms.log" 2>&1 < /dev/null
sleep 5; pgrep -af "$RUNNER_PATTERN" | cut -c1-160
