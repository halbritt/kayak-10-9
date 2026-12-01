#!/usr/bin/env bash
# Prepare a rented node for the deep search: code, Python environment, kit, checks.
# It does not start the search and does not copy earlier results (push_results.sh does that).
#   setup_node.sh NODE [REPO]
#   NODE   USER@ADDRESS (NODE_PORT=n when ssh is not on port 22)
#   REPO   checkout whose committed HEAD goes to the node (default: the one this script is in)
# REMOTE_GIT=dir puts the two repositories somewhere other than ~/git on the node (a trial beside
# an existing copy); start.sh and rehearse.sh then take that repository and its Python as arguments.
# kayak-gen comes from $KAYAKGEN_DIR (default ~/git/kayak-gen), also at its committed HEAD.
# The node needs an NVIDIA driver (nvidia-smi) and outbound network for the Python packages.
# Safe to repeat: an environment that already imports is kept, code is brought to the commit.
# STEPS="2 4" runs only those steps: new code and kit on a node that is already set up (stop the
# search there first, start it again after; every chain continues).
# The owner's ~/.ssh/known_hosts is not touched (see lib.sh).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib.sh"
NODE=${1:?node, USER@ADDRESS}; SRC=${2:-$(git -C "$HERE" rev-parse --show-toplevel)}; GEN=${KAYAKGEN_DIR:-$HOME/git/kayak-gen}
O=$(ssh_opts "$NODE"); mkdir -p "$(dirname "$CLOUD_KNOWN_HOSTS")"
REMOTE_GIT=${REMOTE_GIT:-git}
# The script comes on standard input; it sees REMOTE_GIT and REMOTE_KIT (both relative to the node's home).
on_node() { ssh $O "$NODE" "REMOTE_GIT='$REMOTE_GIT' REMOTE_KIT='$REMOTE_KIT' bash -s"; }
STEPS=${STEPS:-1 2 3 4 5 6}
step() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

if step 1; then
echo "== 1/6 the node"
on_node <<'N'
set -e
echo "$(whoami)@$(hostname), home $HOME"; . /etc/os-release; echo "$PRETTY_NAME, $(uname -m)"
echo "threads $(nproc), memory $(free -g | awk 'NR==2{print $2}') GiB, free disk at home $(df -h --output=avail "$HOME" | tail -n 1 | tr -d ' ')"
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader
need=""; for t in rsync curl; do command -v $t >/dev/null || need="$need $t"; done
if [ -n "$need" ]; then
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
  $SUDO apt-get update -q >/dev/null && $SUDO apt-get install -y -q $need >/dev/null && echo "installed:$need"
fi
N
fi

if step 2; then
echo "== 2/6 code at the committed HEAD of each repository"
EXPORT=$HOME/.cache/kayak-10-9/scratch/node-export
for pair in "kayak-gen=$GEN" "kayak-10-9=$SRC"; do
  name=${pair%%=*}; dir=${pair#*=}
  rm -rf "${EXPORT:?}/$name"; mkdir -p "$EXPORT/$name"
  git -C "$dir" archive HEAD | tar -x -C "$EXPORT/$name"
  echo "$(git -C "$dir" rev-parse HEAD) $(git -C "$dir" log -1 --format=%s)" > "$EXPORT/$name/COMMIT"
  [ -z "$(git -C "$dir" status --porcelain)" ] || echo "note: $dir has uncommitted changes; they are NOT on the node"
  ssh $O "$NODE" "mkdir -p $REMOTE_GIT/$name"
  rsync -a --delete --exclude .venv --exclude '*.egg-info' --exclude __pycache__ --exclude .pytest_cache -e "ssh $O" "$EXPORT/$name/" "$NODE:$REMOTE_GIT/$name/"
  echo "$name $(cut -c1-60 "$EXPORT/$name/COMMIT")"
done
fi

if step 3; then
echo "== 3/6 Python environment (Python 3.12 through uv; kept when it already imports)"
on_node <<'N'
set -e
export PATH="$HOME/.local/bin:$PATH"; cd "$HOME/$REMOTE_GIT/kayak-10-9"
if .venv/bin/python -c "import rsi, kayakgen, cupy" 2>/dev/null; then echo "environment present"; else
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; }
  uv venv -q --python 3.12 --clear .venv
  # cupy's ctk extra brings the CUDA runtime libraries; without it CuPy fails on libcurand.
  uv pip install -q --python .venv/bin/python -e ../kayak-gen -e ".[dev,gpu]" "cupy-cuda12x[ctk]"
  echo "environment built"
fi
N
fi

if step 4; then
echo "== 4/6 the kit"
[ -z "$(git -C "$SRC" status --porcelain -- "$HERE")" ] || echo "note: the kit has uncommitted changes; the node gets the files as they are here"
"$HERE/deploy.sh" "$NODE"
fi

if step 5; then
echo "== 5/6 checks"
on_node <<'N'
set -eo pipefail   # a failing test stops the setup: the node is not ready
cd "$HOME/$REMOTE_GIT/kayak-10-9"
.venv/bin/python - <<'P'
import os, time
import cupy, kayakgen, rsi
from pathlib import Path
from rsi.baseline import load_baseline_reference
from rsi.gates import GATES_VERSION
here = os.path.realpath(os.getcwd())
for m in (rsi, kayakgen):
    assert os.path.realpath(m.__file__).startswith(os.path.dirname(here)), m.__file__
ref = load_baseline_reference(Path(rsi.__file__).resolve().parents[1])
print("gates version", GATES_VERSION, "| baseline reference grid", ref.panel_wave.grid_name)
n = cupy.cuda.runtime.getDeviceCount()
for i in range(n):
    with cupy.cuda.Device(i):
        a = cupy.random.rand(4000, 4000, dtype=cupy.float32) + 4000 * cupy.eye(4000, dtype=cupy.float32)
        b = cupy.random.rand(4000, dtype=cupy.float32)
        cupy.linalg.solve(a, b); cupy.cuda.Stream.null.synchronize(); t = time.time()
        for _ in range(5):
            x = cupy.linalg.solve(a, b)
        cupy.cuda.Stream.null.synchronize()
        print(f"GPU {i}: CuPy {cupy.__version__}, single-precision solve of 4000 unknowns {1000 * (time.time() - t) / 5:.0f} ms, residual {float(cupy.abs(a @ x - b).max()):.1e}")
P
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rsi_baseline_consistency.py tests/test_rsi_genome.py tests/test_panel_solver_gpu.py 2>&1 | tail -n 3
N
fi

if step 6; then
echo "== 6/6 record of the node (pulled back with the results) and the settings it gets"
on_node <<'N'
set -e
export PATH="$HOME/.local/bin:$PATH"; K=$HOME/$REMOTE_KIT; cd "$HOME/$REMOTE_GIT/kayak-10-9"
{ date -u +%FT%TZ; . /etc/os-release; echo "$PRETTY_NAME $(uname -r)"; lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket)'; free -g | sed -n 2p
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  echo "kayak-10-9 $(cat COMMIT)"; echo "kayak-gen $(cat ../kayak-gen/COMMIT)"; .venv/bin/python --version
  uv pip freeze --python .venv/bin/python 2>/dev/null; } > "$K/node_info.txt"
.venv/bin/python "$K/node_profile.py"
N
fi

echo "node ready. Next: push_results.sh (to continue earlier chains), then on the node rehearse.sh or start.sh with profile rented."
