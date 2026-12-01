#!/usr/bin/env bash
# Copy a node's deep-search results to this host and print one line per seed chain. Safe to repeat.
#   pull.sh NODE      (NODE as in lib.sh: an ssh alias such as peecee-wsl, or USER@ADDRESS of a
#                      rented node; "local" for a search on this host)
# Results land in ~/.cache/kayak-10-9/campaigns/<campaign>/node_<name>/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib.sh"
NODE=${1:?node}
if [ "$NODE" = local ]; then DEST=$LOCAL_KIT; else
  DEST=$LOCAL_KIT/$(node_dir "$NODE"); mkdir -p "$DEST"
  rsync -a --exclude 'tier*cache*' -e "ssh $(ssh_opts "$NODE")" "$NODE:$REMOTE_KIT/" "$DEST/"
  date -u +%FT%TZ > "$DEST/last_pull.txt"
fi
python3 - "$DEST" <<'Q'
import json,sys,glob,os
for f in sorted(glob.glob(sys.argv[1]+"/arm_*/progress.json")):
    p=json.load(open(f)); b=p.get("best") or {}
    print(os.path.basename(os.path.dirname(f)), "stages", len(p["stages"]), "hulls", p.get("total_evaluated"), "best %+.5f"%b.get("gain",0), b.get("candidate_id"), "stage", b.get("stage"),
          "| best so far per stage:", " ".join("%.5f"%(s["best_gain_kn_so_far"] or 0) for s in p["stages"][-6:]), "| s/stage", [s["seconds"] for s in p["stages"]][-2:])
Q
