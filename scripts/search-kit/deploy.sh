#!/usr/bin/env bash
# Put this kit where it runs: ~/.cache/kayak-10-9/campaigns/<campaign>/ on this host, or on a node.
#   deploy.sh            this host (the copy that pull.sh, stop_rule.py and a local search use)
#   deploy.sh NODE       a node (setup_node.sh does this as one of its steps)
# Only the kit's own files are written; results next to them are left alone.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib.sh"
# Only directories are left out (results); node_profile.py and rehearsal_report.py are kit files.
FILES=(--exclude '__pycache__/' --exclude '/node_*/' --exclude '/arm_*/' --exclude '/rehearsal/')
if [ $# -eq 0 ]; then
  mkdir -p "$LOCAL_KIT"; rsync -a "${FILES[@]}" "$HERE/" "$LOCAL_KIT/"; echo "kit deployed to $LOCAL_KIT"
else
  O=$(ssh_opts "$1"); ssh $O "$1" "mkdir -p $REMOTE_KIT"
  rsync -a "${FILES[@]}" -e "ssh $O" "$HERE/" "$1:$REMOTE_KIT/"; echo "kit deployed to $1:$REMOTE_KIT"
fi
