#!/usr/bin/env bash
# Put pulled results onto a node so that its search continues the same seed chains (a node was
# lost, or the search moves from one host to another). Run after setup_node.sh, before start.sh.
#   push_results.sh NODE FROM
#   FROM   a pulled results directory under the local kit, e.g. node_peecee-wsl
# Copies the chains (arm_*/), the shared pose guides and the launch record. Refuses when the node
# already has chains, so that newer results there are never overwritten (FORCE=1 to do it anyway).
# The chains keep the paths of the host that wrote them; stage_driver.py finds the files under
# the chain's own directory.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); . "$HERE/lib.sh"
NODE=${1:?node}; FROM=$LOCAL_KIT/${2:?pulled results directory, e.g. node_peecee-wsl}
[ -d "$FROM" ] || { echo "$FROM: no such directory"; exit 2; }
ls -d "$FROM"/arm_* >/dev/null 2>&1 || { echo "$FROM holds no chains (arm_*)"; exit 2; }
O=$(ssh_opts "$NODE")
there=$(ssh $O "$NODE" "ls -d $REMOTE_KIT/arm_* 2>/dev/null | wc -l")
if [ "$there" != 0 ] && [ "${FORCE:-}" != 1 ]; then
  echo "$NODE already has $there chain directories in $REMOTE_KIT. Not copying (FORCE=1 overrides)."; exit 1
fi
if ssh $O "$NODE" "pgrep -f '$CAMPAIGN/run_arms[.]py' >/dev/null"; then echo "a runner is going on $NODE: stop it first (stop.sh)"; exit 1; fi
ssh $O "$NODE" "mkdir -p $REMOTE_KIT"
rsync -a -e "ssh $O" --include 'arm_*/***' --include 'pose_guides.json' --include 'launches.jsonl' --include 'arms.log' --exclude '*' "$FROM/" "$NODE:$REMOTE_KIT/"
ssh $O "$NODE" "cd $REMOTE_KIT && for d in arm_*; do echo \"\$d: \$(ls -d \$d/stage[0-9][0-9] 2>/dev/null | wc -l) stage directories\"; done"
