# Shared by the scripts that run on the home host and reach a node. Source it; it sets:
#   CAMPAIGN     name of the campaign
#   LOCAL_KIT    ~/.cache/kayak-10-9/campaigns/$CAMPAIGN here: the deployed kit and the pulled results
#   REMOTE_KIT   the same directory on a node, relative to the node's home
#   ssh_opts NODE    options for ssh to NODE (also for rsync -e)
#   node_dir NODE    the directory under LOCAL_KIT that holds NODE's pulled results
# A host written USER@ADDRESS is a rented node: its key goes to a known-hosts file of this
# project, and the owner's ~/.ssh/known_hosts is not read or written (addresses of rented nodes
# are reused, so an old key there would block the connection). NODE_PORT=n is its ssh port when
# that is not 22 (container nodes). A host written as a plain name (an ssh alias such as
# peecee-wsl) uses the ordinary ssh settings.
CAMPAIGN=${CAMPAIGN:-k109_rsi_v18_wave}
LOCAL_KIT=${LOCAL_KIT:-$HOME/.cache/kayak-10-9/campaigns/$CAMPAIGN}
REMOTE_KIT=.cache/kayak-10-9/campaigns/$CAMPAIGN
CLOUD_KNOWN_HOSTS=${CLOUD_KNOWN_HOSTS:-$HOME/.cache/kayak-10-9/cloud_known_hosts}
ssh_opts() {
  case $1 in
    *@*) echo "-o UserKnownHostsFile=$CLOUD_KNOWN_HOSTS -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o BatchMode=yes${NODE_PORT:+ -p $NODE_PORT}" ;;
    *)   echo "-o ConnectTimeout=20 -o BatchMode=yes" ;;
  esac
}
node_dir() { echo "node_$(echo "$1" | sed 's/.*@//; s/[^A-Za-z0-9_-]/_/g')"; }
