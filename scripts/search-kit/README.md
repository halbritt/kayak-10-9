# Search kit

Scripts that run a deep hull search (`rsi run`) as several seed chains on one host, keep it
restartable, and move it between hosts. The search itself, its objective and its gates are in
`rsi/`; nothing here changes which hulls pass.

The kit runs from a deployed copy, `~/.cache/kayak-10-9/campaigns/<campaign>/`, on the host that
searches. Results are written next to it. On the home host the same directory holds the results
pulled from each node (`node_<name>/`). The campaign name is `CAMPAIGN` in `lib.sh`.

## Parts

| File | Runs on | What it does |
| --- | --- | --- |
| `start.sh PROFILE DEADLINE [REPO] [PYTHON]` | search host | Starts or continues every chain. Refuses when the GPU lacks the room. Never starts or stops a service. |
| `stop.sh` | search host | Stops the runner and everything it started. Use only this to stop a search: killing `rsi run` alone leaves solver processes holding GPU memory. |
| `rehearse.sh PROFILE REPO [PYTHON]` | search host | About 20 minutes in `rehearsal/`: throughput, and a stop in the middle of a stage followed by a resume. |
| `rehearsal_report.py DIR` | search host | Reads a rehearsal or a results directory: hulls per hour, resume checks, load, GPU use, and how many chains the host has room for. |
| `node_profile.py` | search host | The settings of profile `rented`, derived from the host's threads, memory and GPUs. |
| `run_arms.py`, `stage_driver.py` | search host | The runner and the per-chain stage loop that `start.sh` starts. |
| `setup_node.sh NODE [REPO]` | home host | Prepares a rented node: code at the committed HEAD, Python environment, kit, checks. Does not start a search. |
| `deploy.sh [NODE]` | home host | Copies the kit to its place on this host or on a node. |
| `push_results.sh NODE FROM` | home host | Puts pulled results on a node, so its search continues the same chains. |
| `pull.sh NODE` | home host | Copies a node's results home and prints one line per chain. |
| `watch_node.sh NODE [SECONDS]` | home host | Pulls every few minutes until the stop rule is met, the runner ends or the node is gone. |
| `health.sh [--after S] NODE` | home host | One check for a watcher that runs every few minutes: copies the results home, then one line per chain (rows, seconds since its last hull, failed GPU attempts) and HEALTHY, ALARM or STOP RULE MET. A chain quiet for 7 minutes is an alarm. |
| `stalled_chains.py DIR [S]` | home host | Chains of a pulled directory whose newest ledger is older than S seconds (used by `watch_node.sh`). |
| `stop_rule.py [DIR]` | home host | The stop rule: every chain's best gain moved less than 0.0002 kn over its last three stages. |

## A rented node, from nothing to a running search

A rented node can disappear without notice. What has been pulled is what is kept, so start
`watch_node.sh` as soon as the search runs.

```sh
cd scripts/search-kit
./deploy.sh                                   # this host's copy of the kit
./setup_node.sh USER@ADDRESS                  # NODE_PORT=n when ssh is not on port 22
./push_results.sh USER@ADDRESS node_NAME      # only to continue chains pulled earlier
ssh ... 'cd ~/.cache/kayak-10-9/campaigns/CAMPAIGN && ./rehearse.sh rented ~/git/kayak-10-9'
ssh ... 'cd ~/.cache/kayak-10-9/campaigns/CAMPAIGN && ~/git/kayak-10-9/.venv/bin/python rehearsal_report.py rehearsal'
ssh ... 'cd ~/.cache/kayak-10-9/campaigns/CAMPAIGN && [RUNS_OVERRIDE=n] ./start.sh rented YYYY-MM-DDTHH:MM'
./watch_node.sh USER@ADDRESS
```

ssh to a node written `USER@ADDRESS` uses a known-hosts file of this project
(`~/.cache/kayak-10-9/cloud_known_hosts`), because addresses of rented nodes are reused.

To change the number of chains on a running node: `stop.sh`, then `start.sh` with
`RUNS_OVERRIDE=n`. Every chain continues from its last completed iteration.

## What is checked before a search is trusted

- `setup_node.sh` step 5: the code imports from the node's own copy, the gates version and the
  baseline reference load, every GPU solves a linear system, and three test files pass.
- `rehearsal_report.py`: the baseline scores 0.0 against itself in every chain, no candidate
  appears twice after a resume, and no iteration is missing.
- `node_info.txt` on the node (pulled home with the results) records the hardware, the two
  commits and the version of every Python package the search ran with.
