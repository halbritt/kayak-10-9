"""The search kit (scripts/search-kit): settings derived from a node, the stop rule over chains
that moved between nodes, and hull paths of a chain that moved. No solver and no GPU is used."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1] / "scripts" / "search-kit"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"search_kit_{name}", KIT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


node_profile = _load("node_profile")
stage_driver = _load("stage_driver")
stop_rule = _load("stop_rule")

GIB = 1024


def _settings(s: dict) -> tuple:
    return s["runs"], s["workers"], s["solver_procs_per_run"], s["cap_gib"], s["need_gib"], s["gpus"]


def test_two_96gb_cards_give_four_chains_a_card_with_three_solver_processes_each():
    # a card holds 17 processes at the 5 GiB cap; four chains with 3 solver processes and their
    # own process each are 16: 16 x 5.5 + 2 = 90 GiB
    assert _settings(node_profile.derive(96, 384, [97 * GIB, 97 * GIB])) == (8, 24, 3, 5, 90, "0,1")


def test_the_container_node_of_2026_12_01():
    # 81.6 CPUs by its cgroup limit, two 96 GB cards: three chains a card
    assert _settings(node_profile.derive(81, 292, [97252, 97252])) == (6, 24, 4, 5, 85, "0,1")


def test_one_96gb_card_is_bound_by_threads_or_by_the_start_of_four_chains_a_card():
    assert node_profile.derive(48, 180, [97 * GIB])["runs"] == 4
    assert node_profile.derive(128, 500, [97 * GIB])["runs"] == 4
    # two chains leave room for four processes each at the roomy cap
    assert _settings(node_profile.derive(24, 90, [97 * GIB])) == (2, 24, 4, 8, 87, "0")


def test_a_card_with_13_gib_free_gets_two_chains_with_one_solver_process_each():
    # the measured case: a 24 GiB card of which another user holds 11
    assert _settings(node_profile.derive(24, 47, [13 * GIB + 700])) == (2, 24, 1, 5, 13, "0")


def test_few_threads_give_one_chain_few_workers_and_few_solver_processes():
    s = node_profile.derive(4, 32, [24 * GIB])
    assert (s["runs"], s["workers"], s["solver_procs_per_run"]) == (1, 4, 1)
    s = node_profile.derive(8, 32, [24 * GIB])
    assert (s["runs"], s["workers"], s["solver_procs_per_run"]) == (1, 7, 3)
    assert s["need_gib"] <= 24


def test_workers_are_one_a_hull_from_ten_threads_a_run():
    assert node_profile.derive(10, 64, [24 * GIB])["workers"] == 24
    assert node_profile.derive(9, 64, [24 * GIB])["workers"] == 8


def test_solver_processes_never_exceed_what_the_fullest_card_holds():
    for free in range(8 * GIB, 100 * GIB, 3 * GIB + 137):
        for threads in (8, 24, 81, 192):
            if free < 13 * GIB:  # two processes a run on a two-card node: 2 x 5.5 + 2 GiB
                with pytest.raises(node_profile.NoFit):
                    node_profile.derive(threads, 512, [free, free + 9 * GIB])
                continue
            s = node_profile.derive(threads, 512, [free, free + 9 * GIB])
            on_card = -(-s["runs"] // 2)
            held = on_card * node_profile.gpu_procs_of_a_run(s["solver_procs_per_run"], 2) * (s["cap_gib"] + 0.5) + 2
            assert held <= free / GIB and s["need_gib"] * GIB <= free + GIB, (free, threads, s)
            assert 1 <= s["solver_procs_per_run"] <= 4


def test_main_memory_limits_the_chains():
    assert node_profile.derive(96, 30, [97 * GIB, 97 * GIB])["runs"] == 3  # (30 - 8) // 7


def test_asked_runs_must_fit_the_memory():
    assert node_profile.derive(24, 90, [97 * GIB], runs=6)["runs"] == 6
    with pytest.raises(node_profile.NoFit, match="memory holds 4"):
        node_profile.derive(24, 90, [24 * GIB], runs=5)
    with pytest.raises(node_profile.NoFit):
        node_profile.derive(24, 90, [24 * GIB], runs=0)


def test_no_gpu_or_no_room_is_refused_not_worked_around():
    with pytest.raises(node_profile.NoFit, match="no GPU"):
        node_profile.derive(64, 256, [])
    with pytest.raises(node_profile.NoFit, match="not enough memory"):
        node_profile.derive(64, 256, [6 * GIB])  # under 5.5 GiB for a process plus 2 GiB left free
    with pytest.raises(node_profile.NoFit, match="not enough memory"):
        node_profile.derive(64, 256, [97 * GIB, 3 * GIB])  # the fullest card decides


def test_the_need_is_what_the_fullest_card_carries():
    s = node_profile.derive(96, 384, [97 * GIB, 97 * GIB], runs=5)
    assert s["need_gib"] == 85  # three chains on the first card, 4 solver processes and their own each: 15 x 5.5 + 2


def test_the_runs_own_process_is_counted_on_the_card():
    assert node_profile.gpu_procs_of_a_run(1, 1) == 1  # on one card the run's own process is the solver
    assert node_profile.gpu_procs_of_a_run(1, 2) == 2  # on two cards a run on the second gets a solver process
    assert node_profile.gpu_procs_of_a_run(4, 1) == 5
    # two cards with 13 GiB free each hold two processes each: one chain a card, one solver process
    s = node_profile.derive(48, 128, [13 * GIB + 700, 13 * GIB + 700])
    assert (s["runs"], s["solver_procs_per_run"], s["cap_gib"], s["need_gib"]) == (2, 1, 5, 13)


def test_tune_reads_the_measured_rehearsal():
    # 2 chains on 24 threads: load 7, card 46 % busy, 13.7 GiB free when idle
    t = node_profile.tune(2, 7.0, 46.0, 24, 47, [int(13.7 * GIB)])
    assert (t["by_cpu"], t["by_gpu"], t["by_memory"]) == (5, 3, 2)  # (13.7 - 2) // 5.5
    assert (t["runs_fit"], t["bound_by"]) == (2, "memory")
    # the same load on a card with room: the GPU's speed is the bound
    t = node_profile.tune(2, 7.0, 46.0, 24, 90, [97 * GIB])
    assert (t["runs_fit"], t["bound_by"]) == (3, "GPU")
    # an idle card and a busy host: the threads are the bound
    t = node_profile.tune(2, 12.0, 10.0, 16, 90, [97 * GIB])
    assert (t["runs_fit"], t["bound_by"]) == (2, "CPU")
    with pytest.raises(ValueError):
        node_profile.tune(2, 0.0, 46.0, 24, 90, [97 * GIB])


def test_a_container_reports_its_own_limits_not_the_machines():
    assert node_profile.container_limits("9600000 100000", str(377 * 2**30)) == (96.0, 377.0)
    assert node_profile.container_limits("max 100000", "max") == (None, None)
    assert node_profile.container_limits(None, None) == (None, None)
    assert node_profile.container_limits("garbage", "garbage") == (None, None)


def test_deploy_copies_every_kit_file_and_leaves_results_alone(tmp_path):
    local = tmp_path / "kit"
    (local / "node_peecee" / "arm_strict").mkdir(parents=True)
    (local / "node_peecee" / "arm_strict" / "progress.json").write_text("kept")
    env = {**os.environ, "LOCAL_KIT": str(local)}
    subprocess.run(["bash", str(KIT / "deploy.sh")], env=env, check=True, capture_output=True)
    source = sorted(f.name for f in KIT.iterdir() if f.name != "__pycache__")
    assert sorted(f.name for f in local.iterdir() if f.name != "node_peecee") == source
    assert {"node_profile.py", "rehearsal_report.py", "rehearse.sh"} <= set(source)
    assert (local / "node_peecee" / "arm_strict" / "progress.json").read_text() == "kept"


def _chain(root: Path, node: str, arm: str, bests: list[float], mtime: float | None = None) -> None:
    d = root / node / arm
    d.mkdir(parents=True)
    f = d / "progress.json"
    f.write_text(json.dumps({"stages": [{"stage": i + 1, "best_gain_kn_so_far": b} for i, b in enumerate(bests)]}))
    if mtime is not None:
        os.utime(f, (mtime, mtime))


def test_stop_rule_counts_a_moved_chain_once_with_its_longest_copy(tmp_path, capsys):
    settled = [0.0027, 0.0030, 0.00305, 0.00308, 0.00310]
    _chain(tmp_path, "node_first", "arm_strict", settled[:1])  # the copy left behind by the first host
    _chain(tmp_path, "node_second", "arm_strict", settled)
    _chain(tmp_path, "node_second", "arm_strict_r1", [0.0029, 0.00295, 0.00296, 0.00297])
    assert stop_rule.main(str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "arm_strict (node_second): 5 stages" in out and "node_first" not in out
    assert "STOP RULE MET" in out


def test_stop_rule_is_not_met_while_a_chain_moves_or_is_short(tmp_path, capsys):
    _chain(tmp_path, "node_a", "arm_strict", [0.0010, 0.0020, 0.0030, 0.0040])
    assert stop_rule.main(str(tmp_path)) == 1
    _chain(tmp_path, "node_a", "arm_strict_r1", [0.0030, 0.0030, 0.0030])
    assert stop_rule.main(str(tmp_path)) == 1
    assert "too few stages" in capsys.readouterr().out


def test_stop_rule_takes_the_newer_copy_when_two_have_the_same_stages(tmp_path):
    now = time.time()
    _chain(tmp_path, "node_old", "arm_strict", [0.0, 0.0010, 0.0020, 0.0030], mtime=now - 3600)
    _chain(tmp_path, "node_new", "arm_strict", [0.0030, 0.0030, 0.0030, 0.0030], mtime=now)
    assert stop_rule.chains(str(tmp_path))["arm_strict"][1] == "node_new"


def test_stop_rule_with_no_chain_is_not_met(tmp_path):
    assert stop_rule.main(str(tmp_path)) == 1


def test_a_moved_chain_finds_its_hull_under_its_own_directory(tmp_path):
    chain = tmp_path / "arm_strict"
    hull = chain / "stage01" / "candidates" / "iter029_cand016" / "candidate.hull.json"
    hull.parent.mkdir(parents=True)
    hull.write_text("{}")
    # the path another host wrote: its home directory does not exist here
    recorded = "/srv/another-host/.cache/kayak-10-9/campaigns/k/arm_strict/stage01/candidates/iter029_cand016/candidate.hull.json"
    assert stage_driver.local_path(recorded, chain) == hull
    assert stage_driver.local_path(str(hull), chain) == hull  # a path that exists is used as it is
    with pytest.raises(FileNotFoundError):
        stage_driver.local_path(recorded.replace("stage01", "stage02"), chain)


def test_node_profile_shell_output_is_what_start_sh_evaluates(tmp_path):
    fake = tmp_path / "nvidia-smi"
    fake.write_text("#!/bin/sh\necho 97000\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    out = subprocess.run([sys.executable, str(KIT / "node_profile.py"), "--shell", "--runs", "1"],
                         capture_output=True, text=True, env=env, check=True).stdout.strip()
    got = subprocess.run(["bash", "-c", f'{out}; echo "$RUNS $WORKERS $POP $PROCS $GPUS $CAP_GIB $NEED_GIB [$PIN]"'],
                         capture_output=True, text=True, check=True).stdout.split()
    assert got[0] == "1" and got[2] == "24" and got[4] == "0" and got[7] == "[]"
    assert 4 <= int(got[1]) <= 24 and 1 <= int(got[3]) <= 4 and got[5] in ("5", "8")


def test_the_kit_names_no_address_and_no_home_directory():
    for f in KIT.rglob("*"):
        if f.is_file() and f.suffix in {".sh", ".py", ".json", ".md"} and "seeds" not in f.parts:
            text = f.read_text()
            assert "/" + "home/" not in text, f  # spelt in two parts: test_naval_arch_pipeline reads this file too
            assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", text), f


def test_stop_rule_counts_a_chain_that_has_no_finished_stage(tmp_path, capsys):
    _chain(tmp_path, "node_a", "arm_strict", [0.0030, 0.0030, 0.0030, 0.0030])
    assert stop_rule.main(str(tmp_path)) == 0
    (tmp_path / "node_a" / "arm_strict_r1" / "stage01").mkdir(parents=True)  # in its first stage
    assert stop_rule.main(str(tmp_path)) == 1
    assert "arm_strict_r1 (node_a): 0 stages" in capsys.readouterr().out


def _rehearsal(tmp_path: Path, samples: list[str]) -> str:
    root = tmp_path / "rehearsal"
    root.mkdir()
    (root / "marks.txt").write_text("start 1000 x\nkill 1600 x\nrestart 1610 x\nstop 2200 x\n")
    (root / "samples.csv").write_text("\n".join(samples) + "\n")
    (root / "launches.jsonl").write_text(json.dumps({"runs": 2}) + "\n")
    fake = tmp_path / "nvidia-smi"
    fake.write_text("#!/bin/sh\necho 97000\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    return subprocess.run([sys.executable, str(KIT / "rehearsal_report.py"), str(root)],
                          capture_output=True, text=True, env=env, check=True).stdout


def test_report_reads_the_containers_own_cpu_time_and_leaves_out_the_start_up(tmp_path):
    # 8 threads busy in both windows by the CPU time used; the load average is the whole machine's (300)
    samples = [f"{t},300.0;{(t - 1000) * 8_000_000},50,1000" for t in range(1000, 2201, 100)]
    out = _rehearsal(tmp_path, samples)
    assert "8.0 threads busy (CPU time used)" in out
    assert "GPU busy 50 %" in out
    assert "(10 samples, start-up left out)" in out  # 1200..1600 and 1800..2200; 1000, 1100, 1700 are start-up


def test_report_falls_back_to_the_load_average_and_says_so(tmp_path):
    samples = [f"{t},6.0,40,1000;60,2000" for t in range(1000, 2201, 100)]
    out = _rehearsal(tmp_path, samples)
    assert "6.0 threads busy (load average)" in out
    assert "GPU busy 40 %, 60 %" in out
    assert "room for chains:" in out


stalled_chains = _load("stalled_chains")


def test_a_chain_that_stopped_writing_hulls_is_reported(tmp_path):
    now = 1_000_000.0
    for arm, age in (("arm_strict", 60), ("arm_strict_r1", 3000), ("arm_strict_r2", 1199)):
        f = tmp_path / arm / "stage02" / "ledger.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("{}")
        os.utime(f, (now - age, now - age))
        old = tmp_path / arm / "stage01" / "ledger.jsonl"  # an earlier stage does not count
        old.parent.mkdir()
        old.write_text("{}")
        os.utime(old, (now - 9000, now - 9000))
    (tmp_path / "arm_strict_r3").mkdir()  # not started yet
    assert stalled_chains.stalled(str(tmp_path), 1200, now=now) == [("arm_strict_r1", 3000.0)]
    assert stalled_chains.stalled(str(tmp_path), 4000, now=now) == []
    done = subprocess.run([sys.executable, str(KIT / "stalled_chains.py"), str(tmp_path), "1"], capture_output=True, text=True)
    assert done.returncode == 1 and "arm_strict: no hull written for" in done.stdout


def test_every_shell_script_of_the_kit_parses():
    scripts = sorted(KIT.glob("*.sh"))
    assert {"health.sh", "start.sh", "stop.sh", "setup_node.sh", "watch_node.sh"} <= {f.name for f in scripts}
    for f in scripts:
        done = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        assert done.returncode == 0, (f.name, done.stderr)
