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


def test_two_96gb_cards_and_96_threads_give_the_profile_planned_for_that_node():
    s = node_profile.derive(96, 384, [97 * GIB, 97 * GIB])
    assert (s["runs"], s["workers"], s["gpus"], s["cap_gib"]) == (8, 11, "0,1", 8)
    assert s["need_gib"] == 4 * 8 + 2  # four chains on each card


def test_one_96gb_card_is_bound_by_threads_or_by_the_start_of_four_chains_a_card():
    assert node_profile.derive(48, 180, [97 * GIB])["runs"] == 4
    assert node_profile.derive(128, 500, [97 * GIB])["runs"] == 4
    s = node_profile.derive(24, 90, [97 * GIB])
    assert (s["runs"], s["workers"], s["gpus"], s["cap_gib"], s["need_gib"]) == (2, 11, "0", 8, 18)


def test_a_card_with_13_gib_free_gets_the_tight_cap_and_two_chains():
    # the measured case: a 24 GiB card of which another user holds 11
    s = node_profile.derive(24, 47, [13 * GIB + 700])
    assert (s["runs"], s["cap_gib"], s["need_gib"]) == (2, 5, 12)


def test_few_threads_still_give_one_chain_and_at_least_four_workers():
    s = node_profile.derive(4, 32, [24 * GIB])
    assert (s["runs"], s["workers"]) == (1, 4)
    assert node_profile.derive(8, 32, [24 * GIB])["workers"] == 7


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
        node_profile.derive(64, 256, [6 * GIB])  # under 5 GiB cap plus 2 GiB left free
    with pytest.raises(node_profile.NoFit, match="not enough memory"):
        node_profile.derive(64, 256, [97 * GIB, 3 * GIB])  # the fullest card decides


def test_the_need_is_what_the_fullest_card_carries():
    s = node_profile.derive(96, 384, [97 * GIB, 97 * GIB], runs=5)
    assert s["need_gib"] == 3 * 8 + 2


def test_tune_reads_the_measured_rehearsal():
    # 2 chains on 24 threads: load 7, card 46 % busy, 13.7 GiB free when idle
    t = node_profile.tune(2, 7.0, 46.0, 24, 47, [int(13.7 * GIB)])
    assert (t["by_cpu"], t["by_gpu"], t["by_memory"]) == (5, 3, 2)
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
    recorded = "/home/someone-else/.cache/kayak-10-9/campaigns/k/arm_strict/stage01/candidates/iter029_cand016/candidate.hull.json"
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
    assert got[0] == "1" and got[2:] == ["24", "1", "0", "8", "10", "[]"]
    assert 4 <= int(got[1]) <= 12


def test_the_kit_names_no_address_and_no_home_directory():
    for f in KIT.rglob("*"):
        if f.is_file() and f.suffix in {".sh", ".py", ".json", ".md"} and "seeds" not in f.parts:
            text = f.read_text()
            assert "/home/" not in text, f
            assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", text), f
