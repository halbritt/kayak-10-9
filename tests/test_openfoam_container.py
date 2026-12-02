"""OpenFOAM commands in a container image (cad/foam_exec.py), with Docker replaced by a fake.

The fake ``docker`` runs the command after the image name on this host, and sets
``FAKE_IMAGE_ROOT`` first: the test bashrc puts ``$FAKE_IMAGE_ROOT/bin`` on PATH when it is set,
so a command that really goes through ``docker run`` finds the "image's" interFoam, and one that
runs on the host finds the host's.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from rsi.fidelity import _ensure_cad_on_path, openfoam_bashrc_present, openfoam_case_runner
from rsi.paired_cfd import solver_identity

_ensure_cad_on_path()
import foam_exec  # noqa: E402

IMAGE = "test-openfoam:1"
_FAKE_DOCKER = """#!/bin/bash
printf '%s\\n' "$*" >> "$FAKE_DOCKER_LOG"
case "$1" in
  image) [ -n "$FAKE_DOCKER_HAS_IMAGE" ] && echo "sha256:0123abcd" && exit 0; exit 1 ;;
  run)
    shift
    while [ $# -gt 0 ] && [ "$1" != "$FAKE_DOCKER_HAS_IMAGE" ]; do shift; done
    [ $# -gt 0 ] || { echo "Unable to find image" >&2; exit 125; }
    shift
    export FAKE_IMAGE_ROOT="$FAKE_IMAGE_DIR"
    exec "$@" ;;
esac
exit 2
"""


def _solver(root: Path, banner: str) -> Path:
    (root / "bin").mkdir(parents=True)
    solver = root / "bin" / "interFoam"
    solver.write_text(f"#!/bin/sh\necho 'Build: {banner}'\n")
    solver.chmod(0o755)
    return solver


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(_FAKE_DOCKER)
    docker.chmod(0o755)
    host_solver = _solver(tmp_path / "host_foam", "_host-20260101")
    image_solver = _solver(tmp_path / "image_foam", "_image-20260101")
    bashrc = tmp_path / "etc" / "bashrc"
    bashrc.parent.mkdir()
    bashrc.write_text(f'export PATH="${{FAKE_IMAGE_ROOT:-{tmp_path / "host_foam"}}}/bin:$PATH"\n')
    log = tmp_path / "docker.log"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    monkeypatch.setenv("FAKE_DOCKER_HAS_IMAGE", IMAGE)
    monkeypatch.setenv("FAKE_IMAGE_DIR", str(tmp_path / "image_foam"))
    monkeypatch.delenv("FAKE_IMAGE_ROOT", raising=False)
    monkeypatch.delenv(foam_exec.MOUNTS_ENV, raising=False)
    monkeypatch.delenv(foam_exec.CONTAINER_ENV, raising=False)
    return {"bashrc": bashrc, "host_solver": host_solver, "image_solver": image_solver, "log": log}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_without_the_setting_commands_run_on_this_host_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(foam_exec.CONTAINER_ENV, raising=False)
    argv = foam_exec.foam_argv(Path("/opt/of/bashrc"), "interFoam", foam_exec.RUN_SCRIPT, tmp_path)
    assert argv == ["bash", "--noprofile", "--norc", "-c", foam_exec.RUN_SCRIPT, "foam", "/opt/of/bashrc", "interFoam"]
    # run_foam stands in for run_openfoam_cfd._run_foam, whose file the reference key hashes (an
    # edit there costs a new reference): the two must run the same script.
    source = (Path(foam_exec.__file__).parent / "run_openfoam_cfd.py").read_text()
    assert f"'{foam_exec.RUN_SCRIPT}'" in source
    assert openfoam_case_runner()._run_foam is foam_exec.run_foam


def test_container_argv_mounts_the_case_at_its_own_path_as_this_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case, extra = tmp_path / "case", tmp_path / "reference"
    case.mkdir()
    extra.mkdir()
    monkeypatch.setenv(foam_exec.CONTAINER_ENV, IMAGE)
    monkeypatch.setenv(foam_exec.MOUNTS_ENV, f"{extra}:{case}")
    argv = foam_exec.foam_argv(Path("/usr/lib/openfoam/openfoam2606/etc/bashrc"), "mpirun -np 6 interFoam -parallel", "S", case)
    i = argv.index(IMAGE)
    opts, inner = argv[:i], argv[i + 1 :]
    assert opts[:3] == ["docker", "run", "--rm"] and "--network=none" in opts
    assert opts[opts.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    mounts = [opts[k + 1] for k, a in enumerate(opts) if a == "--mount"]
    assert mounts == [f"type=bind,source={case},target={case}", f"type=bind,source={extra},target={extra}"]
    assert opts[opts.index("--workdir") + 1] == str(case)
    assert any(a.startswith("--shm-size=") for a in opts)
    # The bashrc path is the one the reference key holds, read inside the image.
    assert inner == ["bash", "--noprofile", "--norc", "-c", "S", "foam", "/usr/lib/openfoam/openfoam2606/etc/bashrc", "mpirun -np 6 interFoam -parallel"]

    monkeypatch.setenv(foam_exec.MOUNTS_ENV, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        foam_exec.foam_argv(Path("/b"), "x", "S", case)


def test_run_foam_in_the_container_writes_into_the_case(fake_docker: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = tmp_path / "case"
    case.mkdir()
    monkeypatch.setenv(foam_exec.CONTAINER_ENV, IMAGE)
    rc = foam_exec.run_foam(fake_docker["bashrc"], case, "interFoam > logs/interFoam.log && pwd > logs/pwd", case / "logs" / "pipeline.log")
    assert rc == 0
    assert (case / "logs" / "interFoam.log").read_text().strip() == "Build: _image-20260101"
    assert (case / "logs" / "pwd").read_text().strip() == str(case)
    assert f"--workdir {case}" in fake_docker["log"].read_text()

    # A command that fails in the environment fails the run, as on the host.
    assert foam_exec.run_foam(fake_docker["bashrc"], case, "false", case / "logs" / "pipeline.log") != 0


def test_solver_identity_is_the_image_binary_and_names_the_image(fake_docker: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    bashrc = fake_docker["bashrc"]
    host = solver_identity(bashrc)
    assert host["interfoam_sha256"] == _sha(fake_docker["host_solver"]) and "container_image" not in host

    monkeypatch.setenv(foam_exec.CONTAINER_ENV, IMAGE)
    inside = solver_identity(bashrc)
    assert inside["interfoam_sha256"] == _sha(fake_docker["image_solver"]) != host["interfoam_sha256"]
    assert inside["interfoam_path"] == str(fake_docker["image_solver"])
    assert inside["build"] == "_image-20260101" and inside["bashrc"] == str(bashrc)
    assert inside["container_image"] == IMAGE and inside["container_image_id"] == "sha256:0123abcd"
    assert "in a container" in inside["platform"]

    # No such image: no identity, which the identity check treats as unknown and refuses.
    monkeypatch.setenv(foam_exec.CONTAINER_ENV, "absent-image:0")
    with pytest.raises(RuntimeError, match="absent-image:0"):
        solver_identity(bashrc)


def test_bashrc_is_looked_for_where_openfoam_runs(fake_docker: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "nowhere" / "bashrc"
    assert openfoam_bashrc_present(fake_docker["bashrc"]) and not openfoam_bashrc_present(missing)
    monkeypatch.setenv(foam_exec.CONTAINER_ENV, IMAGE)
    assert openfoam_bashrc_present(fake_docker["bashrc"]) and not openfoam_bashrc_present(missing)
    assert "run" in fake_docker["log"].read_text()
    monkeypatch.setenv(foam_exec.CONTAINER_ENV, "absent-image:0")
    assert not openfoam_bashrc_present(fake_docker["bashrc"])
