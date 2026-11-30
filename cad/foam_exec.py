"""How the tool runs a shell command in an OpenFOAM environment: on this host, or in a container.

Every OpenFOAM command of the CFD paths (meshing, decomposition, ``mpirun ... interFoam -parallel``,
the solver-identity probe) is a bash command that sources the environment file ``bashrc`` first.
By default bash runs on this host. With ``KAYAK_RSI_OPENFOAM_CONTAINER=<image>`` the same bash
command runs in that Docker image instead:

- as the caller's uid and gid, without network, with the working directory bind-mounted at the
  same absolute path (and every path listed in ``KAYAK_RSI_OPENFOAM_CONTAINER_MOUNTS``, separated
  by ``:``), so the files it writes are where and whose the host expects;
- with all MPI ranks in the one container, talking over shared memory (``--shm-size``);
- with ``bashrc`` read inside the image, so the path string the CFD reference key holds
  (``/usr/lib/openfoam/openfoam2606/etc/bashrc``) is unchanged and names the image's install.

The solver identity (``rsi.paired_cfd.solver_identity``) is then the digest of the image's
interFoam, computed inside the image, so a reference built by the same binary elsewhere matches
for that reason and no other. docker/openfoam2606-noble/ builds the image of the hosts that built
the current references.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

CONTAINER_ENV = "KAYAK_RSI_OPENFOAM_CONTAINER"
MOUNTS_ENV = "KAYAK_RSI_OPENFOAM_CONTAINER_MOUNTS"
DOCKER = "docker"
# Shared memory for Open MPI's on-node transport. Docker's default /dev/shm is 64 MB.
SHM_SIZE = "2g"
# Open MPI's single-copy transfer (CMA) needs ptrace rights a container does not have by default.
# Without it the shared-memory transport copies through its buffers instead: the bytes received
# are the same.
_CONTAINER_ENVIRONMENT = ("HOME=/tmp", "OMPI_MCA_btl_vader_single_copy_mechanism=none")


def container_image() -> str | None:
    """The image OpenFOAM commands run in, or None to run them on this host."""
    image = os.environ.get(CONTAINER_ENV, "").strip()
    return image or None


def _bind_paths(cwd: Path | None) -> list[str]:
    paths = [os.path.abspath(cwd)] if cwd is not None else []
    for extra in os.environ.get(MOUNTS_ENV, "").split(":"):
        if extra.strip():
            paths.append(os.path.abspath(extra.strip()))
    out: list[str] = []
    for p in paths:
        if "," in p:
            raise ValueError(f"cannot bind-mount a path with a comma into the OpenFOAM container: {p}")
        if not os.path.isdir(p):
            raise FileNotFoundError(f"directory to bind-mount into the OpenFOAM container does not exist: {p}")
        if p not in out:
            out.append(p)
    return out


def foam_argv(bashrc: Path, shell_cmd: str, script: str, cwd: Path | None = None) -> list[str]:
    """The argv that runs ``script`` (bash, with $1 = ``bashrc`` and $2 = ``shell_cmd``) in ``cwd``."""
    bash = ["bash", "--noprofile", "--norc", "-c", script, "foam", str(bashrc), shell_cmd]
    image = container_image()
    if image is None:
        return bash
    argv = [DOCKER, "run", "--rm", "--init", "--network=none", f"--shm-size={SHM_SIZE}", "--user", f"{os.getuid()}:{os.getgid()}"]
    for env in _CONTAINER_ENVIRONMENT:
        argv += ["-e", env]
    for p in _bind_paths(cwd):
        argv += ["--mount", f"type=bind,source={p},target={p}"]
    if cwd is not None:
        argv += ["--workdir", os.path.abspath(cwd)]
    return argv + [image] + bash


def image_id(image: str) -> str | None:
    """The content ID (sha256:...) of a local image, or None when Docker does not have it."""
    try:
        res = subprocess.run([DOCKER, "image", "inspect", "--format", "{{.Id}}", image], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = res.stdout.strip()
    return out if res.returncode == 0 and out else None


def bashrc_present(bashrc: Path) -> bool:
    """Whether the OpenFOAM environment file exists where the commands run: on this host, or in
    the container image."""
    image = container_image()
    if image is None:
        return Path(bashrc).is_file()
    try:
        res = subprocess.run(foam_argv(bashrc, "", 'test -f "$1"'), capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


# The script of run_openfoam_cfd._run_foam: the command runs only when the environment loaded.
RUN_SCRIPT = 'setup=$1; cmd=$2; source "$setup" "" >/dev/null 2>&1 && eval "$cmd"'


def run_foam(bashrc: Path, cwd: Path, shell_cmd: str, log_path: Path) -> int:
    """run_openfoam_cfd._run_foam, on this host or in the container: run ``shell_cmd`` in ``cwd``
    with the OpenFOAM environment of ``bashrc``, output to ``log_path``; return the exit code.

    run_openfoam_cfd.py itself is not edited for this: the CFD reference key hashes that file's
    bytes, and a reference costs hours. rsi.fidelity.openfoam_case_runner binds this function in
    its place."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = foam_argv(bashrc, shell_cmd, RUN_SCRIPT, cwd)
    with log_path.open("wb") as out:
        res = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, check=False)
    return res.returncode
