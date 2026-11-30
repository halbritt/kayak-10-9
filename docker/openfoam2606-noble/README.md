# OpenFOAM v2606 on Ubuntu 24.04, as on the hosts that built the CFD references

The paired CFD screen (`rsi/paired_cfd.py`) refuses to pair a candidate with a reference built by
a different interFoam binary (gate `cfd_reference_solver`). The current references were built on
Ubuntu 24.04 with `openfoam2606 2606.0~rc2-1`. An Ubuntu 26.04 host has the same package version
and "Build:" string but a different interFoam (Ubuntu 26.04 builds it against its own libraries).
This image holds the 24.04 build, so such a host can run the paired screen with the reference's
solver.

## Build

```sh
docker build -t kayak-openfoam2606:2606.0-rc2-1-noble docker/openfoam2606-noble
```

`openfoam.sources` is the opencfd apt source with its signing key, copied from a reference host.
The Dockerfile pins openfoam2606, Open MPI, glibc and libudev to the reference hosts' versions.

## Use

```sh
export KAYAK_RSI_OPENFOAM_CONTAINER=kayak-openfoam2606:2606.0-rc2-1-noble
python -m rsi promote --dry-run --tier2 --cfd-mode paired --candidate HULL --work-dir DIR --out OUT
```

With the variable set, every OpenFOAM command of the CFD paths runs in the image
(`cad/foam_exec.py`): as the caller's uid and gid, without network, with the case directory
bind-mounted at its own path, all MPI ranks in one container over shared memory. Paths outside
the case that a command needs can be added with `KAYAK_RSI_OPENFOAM_CONTAINER_MOUNTS=dir1:dir2`.
The OpenFOAM environment file keeps its path (`/usr/lib/openfoam/openfoam2606/etc/bashrc`), so
the reference key is unchanged. `solver_identity` hashes the image's interFoam inside the image
and records `container_image` and `container_image_id`, so the identity gate compares the binary
that actually ran.

Check before a run:

```sh
KAYAK_RSI_OPENFOAM_CONTAINER=kayak-openfoam2606:2606.0-rc2-1-noble python -c "
from rsi.fidelity import resolve_openfoam_bashrc
from rsi.paired_cfd import current_reference_key, resolve_cfd_reference_root, solver_identity, read_reference_identity
from rsi.baseline import load_baseline_reference
b = resolve_openfoam_bashrc(); k = current_reference_key(load_baseline_reference())
print(k, solver_identity(b)['interfoam_sha256'] == read_reference_identity(resolve_cfd_reference_root() / k)['interfoam_sha256'])"
```

## What was checked (2026-11-30)

- interFoam sha256 in the image: `b1c3459610eab2ff65d56b293b63382fb4555d564b9bc7cae071661973452161`,
  equal to the reference hosts' and to `solver_identity` in the current reference's meta.json.
- 224 files hashed on a reference host and in the image were byte-identical: every shared library
  interFoam loads (`ldd`, including libc and libm), every OpenFOAM library, the meshing and
  decomposition tools and `mpirun`.
- The 165 Debian packages present on both were at identical versions.
- One hull (`seed_v13_stage11_iter033_cand017`), paired at 5.5 and 6.2 kn on an Ubuntu 26.04 host:
  the candidate force and moment histories from the image were byte-identical to a reference
  host's run over all 900 steps. The host's own Ubuntu 26.04 interFoam, run with
  `--allow-foreign-cfd-reference`, also gave byte-identical histories. One hull does not show
  that the two binaries always agree, so the identity gate and its refusal stay as they are.
