"""Wave drag of a hull in its running pose at many speeds, with the speeds solved side by side.

``running_wave_drag`` gives, for each speed, what these three calls of ``rsi.panel_solver`` give
one speed after another::

    r = ps.solve_free(vertices, faces, u, cfg, volume_m3=..., vcg_m=..., ...)
    case = ps.solve_wave_field(ps.pose_triangles(vertices, faces, r.h_m, r.trim_rad), [u], cfg,
                               h=r.h_m, trim=r.trim_rad, ...)
    drag = ps.wave_drag(case)[0]

to the last bit: the same pose iteration (``ps._FreeHull``, ``ps._PoseIteration``), the same flow
solve at every pose (``ps.solve_fixed``) and the same readings (``ps.wave_drag``). What differs is
the order in which the work is done:

* The hull's static pose is found once, not once for each speed.
* The flow solution of the last pose of each speed is kept, so the wave field is read from it
  and that pose is not solved a second time.
* The speeds iterate at the same time. Each has a host thread for its hydrostatic balance and
  its panel grid; the flow solves and the readings go to a few device threads, each on its own
  CUDA stream, so several poses are on the card at once (``KAYAK109_PANEL_GPU_STREAMS``, as for
  the speeds of one pose in ``ps.solve_fixed``). Each solve does the same arithmetic on the same
  numbers whatever else is on the card.

Several hulls may be solved at once from several threads of one process: they share the device
threads. A flow solve in flight holds about 1.5 GiB at 60 stations in single precision. When the
card has no room for all the streams, the solves that fail are repeated with fewer in flight.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import gc
import threading
import time
from typing import Any

import numpy as np

from rsi import panel_solver as ps

__all__ = ["PoseGuide", "RunningWave", "RunningWaveCurve", "pose_guide", "running_wave_drag"]


@dataclass
class RunningWave:
    """One speed: the flow result at the pose the iteration ended on, and the wave-field readings there."""

    speed_mps: float
    result: ps.PanelResult  # as ``ps.solve_free`` returns it (pose, iterations, converged or not)
    drag: ps.WaveDrag | None  # as ``ps.wave_drag`` returns it; None when the readings were not asked for

    def to_dict(self) -> dict[str, Any]:
        r, d = self.result, self.drag
        out: dict[str, Any] = {
            "speed_mps": self.speed_mps,
            "h_m": r.h_m,
            "trim_rad": r.trim_rad,
            "sinkage_m": r.sinkage_m,
            "pose_iterations": r.pose_iterations,
            "pose_converged": r.pose_converged,
            "pressure_N": r.rw_N,
            "fz_dyn_N": r.fz_dyn_N,
            "my_dyn_Nm": r.my_dyn_Nm,
        }
        if d is not None:
            out.update(
                wide_box_N=d.wide_box_N, close_box_N=d.close_box_N, wave_cut_N=d.wave_cut_N, value_N=d.value_N,
                spread_N=d.spread_N,
            )
        return out


@dataclass
class RunningWaveCurve:
    """The speeds of one hull, in the order asked for, and where the time went."""

    rows: list[RunningWave]
    flow_solves: int = 0
    # seconds summed over the host threads (they overlap, so the sum exceeds the wall time)
    seconds: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PoseGuide:
    """The running pose of a reference hull at one speed, to start and to step the iteration of a like hull.

    ``sinkage_m`` and ``trim_rad`` are the converged pose less the static pose. ``jacobian`` is the
    derivative of the re-balanced pose (waterplane height in metres, trim in radians) with
    respect to the pose the flow was solved at, at the converged pose; None leaves the plain
    iteration in place, started at the reference pose. Made by ``pose_guide``.
    """

    speed_mps: float
    sinkage_m: float
    trim_rad: float
    jacobian: tuple[tuple[float, float], tuple[float, float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "speed_mps": self.speed_mps, "sinkage_m": self.sinkage_m, "trim_rad": self.trim_rad,
            "jacobian": None if self.jacobian is None else [list(r) for r in self.jacobian],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PoseGuide":
        jac = raw.get("jacobian")
        return cls(
            speed_mps=float(raw["speed_mps"]), sinkage_m=float(raw["sinkage_m"]), trim_rad=float(raw["trim_rad"]),
            jacobian=None if jac is None else tuple(tuple(float(x) for x in r) for r in jac),  # type: ignore[arg-type]
        )


class _Devices:
    """The device threads of this process and how many of them may hold a solve at once."""

    def __init__(self) -> None:
        self.lock = threading.Condition()
        self.limit: int | None = None  # None: as many as there are streams
        self.busy = 0

    def streams(self, xp: Any) -> int:
        return 1 if xp is np else ps.gpu_streams()

    def run(self, xp: Any, fn: Any) -> Any:
        """``fn()`` on a device thread, repeated with fewer solves in flight if the card is full."""
        streams = self.streams(xp)
        while True:
            with self.lock:
                while self.busy >= (self.limit or streams):
                    self.lock.wait()
                self.busy += 1
                limit = self.limit or streams
            try:
                return self._submit(xp, fn, streams).result()
            except ValueError:
                raise  # the solver refused the hull: that is a result
            except Exception:  # noqa: BLE001 - CuPy, cuBLAS and cuSOLVER each report a full card their own way
                if xp is np or limit <= 1:
                    raise
                with self.lock:
                    # one solve fewer in flight from now on, and wait for the others to leave
                    self.limit = max(1, min(self.limit or streams, limit - 1))
                gc.collect()
                xp.get_default_memory_pool().free_all_blocks()
            finally:
                with self.lock:
                    self.busy -= 1
                    self.lock.notify_all()

    @staticmethod
    def _submit(xp: Any, fn: Any, streams: int) -> Future[Any]:
        if xp is np:
            f: Future[Any] = Future()
            try:
                f.set_result(fn())
            except BaseException as exc:  # noqa: BLE001 - handed to the caller through the future
                f.set_exception(exc)
            return f
        dev_id = int(xp.cuda.Device().id)

        def task() -> Any:  # pragma: no cover - GPU only
            with xp.cuda.Device(dev_id), xp.cuda.Stream.ptds as stream:
                try:
                    return fn()
                finally:
                    stream.synchronize()

        return ps._gpu_pool(streams).submit(task)


_DEVICES = _Devices()


def running_wave_drag(
    vertices: np.ndarray,
    faces: np.ndarray,
    speeds_mps: Any,
    cfg: ps.PanelConfig,
    *,
    volume_m3: float,
    vcg_m: float,
    lcg_m: float | None = None,
    rho: float = 1025.0,
    g: float = ps.G,
    backend: str = "numpy",
    max_iterations: int = 12,
    tol_m: float = 1e-6,
    readings: bool = True,
    close_ny: int = ps.CLOSE_BOX_NY,
    close_nz: int = ps.CLOSE_BOX_NZ,
    guide: Any = None,
    device_balance: bool = False,
    reuse_lu: bool = False,
) -> RunningWaveCurve:
    """Each speed free to sink and trim, and the wave drag read from the wave field of its last pose.

    Arguments are those of ``ps.solve_free``; ``cfg`` needs ``wave_field=True`` (or a long enough
    ``downstream``) when ``readings`` are wanted, as ``ps.wave_drag`` does. A speed whose pose
    does not converge in ``max_iterations`` is returned with ``result.pose_converged`` False and
    the readings of the last pose solved, as ``ps.solve_free`` returns it. If the solver refuses
    the hull at a pose, the error of the first such speed is raised.

    ``guide`` (off by default): one ``PoseGuide`` for each speed, from ``pose_guide`` of a
    reference hull. Each speed's iteration then starts at the reference hull's sinkage and trim
    and, where the guide has a derivative, steps by Newton's method (``ps._PoseIteration``). The
    test for convergence is unchanged, so the result agrees with the unguided one within what
    ``tol_m`` allows, not to the last bit, and takes fewer flow solves. A guided speed also
    re-balances with the chord form of ``ps._FreeHull.rebalance``. If the guided path reaches a pose
    the solver refuses, that speed starts again from the static pose without the guide (so it
    gives the unguided result) and ``seconds["guide_restarts"]`` counts it.

    ``device_balance`` (off by default; CuPy only): the hydrostatic balance of every pose step on
    the GPU instead of the host (``ps._FreeHull`` with ``device``). It takes most of the host time
    of a pose step. The device sums in another order, so the poses agree with the host balance
    within ``tol_m``, not to the last bit.

    ``reuse_lu`` (off by default; CuPy only): each speed keeps the LU factors of the matrix of an
    earlier pose and solves the next poses by iterative refinement on them
    (``ps._reused_lu_solve``), factorising afresh only when the refinement stalls. The solutions
    are those of each pose's matrix to single-precision rounding, not the bits of a fresh solve.
    ``seconds`` then also counts ``lu_fresh`` and ``lu_refined`` solves.
    """
    xp = ps.get_backend(backend)
    speeds = [float(u) for u in np.atleast_1d(np.asarray(speeds_mps, dtype=float))]
    guides: list[PoseGuide | None] = [None] * len(speeds)
    if guide is not None:
        guides = list(guide)
        if len(guides) != len(speeds) or any(
            abs(gd.speed_mps - u) > 1e-9 * max(abs(u), 1.0) for gd, u in zip(guides, speeds)
        ):
            raise ValueError("the pose guide is not for these speeds")
    t_all = time.perf_counter()
    device = xp if device_balance and xp is not np else None
    hull = ps._FreeHull(vertices, faces, volume_m3=volume_m3, vcg_m=vcg_m, lcg_m=lcg_m, rho=rho, g=g, device=device)
    seconds = {"static": time.perf_counter() - t_all, "grid": 0.0, "flow": 0.0, "balance": 0.0, "readings": 0.0}
    clock = threading.Lock()
    solves = [0]

    def add(name: str, t0: float) -> float:
        now = time.perf_counter()
        with clock:
            seconds[name] += now - t0
        return now

    lu_counts = {"lu_fresh": 0, "lu_refined": 0}
    restarts = [0]

    def one_speed(u: float, gd: PoseGuide | None) -> RunningWave:
        lu_store: dict[str, Any] | None = {} if reuse_lu and xp is not np else None
        if gd is None:
            run = ps._PoseIteration(hull, max_iterations, tol_m)
            res, keep = iterate(u, run, lu_store)
        else:
            run = ps._PoseIteration(
                hull, max_iterations, tol_m, start=(gd.sinkage_m, gd.trim_rad), jacobian=gd.jacobian, chord=True
            )
            try:
                res, keep = iterate(u, run, lu_store)
            except ValueError:
                # the guided path reached a pose the solver refuses (a ragged section, say) that
                # the plain path from the static pose may never visit: take that path instead
                with clock:
                    restarts[0] += 1
                if lu_store is not None:
                    lu_store.clear()
                run = ps._PoseIteration(hull, max_iterations, tol_m)
                res, keep = iterate(u, run, lu_store)
        if lu_store is not None:
            with clock:
                lu_counts["lu_fresh"] += lu_store.get("fresh", 0)
                lu_counts["lu_refined"] += lu_store.get("refined", 0)
            lu_store.clear()  # the factors: 150 MiB at 60 stations
        drag = None
        if readings:
            t0 = time.perf_counter()
            sig, eta = keep["by_speed"][u]
            case = ps.WaveField(
                cfg=cfg, rho=rho, g=g, backend=backend, results=[res], grid=keep["grid"], sig_b=keep["sig_b"],
                sig=[sig], eta=[eta],
            )
            drag = _DEVICES.run(xp, lambda: ps.wave_drag(case, close_ny=close_ny, close_nz=close_nz)[0])
            add("readings", t0)
        return RunningWave(speed_mps=u, result=res, drag=drag)

    def iterate(u: float, run: ps._PoseIteration, lu_store: dict[str, Any] | None) -> tuple[ps.PanelResult, dict[str, Any]]:
        """Flow solve and re-balance until the pose iteration ends; its last result and kept solution."""
        while True:
            t0 = time.perf_counter()
            h, trim = float(run.pose[0]), float(run.pose[1])
            grid = ps._build_grid(hull.triangles(run.pose), cfg)
            t0 = add("grid", t0)
            keep: dict[str, Any] = {}
            res = _DEVICES.run(
                xp,
                lambda: ps.solve_fixed(
                    None, u, cfg, rho=rho, g=g, backend=backend, h=h, trim=trim, _keep=keep, _grid=grid,  # type: ignore[arg-type]
                    _lu=lu_store,
                )[0],
            )
            with clock:
                solves[0] += 1
            t0 = add("flow", t0)
            done = run.step(res)
            add("balance", t0)
            if done:
                return run.finish(), keep

    with ThreadPoolExecutor(max_workers=max(1, len(speeds)), thread_name_prefix="panel-pose") as pool:
        futures = [pool.submit(one_speed, u, gd) for u, gd in zip(speeds, guides)]
        rows = []
        first: BaseException | None = None
        for f in futures:  # in speed order: the error raised is that of the first speed that failed
            try:
                rows.append(f.result())
            except Exception as exc:  # noqa: BLE001 - re-raised below, once every thread has ended
                first = first or exc
    if first is not None:
        raise first
    seconds["wall"] = time.perf_counter() - t_all
    if guide is not None:
        seconds["guide_restarts"] = float(restarts[0])
    if reuse_lu and xp is not np:
        seconds.update({k: float(v) for k, v in lu_counts.items()})
    return RunningWaveCurve(rows=rows, flow_solves=solves[0], seconds=seconds)


def pose_guide(
    vertices: np.ndarray,
    faces: np.ndarray,
    speeds_mps: Any,
    cfg: ps.PanelConfig,
    *,
    volume_m3: float,
    vcg_m: float,
    lcg_m: float | None = None,
    rho: float = 1025.0,
    g: float = ps.G,
    backend: str = "numpy",
    max_iterations: int = 12,
    tol_m: float = 1e-6,
    jacobian: bool = True,
    steps: tuple[float, float] = (2e-4, 2e-4),
    polish_tol_m: float = 1e-7,
) -> list[PoseGuide]:
    """The running pose of a reference hull at each speed and the derivative that steps a like hull to its own.

    The pose is found by the plain iteration (``running_wave_drag`` without readings). The
    derivative is a central difference: the flow is solved at the converged pose moved by
    ``steps`` (metres of waterplane height, radians of trim) either way, and the hull re-balanced
    under each result; that is four more flow solves a speed. The pose is then iterated with
    that derivative to ``polish_tol_m``, and kept where that converges (in single precision the
    re-balanced pose carries noise of about 1e-8 m, so a much smaller tolerance is not reached).
    A speed whose plain iteration does not converge is an error: a guide must be a converged pose.
    """
    xp = ps.get_backend(backend)
    kw: dict[str, Any] = dict(volume_m3=volume_m3, vcg_m=vcg_m, lcg_m=lcg_m, rho=rho, g=g, backend=backend)
    cold = running_wave_drag(
        vertices, faces, speeds_mps, cfg, max_iterations=max_iterations, tol_m=tol_m, readings=False, **kw
    )
    for row in cold.rows:
        if not row.result.pose_converged:
            raise RuntimeError(f"the reference pose did not converge at {row.speed_mps / ps.KN:g} kn")
    plain = [
        PoseGuide(row.speed_mps, float(row.result.sinkage_m), float(row.result.trim_change_rad))  # type: ignore[arg-type]
        for row in cold.rows
    ]
    if not jacobian:
        return plain
    hull = ps._FreeHull(vertices, faces, volume_m3=volume_m3, vcg_m=vcg_m, lcg_m=lcg_m, rho=rho, g=g)

    def rebalanced(u: float, pose: np.ndarray) -> np.ndarray:
        h, trim = float(pose[0]), float(pose[1])
        grid = ps._build_grid(hull.triangles(pose), cfg)
        res = _DEVICES.run(
            xp,
            lambda: ps.solve_fixed(None, u, cfg, rho=rho, g=g, backend=backend, h=h, trim=trim, _grid=grid)[0],  # type: ignore[arg-type]
        )
        return hull.rebalance(pose, res.fz_dyn_N, res.my_dyn_Nm, res.rw_N)

    def derivative(gd: PoseGuide) -> PoseGuide:
        pose = hull.pose_static + np.array([gd.sinkage_m, gd.trim_rad])
        jac = np.empty((2, 2))
        for k in range(2):
            dp = np.zeros(2)
            dp[k] = steps[k]
            jac[:, k] = (rebalanced(gd.speed_mps, pose + dp) - rebalanced(gd.speed_mps, pose - dp)) / (2.0 * steps[k])
        return PoseGuide(gd.speed_mps, gd.sinkage_m, gd.trim_rad, tuple(tuple(float(x) for x in r) for r in jac))  # type: ignore[arg-type]

    with ThreadPoolExecutor(max_workers=max(1, len(plain)), thread_name_prefix="panel-guide") as pool:
        rough = list(pool.map(derivative, plain))
    polished = running_wave_drag(
        vertices, faces, speeds_mps, cfg, max_iterations=max_iterations, tol_m=polish_tol_m, readings=False,
        guide=rough, **kw,
    )
    out = []
    for gd, row in zip(rough, polished.rows):
        if row.result.pose_converged:
            gd = PoseGuide(gd.speed_mps, float(row.result.sinkage_m), float(row.result.trim_change_rad), gd.jacobian)  # type: ignore[arg-type]
        out.append(gd)
    return out
