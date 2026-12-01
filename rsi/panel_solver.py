"""Steady free-surface potential flow about a hull: a Rankine-source panel solver.

What it computes
----------------
Wave resistance, dynamic sinkage and trim of a hull moving at constant speed in calm, deep water,
from a triangle mesh of the hull. It is independent of Michell's thin-ship assumption
(``rsi.evaluator._michell_fast_curve``): the hull boundary condition is applied on the real hull
surface, and the hull changes the flow the waves ride on. It is deterministic: the same mesh and
settings give the same number, so the difference between two near-identical hulls carries no
run-to-run noise. Its discretisation error is studied in ``docs/panel-solver/README.md``.

Method
------
* Constant-strength Rankine source panels (flat quadrilaterals, Hess and Smith) on the wetted hull
  below the still waterplane and above a patch of that waterplane around the hull. Half model
  with an image in the centreplane y = 0.
* The hull is re-panelled from the triangle mesh: transverse sections are cut at stations between
  the waterline ends and divided into panels of equal girth. The stations are gathered towards
  the two ends (``end_cluster``), where a hull with a steep stem changes fastest. The
  free-surface grid uses the same stations, follows the waterline and continues ahead and astern.
* Linearisation (``linearisation="dawson"``, the default): Dawson's double-body linearisation.
  The flow with a rigid lid on z = 0 (double-body flow, potential Phi) is solved first. The
  wave part phi' is then solved with the free-surface condition linearised about that flow and
  applied on z = 0::

      D(D phi') + [D(q^2) / (2 q^2)] D phi' + g dphi'/dz = -1/2 D(q^2),
      D = grad(Phi) . grad (in the plane z = 0),  q^2 = |grad Phi|^2,

  which is Dawson's condition ``(Phi_l^2 phi_l)_l + g phi_z = 2 Phi_l^2 Phi_ll`` written for the
  perturbation in Cartesian form. ``linearisation="kelvin"`` replaces the double-body flow by the
  uniform stream in the condition (Neumann-Kelvin: ``U^2 phi_xx + g phi_z = 0``); it is the
  panel-method counterpart of Michell's theory with the exact hull condition.
* Radiation condition: the outer derivative ``D`` uses Dawson's four-point upstream difference
  along the grid lines, and its value is zero at the upstream edge. No waves travel upstream.
* Free-surface panels are raised above z = 0 by ``fs_raise`` panel lengths and the collocation
  points, on z = 0, lie ``fs_shift`` panel lengths upstream of the panel centres (Raven's and
  Jensen's arrangement). With panels in the plane and collocation under their centres a
  point-to-point oscillation of the source density is almost free: it reached the upstream edge
  and changed the resistance by up to a tenth with the parity of the column count.
* Wave elevation: ``eta = (U^2 - q^2 - 2 D phi') / (2 g)``.
* Wave resistance ``rw_N``: Bernoulli pressure (all quadratic terms kept) integrated over the
  hull below z = 0, less the same integral for the double-body flow (zero in exact arithmetic,
  so this removes a discretisation error). This is Dawson's practice. Reported beside it:
  - ``rw_waterline_N``, the term ``rho g sum(eta^2 dy)`` for the strip between z = 0 and the
    wave surface. Hull pressure plus this term is what the momentum balance of the linear
    problem gives; it is of higher order for a thin hull and is not included in ``rw_N``.
  - ``rw_farfield_N`` (``farfield=True``), the momentum flux through a transverse plane behind
    the hull, a plane ahead of it and a longitudinal plane beside it, from the velocities and
    wave elevation there. It needs a free surface reaching well behind the hull and loses the
    short diverging waves the grid cannot carry. Its error also depends on the chosen control
    planes and quadrature.
* Sinkage and trim: the hull pose is iterated until weight, buoyancy and the dynamic vertical
  force balance, and their moments about the centre of gravity balance, at fixed displacement
  and longitudinal centre of gravity. The hull is re-panelled at each pose. The towing force is
  taken to act through the centre of gravity.

Lateral low-pass term (``lowpass``, off by default)
---------------------------------------------------
The shortest lateral wave the free-surface rows can hold alternates in sign from one row to the
next. The grid cannot tell the wave of that length leaving to port from the one leaving to
starboard, so it holds both as one standing saw-tooth that cannot leave sideways. It runs aft
beside the hull, its pressure acts on the hull, and the hull pressure integral swings each time
a change of grid fits one more of these waves between bow and stern. On a flared, beamy hull
this made the wave resistance, and the difference between two near-identical hulls, oscillate
with the station count. ``lowpass > 0`` adds one term to the free-surface condition::

    D(D phi') + mu S[D phi'] + c D phi' + g dphi'/dz = rhs,   mu = lowpass / waterline length,

where ``S`` (``_lateral_lowpass``) is the difference of order ``lowpass_order`` across the rows,
scaled so that ``S`` is 1 for a row-to-row saw-tooth and ``sin(pi / m)^lowpass_order`` for a
wave with ``m`` rows to its lateral wavelength. The saw-tooth then decays along the track like
``exp(-mu x / 2)``; a resolved wave is damped ``sin(pi / m)^lowpass_order`` times as fast. The
matrix keeps its size and the solve its cost. ``LOWPASS_RATE`` is the tested strength. The term
removes the waves the rows cannot carry sideways. It also takes the steepest diverging waves
the grid held, those with fewer than about eight rows to a lateral wavelength, so wave
resistance read from the wave field falls by a few percent; the waves within 60 degrees of the
track change by under 1 %. The measurements are in ``docs/panel-solver/README.md``.

Wave resistance read from the wave field (``solve_wave_field``, ``wave_drag``)
---------------------------------------------------------------------------
``solve_wave_field`` is ``solve_fixed`` that keeps the solution. Three readings then give the
wave resistance from the waves the solution carries, without the hull pressure integral:

* ``momentum_box(case)``: the momentum flux through the wide box of control planes of the
  configuration. It is the control-surface estimate above (``rw_farfield_N``), evaluated after
  the solve.
* ``close_box(case)``: the same flux through a box drawn close to the hull.
* ``wave_cut(case)``: transverse cuts of the wave elevation behind the stern, fitted to the
  free waves of the linear dispersion relation; elevation only, split by wave direction.

``wave_drag`` returns the three, their mean and an error estimate from their spread and, when
a second station count is supplied, from the change between the two grids. The readings need
the free surface to reach 1.0 waterline length behind the stern (``wave_field=True``).

What is linearised or left out
------------------------------
* The free-surface condition is linear and is applied on the still waterplane z = 0, not on the
  wave surface. Hull panels stop at z = 0: the change of wetted surface under the wave profile
  enters only through the separately reported waterline term. No breaking, no spray.
* The pose is not linearised: sinkage and trim move the real hull, which is re-panelled.
* Potential flow: no friction, no boundary layer, no separation at the stern. Friction is taken
  from the existing ITTC-57 model (``rsi.evaluator.local_friction_ratio``) by the callers.
* Deep, unbounded water. Waterline ends must be pointed (no immersed transom) and the immersed
  hull must not reach beyond the waterline ends (no bulb). Each immersed half section must be one
  curve from the centreline to the waterline. A hull outside these limits is rejected.

Frames and signs
----------------
Body frame as in ``cad/hydro.py``: x along the hull with the bow at -x, y to starboard, z up.
The water frame has z = 0 on the still waterplane; the stream runs towards +x. ``h`` is the
height of the waterplane above the body origin and ``trim`` (radians) is positive bow up.
Sinkage is positive when the hull goes down.

Backends
--------
The dense assembly and solve are written against the array interface shared by numpy and CuPy
(``backend="numpy"`` or ``"cupy"``; CuPy is the optional ``gpu`` extra). Geometry and equilibrium
run on the host. The numpy assembly runs its chunks on ``KAYAK109_PANEL_THREADS`` threads
(default ``OMP_NUM_THREADS``, else 4). Memory is about 80 N^2 bytes for N panels.

On CuPy the speeds of one pose are solved ``KAYAK109_PANEL_GPU_STREAMS`` at a time (default 4),
each in a thread on that thread's default CUDA stream. A dense solve of a few thousand unknowns
is a long chain of small GPU steps that leaves most of the card idle, so several of them
overlap. Each speed does the same arithmetic on the same numbers, and the results are the same
to the last bit as with one speed after another (``KAYAK109_PANEL_GPU_STREAMS=1``). Each speed
in flight holds about three more N x N matrices, and each thread about 75 MiB for its cuBLAS
and cuSOLVER handles; if that attempt fails (no room on the card) the threads are ended and the
speeds are solved one after another. Streams made with ``cupy.cuda.Stream()`` are not used: cuSOLVER's
LU was seen to round differently on some of them (CuPy 14.2, cuSOLVER 11.7).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as _wait_all
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
import gc
import math
import os
import queue
import threading
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq

G = 9.80665
KN = 0.514444
FOUR_PI = 4.0 * math.pi
WAVE_FIELD_DOWNSTREAM = 1.0  # free surface behind the stern that ``wave_field`` asks for, waterline lengths
LOWPASS_RATE = 25.0  # tested strength of the lateral low-pass term, per waterline length (PanelConfig.lowpass)

__all__ = [
    "PanelConfig",
    "PanelResult",
    "PanelSet",
    "WaveDrag",
    "WaveField",
    "close_box",
    "get_backend",
    "hydrostatics",
    "immersed_triangles",
    "make_panels",
    "momentum_box",
    "solve_fixed",
    "solve_free",
    "solve_wave_field",
    "static_pose",
    "velocity_influence",
    "wave_cut",
    "wave_drag",
    "wigley_mesh",
]


# --------------------------------------------------------------------------------------------
# configuration and results
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelConfig:
    """Discretisation of one solve. Lengths are in waterline lengths unless stated."""

    nx_hull: int = 50  # panels along the waterline; the free surface uses the same stations
    end_cluster: float = 0.8  # 0: equal stations; towards 1: stations gathered at the two ends
    end_growth: float = 1.15  # growth of the column length ahead of and behind a clustered hull
    nz_hull: int = 8  # panels along the girth of each half section
    ny_fs: int = 30  # free-surface panel rows on one side
    upstream: float = 0.5  # free surface ahead of the bow
    downstream: float = 0.5  # free surface behind the stern (1.0 or more with farfield)
    half_width: float = 0.6  # free surface from the centreplane outwards
    first_row: float = 0.75  # width of the row next to the hull, in station spacings
    fs_raise: float = 0.8  # height of the free-surface panels above z = 0, in station spacings
    fs_shift: float = 0.5  # collocation points upstream of the panel centres, in station spacings
    linearisation: str = "dawson"  # or "kelvin"
    waterline_eta: str = "row0"  # elevation used in the waterline term: "row0" or "extrapolated"
    farfield: bool = False  # also compute the control-surface estimate
    ff_behind_stern: float = 0.5  # transverse control plane, behind the stern
    ff_ahead_bow: float = 0.3  # transverse control plane, ahead of the bow
    ff_side: float = 0.75  # longitudinal control plane, fraction of half_width
    ff_ny: int = 64
    ff_nz: int = 20
    ff_depth_wavelengths: float = 2.0
    pair_budget: int = 250_000  # point-panel pairs per assembly chunk (memory control)
    precision: str = "double"  # "single" halves the memory of the dense work; see the document
    # Lateral low-pass term in the free-surface condition. 0 (the default): off, the condition is
    # exactly the one above. Otherwise the decay rate, per waterline length, that the term gives
    # a wave alternating in sign from one free-surface row to the next (LOWPASS_RATE is the
    # tested value). See "Lateral low-pass term" in the module docstring.
    lowpass: float = 0.0
    lowpass_order: int = 6  # the term's difference across the rows: sixth (tested), or another even order
    # Free surface long enough behind the stern for the wave-field readings (momentum_box,
    # wave_cut, wave_drag). False (the default): ``downstream`` as given. True: at least
    # WAVE_FIELD_DOWNSTREAM waterline lengths.
    wave_field: bool = False

    @property
    def downstream_extent(self) -> float:
        """Free surface behind the stern: ``downstream``, or at least 1.0 with ``wave_field``."""
        return max(self.downstream, WAVE_FIELD_DOWNSTREAM) if self.wave_field else self.downstream

    def n_panels(self) -> tuple[int, int]:
        """(hull panels, free-surface panels) for this configuration."""
        frac = _station_fractions(self.nx_hull, self.end_cluster)
        n_up = len(_outer_columns(frac[1] - frac[0], 1.0 / self.nx_hull, self.upstream, self.end_growth))
        n_dn = len(
            _outer_columns(frac[-1] - frac[-2], 1.0 / self.nx_hull, self.downstream_extent, self.end_growth)
        )
        return self.nx_hull * self.nz_hull, (n_up + self.nx_hull + n_dn) * self.ny_fs

    @classmethod
    def for_froude(cls, fn: float, panels_per_wavelength: float = 30.0, **kw: Any) -> "PanelConfig":
        """Station spacing fine enough for ``panels_per_wavelength`` along the transverse wave."""
        lam = 2.0 * math.pi * fn * fn
        nx = max(40, int(math.ceil(panels_per_wavelength / lam / 4.0)) * 4)
        return cls(**{"nx_hull": nx, "ny_fs": round(0.6 * nx), **kw})


@dataclass
class PanelResult:
    """One speed at one pose. Forces in newtons for the whole hull (both sides)."""

    speed_mps: float
    froude: float
    lwl_m: float
    wetted_area_m2: float  # panelled wetted surface below z = 0, both sides
    rw_N: float  # wave resistance: hull pressure below z = 0, double-body zero removed
    rw_waterline_N: float  # waterline term, reported apart (see the module docstring)
    rw_doublebody_zero_N: float  # the discretisation error that was removed
    rw_pressure_linear_N: float  # as rw_N with the pressure linearised about the base flow
    rw_farfield_N: float | None  # control-surface estimate
    farfield_parts_N: dict[str, float] | None
    fz_dyn_N: float  # dynamic vertical force, positive up
    my_dyn_Nm: float  # dynamic moment about the water-frame origin, positive bow up
    cw: float  # rw_N / (0.5 rho U^2 wetted_area)
    h_m: float
    trim_rad: float
    sinkage_m: float | None = None
    trim_change_rad: float | None = None
    pose_iterations: int | None = None
    pose_converged: bool | None = None
    n_hull: int = 0
    n_fs: int = 0
    assembly_s: float = 0.0
    solve_s: float = 0.0  # one speed: matrix, solve and pressures, until they are on the host
    farfield_s: float = 0.0
    backend: str = "numpy"
    wave_profile: dict[str, list[float]] | None = field(default=None, repr=False)

    def to_dict(self, *, profile: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not profile:
            d.pop("wave_profile")
        return d


# --------------------------------------------------------------------------------------------
# backend
# --------------------------------------------------------------------------------------------


def get_backend(name: str = "numpy") -> Any:
    """Array module for the dense work: numpy, or CuPy when it is installed."""
    if name == "numpy":
        return np
    if name == "cupy":
        try:
            import cupy  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise RuntimeError("backend 'cupy' requested but CuPy is not installed") from exc
        return cupy
    raise ValueError(f"unknown backend {name!r}; use 'numpy' or 'cupy'")


def host_threads() -> int:
    """Threads for the numpy assembly: ``KAYAK109_PANEL_THREADS``, else ``OMP_NUM_THREADS``, else 4."""
    for name in ("KAYAK109_PANEL_THREADS", "OMP_NUM_THREADS"):
        val = os.environ.get(name, "")
        if val.isdigit() and int(val) > 0:
            return int(val)
    return 4


def _host(a: Any) -> np.ndarray:
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _sync(xp: Any) -> None:
    if xp is not np:  # pragma: no cover - GPU only
        xp.cuda.get_current_stream().synchronize()


def gpu_streams() -> int:
    """Speeds solved at the same time on a GPU: ``KAYAK109_PANEL_GPU_STREAMS``, else 4."""
    val = os.environ.get("KAYAK109_PANEL_GPU_STREAMS", "").strip()
    if not val:
        return 4
    if not val.isdigit() or int(val) < 1:
        raise ValueError(f"KAYAK109_PANEL_GPU_STREAMS must be an integer >= 1, got {val!r}")
    return int(val)


_GPU_POOL: tuple[int, int, ThreadPoolExecutor] | None = None  # (process id, threads, pool)
_GPU_POOL_LOCK = threading.Lock()


def _gpu_pool(threads: int) -> ThreadPoolExecutor:  # pragma: no cover - GPU only
    """Threads kept for the life of the process: CuPy makes its solver handles once per thread."""
    global _GPU_POOL
    with _GPU_POOL_LOCK:
        if _GPU_POOL is None or _GPU_POOL[:2] != (os.getpid(), threads):
            # after a fork the parent's threads do not exist here: start new ones
            if _GPU_POOL is not None and _GPU_POOL[0] == os.getpid():
                _GPU_POOL[2].shutdown(wait=True)
            pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="panel-gpu")
            _GPU_POOL = (os.getpid(), threads, pool)
        return _GPU_POOL[2]


def _gpu_pool_close() -> None:  # pragma: no cover - GPU only
    """End the threads. Their cuBLAS and cuSOLVER handles go with them (about 75 MiB a thread)."""
    global _GPU_POOL
    with _GPU_POOL_LOCK:
        if _GPU_POOL is not None and _GPU_POOL[0] == os.getpid():
            _GPU_POOL[2].shutdown(wait=True)
        _GPU_POOL = None


def _map_on_streams(  # pragma: no cover - GPU only
    xp: Any, fn: Any, items: list[Any], a_mat: Any, threads: int
) -> list[Any]:
    """``[fn(item, matrix) for item in items]`` with ``threads`` calls in flight.

    Each call runs in a thread on that thread's default stream (``cupy.cuda.Stream.ptds``) and
    gets a private copy of ``a_mat`` to overwrite. The arrays ``fn`` reads were made on the
    caller's stream, which is drained first; each call drains its own stream before it hands its
    matrix to the next one. CuPy keeps a separate free list of GPU memory for each thread's
    default stream, so a block one call frees is not given to another while it is still in use.
    The current device is per thread in CuPy, so it is passed on.
    """
    dev_id = int(xp.cuda.Device().id)
    spare: queue.SimpleQueue[Any] = queue.SimpleQueue()
    spare.put(a_mat)
    for _ in range(min(threads, len(items)) - 1):
        spare.put(a_mat.copy())
    _sync(xp)

    def task(item: Any) -> Any:
        with xp.cuda.Device(dev_id), xp.cuda.Stream.ptds as stream:
            a = spare.get()
            try:
                return fn(item, a)
            finally:
                stream.synchronize()
                spare.put(a)

    futures = [_gpu_pool(threads).submit(task, item) for item in items]
    _wait_all(futures)  # no call is left running on these arrays when one of them fails
    return [f.result() for f in futures]


# --------------------------------------------------------------------------------------------
# panels and their influence
# --------------------------------------------------------------------------------------------


@dataclass
class PanelSet:
    """Flat quadrilateral source panels. Corners run anticlockwise seen from the normal's side."""

    corners: np.ndarray  # (n, 4, 3), projected on each panel's mean plane
    centre: np.ndarray  # (n, 3) area centroid: the collocation point
    normal: np.ndarray  # (n, 3) unit normal, into the fluid
    area: np.ndarray  # (n,)

    @property
    def n(self) -> int:
        return int(len(self.area))


def make_panels(corners: np.ndarray) -> PanelSet:
    """Hess-Smith flat panels from corner quadruples; a triangle is a quad with a repeated corner.

    The normal is the cross product of the diagonals, so the corner order fixes its side.
    """
    c = np.asarray(corners, dtype=float)
    d1 = c[:, 2] - c[:, 0]
    d2 = c[:, 3] - c[:, 1]
    nvec = np.cross(d1, d2)
    nn = np.linalg.norm(nvec, axis=1)
    if not np.all(nn > 0.0):
        raise ValueError("degenerate panel (zero area)")
    normal = nvec / nn[:, None]
    mean = c.mean(axis=1)
    off = np.einsum("nkc,nc->nk", c - mean[:, None, :], normal)
    flat = c - off[:, :, None] * normal[:, None, :]
    # area centroid from the two triangles (0,1,2) and (0,2,3)
    t1 = 0.5 * np.einsum("nc,nc->n", np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]), normal)
    t2 = 0.5 * np.einsum("nc,nc->n", np.cross(flat[:, 2] - flat[:, 0], flat[:, 3] - flat[:, 0]), normal)
    area = t1 + t2
    if not np.all(area > 0.0):
        raise ValueError("panel with non-positive area (folded quadrilateral)")
    g1 = (flat[:, 0] + flat[:, 1] + flat[:, 2]) / 3.0
    g2 = (flat[:, 0] + flat[:, 2] + flat[:, 3]) / 3.0
    centre = (t1[:, None] * g1 + t2[:, None] * g2) / area[:, None]
    return PanelSet(corners=flat, centre=centre, normal=normal, area=area)


def _panel_edges(xp: Any, pan: PanelSet, dtype: Any) -> tuple[Any, Any, Any, Any]:
    # edge lengths and directions in double precision, then cast
    edge = np.roll(pan.corners, -1, axis=1) - pan.corners
    dh = np.sqrt((edge * edge).sum(-1))
    th = edge / np.maximum(dh, 1e-300)[:, :, None]
    c = xp.asarray(pan.corners, dtype=dtype)
    nrm = xp.asarray(pan.normal, dtype=dtype)
    d = xp.asarray(dh, dtype=dtype)
    t = xp.asarray(th, dtype=dtype)
    nu = xp.cross(t, nrm[:, None, :])  # in-plane, outwards across the edge
    return c, nrm, d, nu


# One float32 point-panel pair per thread: the four edge logarithms, the solid angle and their
# combination into the velocity, with the arithmetic of the CuPy operations in _influence_block
# below, operation for operation. Implicit FMA is off so that every product and sum rounds as
# CuPy's separate array operations do. The sum over the four edges is CuPy's einsum, a batched
# matrix product in cuBLAS, which adds the four products in one of two orders depending on the
# shape of the arrays (``order``; see _edge_sum_order). tests/test_panel_solver_gpu.py compares
# this kernel with the CuPy operations bit for bit.
# ``sign`` mirrors the point and the velocity (the images in y = 0 and z = 0); ``add`` adds the
# velocity to what ``out`` holds, which is how the caller sums a panel and its image.
_GPU_INFLUENCE_SOURCE = r"""
__device__ float dot3(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__device__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
__device__ float solid_angle(float3 a, float3 b, float3 c, float ra, float rb, float rc) {
    float numerator = dot3(a, cross3(b,c));
    float denominator = ra*rb*rc + dot3(a,b)*rc + dot3(a,c)*rb + dot3(b,c)*ra;
    return atan2f(numerator, denominator);
}
extern "C" __global__ void influence(const float3* points, const float3* corners,
        const float* lengths, const float* nu, const float* normals,
        int npoints, int npanels, int coplanar, int order, float scale,
        float sx, float sy, float sz, int add, float* out) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (size_t)npoints * npanels) return;
    size_t j = index % npanels;
    float3 p = points[index / npanels];
    p = make_float3(p.x*sx, p.y*sy, p.z*sz);
    float3 v[4];
    float r[4];
    float lg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float3 c = corners[4*j + k];
        v[k] = make_float3(c.x-p.x, c.y-p.y, c.z-p.z);
        r[k] = sqrtf(dot3(v[k], v[k]));
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float s = r[k] + r[(k+1)%4];
        float d = lengths[4*j+k];
        lg[k] = logf((s+d)/fmaxf(s-d, 1.1754943508222875e-38f));
    }
    float omega = 0.0f;
    if (!coplanar) {
        omega = 2*(solid_angle(v[0],v[1],v[2],r[0],r[1],r[2]) +
                   solid_angle(v[0],v[2],v[3],r[0],r[2],r[3]));
    }
    const float* e = nu + 12*j;
    const float sgn[3] = {sx, sy, sz};
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float w;
        if (order) {
            w = fmaf(lg[1], e[3+c], lg[0]*e[c]) + fmaf(lg[3], e[9+c], lg[2]*e[6+c]);
        } else {
            w = lg[0]*e[c];
            w = w + lg[1]*e[3+c];
            w = w + lg[2]*e[6+c];
            w = w + lg[3]*e[9+c];
        }
        if (!coplanar) w = w - omega*normals[3*j+c];
        w = w*scale;
        if (add) out[index*3+c] = out[index*3+c] + w*sgn[c];
        else out[index*3+c] = w*sgn[c];
    }
}
"""


@lru_cache(maxsize=1)
def _gpu_edge_kernel(xp: Any) -> Any:
    return xp.RawKernel(_GPU_INFLUENCE_SOURCE, "influence", options=("--fmad=false",))


_EDGE_SUM_ORDER: dict[tuple[int, int], int] = {}  # (panels, points of a chunk) -> 0, 1 or -1
_EDGE_SUM_PROBE = "float32 a0, float32 a1, float32 a2, float32 a3, float32 b0, float32 b1, float32 b2, float32 b3"


def _edge_sum_order(xp: Any, n: int, m: int) -> int:  # pragma: no cover - GPU only
    """How CuPy's einsum adds the four edge products for ``m`` points and ``n`` panels.

    0: one product after another, ``((p0 + p1) + p2) + p3``. 1: two fused pairs,
    ``fma(l1, n1, l0 * n0) + fma(l3, n3, l2 * n2)``. -1: neither, and the caller keeps the
    einsum. cuBLAS picks by the shape (on CUDA 12.9: the pairs from 360 panels up whatever the
    number of points, the plain sum for few panels and few points), so the question is put to
    the einsum itself, once for each shape, on random numbers of that shape. The influence
    kernel can then repeat CuPy's bits on any card and library version, or step aside.
    """
    key = (n, m)
    known = _EDGE_SUM_ORDER.get(key)
    if known is not None:
        return known
    rng = np.random.default_rng(n * 1_000_003 + m)
    lg = xp.asarray(rng.standard_normal((m, n, 4)), dtype=np.float32)
    nu = xp.asarray(rng.standard_normal((n, 4, 3)), dtype=np.float32)
    ref = xp.einsum("mnk,nkc->mnc", lg, nu)
    args = [lg[:, :, k, None] for k in range(4)] + [nu[None, :, k, :] for k in range(4)]
    plain = xp.ElementwiseKernel(
        _EDGE_SUM_PROBE, "float32 o", "float r = a0*b0; r = r + a1*b1; r = r + a2*b2; o = r + a3*b3;",
        "panel_edge_sum_plain", options=("--fmad=false",),
    )
    pairs = xp.ElementwiseKernel(
        _EDGE_SUM_PROBE, "float32 o", "float r = fmaf(a1, b1, a0*b0); float q = fmaf(a3, b3, a2*b2); o = r + q;",
        "panel_edge_sum_pairs", options=("--fmad=false",),
    )
    is_plain = not bool((plain(*args).view(np.uint32) != ref.view(np.uint32)).any())
    is_pairs = not bool((pairs(*args).view(np.uint32) != ref.view(np.uint32)).any())
    order = 1 if is_pairs and not is_plain else (0 if is_plain and not is_pairs else -1)
    _EDGE_SUM_ORDER[key] = order
    return order


def _influence_block(
    xp: Any,
    pts: Any,
    pan: PanelSet,
    *,
    coplanar: bool = False,
    pair_budget: int = 250_000,
    dtype: Any = np.float64,
    sign: tuple[float, float, float] | None = None,
    add_to: Any = None,
) -> Any:
    """Velocity at ``pts`` (m, 3) induced by unit source density on each panel: (m, n, 3).

    The potential of a panel is ``-1/(4 pi) int dS / r``. In the panel's plane the velocity is
    ``1/(4 pi) sum_k nu_k ln[(r_k + r_k+1 + d_k) / (r_k + r_k+1 - d_k)]`` over the edges, and along
    the normal it is the solid angle the panel subtends, over 4 pi, signed by the side.
    ``coplanar`` skips the solid angle for points in the plane of every panel and outside them.

    ``sign`` (three of +1 or -1) gives the influence of the panels' image: the points are
    mirrored, and so is the velocity returned. ``add_to`` is an (m, n, 3) array the result is
    added to and which is returned, in place of a new array. On a GPU in single precision both
    are done in the one kernel that computes the influence; elsewhere by the array operations
    they stand for, with the same result.
    """
    n = pan.n
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("influence points must have shape (m, 3)")
    if pan.corners.shape != (n, 4, 3) or pan.normal.shape != (n, 3):
        raise ValueError("each panel needs four 3D corners and one 3D normal")
    m = int(pts.shape[0])
    c, nrm, d, nu = _panel_edges(xp, pan, dtype)
    step = max(1, pair_budget // max(n, 1))
    gpu_kernel = None
    spans: list[tuple[int, int, int]] = []  # (first point, points, order of the edge sum)
    if xp is not np and pts.dtype == dtype == np.float32 and n:  # pragma: no cover - GPU only
        gpu_kernel = _gpu_edge_kernel(xp)
        # the CuPy operations below work on chunks of ``step`` points and a shorter last one,
        # and the einsum's order goes with the chunk's shape
        whole = (m // step) * step
        if gpu_kernel is not None and whole:
            spans.append((0, whole, _edge_sum_order(xp, n, step)))
        if gpu_kernel is not None and m > whole:
            spans.append((whole, m - whole, _edge_sum_order(xp, n, m - whole)))
        if any(order < 0 for _, _, order in spans):
            gpu_kernel = None
    if gpu_kernel is not None:  # pragma: no cover - GPU only
        out = xp.empty((m, n, 3), dtype=dtype) if add_to is None else add_to
        sx, sy, sz = (1.0, 1.0, 1.0) if sign is None else sign
        if len({order for _, _, order in spans}) == 1:
            spans = [(0, m, spans[0][2])]
        pts, c, d, nu, nrm = (xp.ascontiguousarray(v) for v in (pts, c, d, nu, nrm))
        for first, count, order in spans:
            gpu_kernel(
                ((count * n + 127) // 128,), (128,),
                (
                    pts[first : first + count], c, d, nu, nrm, np.int32(count), np.int32(n), np.int32(coplanar),
                    np.int32(order), np.float32(1.0 / FOUR_PI), np.float32(sx), np.float32(sy), np.float32(sz),
                    np.int32(add_to is not None), out[first : first + count],
                ),
            )
        return out

    mirror = None if sign is None else xp.asarray(sign, dtype=dtype)
    if mirror is not None:
        pts = pts * mirror
    out = xp.empty((m, n, 3), dtype=dtype)
    tiny = float(np.finfo(dtype).tiny)

    def chunk(s: int) -> None:
        p = pts[s : s + step]
        rv = c[None, :, :, :] - p[:, None, None, :]
        r = xp.sqrt((rv * rv).sum(-1))
        ssum = r + xp.roll(r, -1, axis=2)
        lg = xp.log((ssum + d[None]) / xp.maximum(ssum - d[None], tiny))
        if not coplanar:
            a, b, cc, e = rv[:, :, 0], rv[:, :, 1], rv[:, :, 2], rv[:, :, 3]
            ra, rb, rc, re = r[:, :, 0], r[:, :, 1], r[:, :, 2], r[:, :, 3]
            ac = (a * cc).sum(-1)
            num1 = (a * xp.cross(b, cc)).sum(-1)
            den1 = ra * rb * rc + (a * b).sum(-1) * rc + ac * rb + (b * cc).sum(-1) * ra
            num2 = (a * xp.cross(cc, e)).sum(-1)
            den2 = ra * rc * re + ac * re + (a * e).sum(-1) * rc + (cc * e).sum(-1) * ra
            omega = 2.0 * (xp.arctan2(num1, den1) + xp.arctan2(num2, den2))
        v = xp.einsum("mnk,nkc->mnc", lg, nu)
        if not coplanar:
            v -= omega[:, :, None] * nrm[None, :, :]
        out[s : s + step] = v

    starts = range(0, m, step)
    threads = host_threads()
    if xp is np and threads > 1 and len(starts) > 1:
        # numpy releases the interpreter lock inside its array loops, so chunks run in parallel
        with ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(chunk, starts))
    else:
        for s in starts:
            chunk(s)
    out *= 1.0 / FOUR_PI
    if mirror is not None:
        out = out * mirror
    if add_to is not None:
        add_to += out
        return add_to
    return out


def velocity_influence(
    xp: Any,
    points: np.ndarray,
    pan: PanelSet,
    *,
    self_term: bool = False,
    coplanar: bool = False,
    z_image: bool = False,
    pair_budget: int = 250_000,
    dtype: Any = np.float64,
) -> Any:
    """Velocity influence with the image in y = 0: (m, n, 3).

    ``self_term``: ``points`` are the panels' own collocation points; the normal velocity of a
    panel on itself is set to +1/2 (the fluid side). ``z_image`` returns a second array holding
    the images in z = 0 (of the panel and of its y image), used for the double-body flow.
    """
    pts = xp.asarray(points, dtype=dtype)
    kw = dict(coplanar=coplanar, pair_budget=pair_budget, dtype=dtype)
    v = _influence_block(xp, pts, pan, **kw)
    if self_term:
        if pts.shape[0] != pan.n:
            raise ValueError("self_term needs one point per panel")
        idx = xp.arange(pan.n)
        nrm = xp.asarray(pan.normal, dtype=dtype)
        diag = v[idx, idx, :]
        vn = (diag * nrm).sum(-1)
        v[idx, idx, :] = diag + (0.5 - vn)[:, None] * nrm
    _influence_block(xp, pts, pan, sign=(1.0, -1.0, 1.0), add_to=v, **kw)
    if not z_image:
        return v
    kz = dict(pair_budget=pair_budget, dtype=dtype)
    w = _influence_block(xp, pts, pan, sign=(1.0, 1.0, -1.0), **kz)
    _influence_block(xp, pts, pan, sign=(1.0, -1.0, -1.0), add_to=w, **kz)
    return v, w


# --------------------------------------------------------------------------------------------
# geometry: pose, clipping, hydrostatics, sections
# --------------------------------------------------------------------------------------------


def _rot_trim(trim: float) -> np.ndarray:
    ct, st = math.cos(trim), math.sin(trim)
    return np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])


def pose_triangles(vertices: np.ndarray, faces: np.ndarray, h: float, trim: float = 0.0) -> np.ndarray:
    """Triangles (n, 3, 3) of the mesh in the water frame."""
    w = np.asarray(vertices, dtype=float) @ _rot_trim(trim).T
    w[:, 2] -= h
    return w[np.asarray(faces, dtype=int)]


def immersed_triangles(vertices: np.ndarray, faces: np.ndarray, h: float, trim: float = 0.0) -> np.ndarray:
    """``pose_triangles`` without the triangles that lie wholly on or above the waterplane.

    The triangles that are left keep their order and their bits. Clipping at the waterplane
    drops the others first thing (``_clip``), so ``hydrostatics`` and ``solve_fixed`` return for
    this array exactly what they return for all of ``pose_triangles``. For a hull with a deck it
    is a third of the triangles, and a pose iteration asks for them a few thousand times.
    """
    w = np.asarray(vertices, dtype=float) @ _rot_trim(trim).T
    w[:, 2] -= h
    faces = np.asarray(faces, dtype=int)
    wet = w[:, 2] < 0.0
    return w[faces[wet[faces[:, 0]] | wet[faces[:, 1]] | wet[faces[:, 2]]]]


def _clip(tris: np.ndarray, axis: int, sign: float, xp: Any = np) -> np.ndarray:
    """The part of each triangle where ``sign * coordinate < 0``; orientation is kept.

    ``xp`` is the array module of ``tris`` (numpy, or CuPy for the opt-in device balance).
    """
    val = sign * tris[:, :, axis]
    below = val < 0.0
    nb = below.sum(1)
    out = [tris[nb == 3]]
    for k in (1, 2):
        sel = nb == k
        if not sel.any():
            continue
        tk, bk, vk = tris[sel], below[sel], val[sel]
        odd = (bk if k == 1 else ~bk).argmax(1)
        idx = (odd[:, None] + xp.arange(3)[None]) % 3
        tk = xp.take_along_axis(tk, idx[:, :, None], 1)
        vk = xp.take_along_axis(vk, idx, 1)
        a, b, c = tk[:, 0], tk[:, 1], tk[:, 2]
        tb = (vk[:, 0] / (vk[:, 0] - vk[:, 1]))[:, None]
        tc = (vk[:, 0] / (vk[:, 0] - vk[:, 2]))[:, None]
        ab = a + tb * (b - a)
        ac = a + tc * (c - a)
        ab[:, axis] = 0.0
        ac[:, axis] = 0.0
        if k == 1:
            out.append(xp.stack([a, ab, ac], 1))
        else:
            out.append(xp.stack([ab, b, c], 1))
            out.append(xp.stack([ab, c, ac], 1))
    return xp.concatenate(out)


def hydrostatics(tris: np.ndarray) -> dict[str, Any]:
    """Immersed volume, centre of buoyancy and waterline extent of posed triangles (water frame).

    The mesh must be closed below the waterplane and consistently oriented (either way).
    """
    t = _clip(tris, 2, 1.0)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    n = np.cross(b - a, c - a) / 2.0
    az = n[:, 2]
    x, z = t[:, :, 0], t[:, :, 2]
    vol = float((az * z.mean(1)).sum())
    if vol < 0.0:
        az, vol = -az, -vol
    out: dict[str, Any] = {"vol": vol, "wet": float(np.linalg.norm(n, axis=1).sum()), "tris": t}
    if vol <= 0.0:
        return out

    def m2(p: np.ndarray, q: np.ndarray) -> float:
        return float((az / 12.0 * (p.sum(1) * q.sum(1) + (p * q).sum(1))).sum())

    out["xb"] = m2(x, z) / vol
    out["zb"] = m2(z, z) / (2.0 * vol)
    on = np.abs(t[:, :, 2]) < 1e-12
    px = t[:, :, 0][on]
    out["wl_x"] = (float(px.min()), float(px.max()))
    out["x_range"] = (float(t[:, :, 0].min()), float(t[:, :, 0].max()))
    out["z_min"] = float(t[:, :, 2].min())
    return out


def _volume_and_xb(tris: np.ndarray) -> tuple[float, float | None]:
    """``hydrostatics(tris)["vol"]`` and ``["xb"]`` alone, with the same bits.

    The hydrostatic balance of a free hull reads only these two, several thousand times a hull.
    Each triangle's terms and the order of the sums are those of ``hydrostatics``; what is left
    out is the work for the values the balance does not read (wetted area, vertical centre,
    extents). ``xb`` is None where ``hydrostatics`` has no ``"xb"`` (nothing immersed).
    """
    t = _clip(tris, 2, 1.0)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    # the z component of np.cross(b - a, c - a), by the same products and difference
    ab, ac = b - a, c - a
    az = (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) / 2.0
    x, z = t[:, :, 0], t[:, :, 2]
    vol = float((az * z.mean(1)).sum())
    if vol < 0.0:
        az, vol = -az, -vol
    if vol <= 0.0:
        return vol, None
    return vol, float((az / 12.0 * (x.sum(1) * z.sum(1) + (x * z).sum(1))).sum()) / vol


def _posed_volume_and_xb(
    w: np.ndarray, faces: np.ndarray, corner: np.ndarray | None = None, xp: Any = np
) -> tuple[float, float | None]:
    """``_volume_and_xb(w[faces])`` for vertices ``w`` already in the water frame, with the same bits.

    The faces wholly below the waterplane, nearly all of the immersed ones, are not gathered
    into an (n, 3, 3) array and clipped: their nine coordinates are gathered as nine contiguous
    columns and the terms of each triangle are made from those, operation for operation as
    ``_volume_and_xb`` makes them from the strided views of the clipped array. Only the faces the
    waterplane cuts go through ``_clip``. The columns are joined in the order ``_clip`` returns
    the triangles (whole ones first, in face order, then the cut ones), so the two sums run over
    the same numbers in the same order. ``corner`` is ``faces.T`` made contiguous, which a caller
    that asks many times keeps. Half the time of ``_volume_and_xb(immersed_triangles(...))`` on
    a searched hull of 280,000 faces (28 to 14 ms on an i9-12900KS), most of which went to
    reductions over strided axes of length three and to gathering whole triangles.

    With ``xp`` CuPy and the arrays on the device, the same steps run there (``_FreeHull`` with
    ``device_balance``); the sums are then CuPy's, in another order, so not the same bits.
    """
    if corner is None:
        corner = xp.ascontiguousarray(faces.T)  # (3, n)
    wt = xp.ascontiguousarray(w.T)  # (3, vertices): x, y, z rows
    below = wt[2] < 0.0  # as ``_clip``'s ``sign * z < 0`` with sign 1.0
    nb = below[corner[0]].view(np.int8) + below[corner[1]].view(np.int8) + below[corner[2]].view(np.int8)
    whole = xp.flatnonzero(nb == 3)
    cut = _clip(w[faces[(nb == 1) | (nb == 2)]], 2, 1.0, xp)
    cols = []
    for k in range(3):
        idx = corner[k].take(whole)
        for axis in range(3):
            cols.append(xp.concatenate((wt[axis].take(idx), cut[:, k, axis])))
    x0, y0, z0, x1, y1, z1, x2, y2, z2 = cols
    # b - a and c - a, x and y components; the z component of their cross product
    abx, aby, acx, acy = x1 - x0, y1 - y0, x2 - x0, y2 - y0
    az = (abx * acy - aby * acx) / 2.0
    zs = (z0 + z1) + z2
    vol = float((az * (zs / 3.0)).sum())
    if vol < 0.0:
        az, vol = -az, -vol
    if vol <= 0.0:
        return vol, None
    xs = (x0 + x1) + x2
    xz = (x0 * z0 + x1 * z1) + x2 * z2
    return vol, float((az / 12.0 * (xs * zs + xz)).sum()) / vol


def static_pose(vertices: np.ndarray, faces: np.ndarray, volume_m3: float, trim: float = 0.0) -> float:
    """Waterplane height ``h`` at which the mesh displaces ``volume_m3`` at the given trim."""
    w = np.asarray(vertices, dtype=float) @ _rot_trim(trim).T
    lo, hi = float(w[:, 2].min()) + 1e-6, float(w[:, 2].max()) - 1e-6

    tris = w[np.asarray(faces, dtype=int)]
    z = tris[:, :, 2].copy()
    z_low, z_high = z.min(axis=1), z.max(axis=1)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area_z = np.cross(b - a, c - a)[:, 2] / 2.0

    def f(h: float) -> float:
        # Fully immersed triangles keep their projected area through every trial heave.
        # Clip only the waterline cut, preserving hydrostatics' triangle and summation order.
        submerged = z_high < h
        inside = area_z[submerged] * (z[submerged] - h).mean(axis=1)
        cut = tris[(z_low < h) & ~submerged]
        cut[:, :, 2] -= h
        cut = _clip(cut, 2, 1.0)
        a, b, c = cut[:, 0], cut[:, 1], cut[:, 2]
        cut_area_z = np.cross(b - a, c - a)[:, 2] / 2.0
        surface = cut_area_z * cut[:, :, 2].mean(axis=1)
        return abs(float(np.concatenate((inside, surface)).sum())) - volume_m3

    if f(hi) < 0.0:
        raise ValueError("the mesh cannot displace the requested volume")
    return float(brentq(f, lo, hi, xtol=1e-11))


def _section(half_tris: np.ndarray, xc: float) -> np.ndarray:
    """Half section at x = xc as a polyline (k, 2) of (y, z) from the centreline to the waterline."""
    pos = half_tris[:, :, 0] >= xc
    npos = pos.sum(1)
    sel = (npos == 1) | (npos == 2)
    t, p_ = half_tris[sel], pos[sel]
    if not len(t):
        raise ValueError(f"no hull section at x = {xc:.6f}")
    odd = np.where(p_.sum(1) == 1, p_.argmax(1), (~p_).argmax(1))
    idx = (odd[:, None] + np.arange(3)[None]) % 3
    t = np.take_along_axis(t, idx[:, :, None], 1)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    tb = ((xc - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None]
    tc = ((xc - a[:, 0]) / (c[:, 0] - a[:, 0]))[:, None]
    seg = np.stack([a[:, 1:] + tb * (b[:, 1:] - a[:, 1:]), a[:, 1:] + tc * (c[:, 1:] - a[:, 1:])], 1)
    # join the segments into one curve
    tol = 1e-9
    keys = np.round(seg.reshape(-1, 2) / tol).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    pts = np.zeros((len(uniq), 2))
    pts[inv.reshape(-1)] = seg.reshape(-1, 2)
    inv = inv.reshape(-1, 2)
    inv = inv[inv[:, 0] != inv[:, 1]]
    if not len(inv):
        raise ValueError(f"hull section at x = {xc:.6f} is a single point")
    inv = np.unique(np.sort(inv, axis=1), axis=0)
    nbr: dict[int, list[int]] = {}
    for u, v in inv:
        nbr.setdefault(int(u), []).append(int(v))
        nbr.setdefault(int(v), []).append(int(u))
    ends = [k for k, v in nbr.items() if len(v) == 1]
    if len(ends) != 2 or any(len(v) > 2 for v in nbr.values()):
        raise ValueError(
            f"hull section at x = {xc:.6f} is not one open curve from centreline to waterline "
            "(appendage, tunnel or several hulls?)"
        )
    start = min(ends, key=lambda k: pts[k, 0])  # the centreline end has the smaller y
    chain = [start]
    prev = -1
    while True:
        nxt = [k for k in nbr[chain[-1]] if k != prev]
        if not nxt:
            break
        prev = chain[-1]
        chain.append(nxt[0])
    if len(chain) != len(nbr):
        raise ValueError(f"hull section at x = {xc:.6f} has more than one piece")
    return pts[chain]


def _end_section(
    section_at: Callable[[float], np.ndarray], x0: float, x1: float, bow: bool, nz: int
) -> np.ndarray:
    """Section at a waterline end, drawn onto the centreplane: a point or a vertical stem line.

    The cut is taken just inside the end. A mesh can be ragged there on the scale of micrometres
    (slivers of the waterplane beside a keel that is just dry), so the cut moves inwards until it
    is one curve; the end must close within a thousandth of the waterline length.
    """
    lwl = x1 - x0
    err: ValueError | None = None
    for inset in (1e-6, 1e-5, 1e-4, 1e-3):
        try:
            sec = _resample(section_at(x0 + inset * lwl if bow else x1 - inset * lwl), nz)
        except ValueError as exc:
            err = exc
            continue
        if sec[:, 0].max() > 2.0 * max(inset, 1e-3) * lwl:
            raise ValueError("the waterline does not close at its end (immersed transom?)")
        sec[:, 0] = 0.0
        return sec
    raise ValueError(f"no usable section at the waterline end: {err}")


def _resample(poly: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    si = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(si, s, poly[:, 0]), np.interp(si, s, poly[:, 1])])


def _geometric_fractions(n: int, first: float) -> np.ndarray:
    """Node fractions 0..1 of n intervals growing geometrically from a first interval ``first``."""
    if first * n >= 1.0 - 1e-3:
        return np.linspace(0.0, 1.0, n + 1)

    def total(r: float) -> float:
        return first * (r**n - 1.0) / (r - 1.0) - 1.0

    r = brentq(total, 1.0 + 1e-6, 50.0)
    w = first * r ** np.arange(n)
    s = np.concatenate([[0.0], np.cumsum(w)])
    return s / s[-1]


def _station_fractions(nx: int, cluster: float) -> np.ndarray:
    """Station positions 0..1 along the waterline: equal, blended with a cosine distribution."""
    if not 0.0 <= cluster < 1.0:
        raise ValueError("end_cluster must be in [0, 1)")
    t = np.arange(nx + 1) / nx
    return (1.0 - cluster) * t + cluster * 0.5 * (1.0 - np.cos(math.pi * t))


def _outer_columns(first: float, nominal: float, extent: float, growth: float) -> np.ndarray:
    """Column lengths beyond a waterline end: growing from ``first`` to ``nominal``, then equal."""
    out: list[float] = []
    w = first
    while sum(out) < extent - 1e-9 or len(out) < 3:
        w = min(w * growth, nominal) if w < nominal else nominal
        out.append(w)
    return np.array(out)


@dataclass
class _Grid:
    hull: PanelSet
    fs: PanelSet
    fs_pts: np.ndarray  # (n_fs, 3) free-surface collocation points, on z = 0
    nxf: int
    ny: int
    n_up: int
    nx: int
    x_bow: float
    lwl: float
    dx: float  # nominal station spacing, lwl / nx
    x_nodes: np.ndarray  # (nxf + 1,) free-surface station lines
    wl_dy: np.ndarray  # (nx,) change of waterline half-breadth over each hull station interval
    half_width: float
    wetted_area: float
    row_frac: np.ndarray  # (ny + 1,) free-surface row lines, as fractions from the waterline outwards


def _build_grid(tris_water: np.ndarray, cfg: PanelConfig) -> _Grid:
    """Hull and free-surface panels for posed triangles (both sides, water frame)."""
    below = _clip(tris_water, 2, 1.0)
    half = _clip(below, 1, -1.0)
    if not len(half):
        raise ValueError("nothing immersed")
    on = np.abs(half[:, :, 2]) < 1e-12
    wl_x = half[:, :, 0][on]
    if not len(wl_x):
        raise ValueError("the hull does not cut the waterplane")
    x0, x1 = float(wl_x.min()), float(wl_x.max())
    lwl = x1 - x0
    tri_x = half[:, :, 0]
    tri_lo, tri_hi = tri_x.min(axis=1), tri_x.max(axis=1)
    lo, hi = float(tri_lo.min()), float(tri_hi.max())

    def section_at(xc: float) -> np.ndarray:
        # A face intersects this station if some vertices precede it and others reach it.
        return _section(half[(tri_lo < xc) & (tri_hi >= xc)], xc)

    if x0 - lo > 1e-3 * lwl or hi - x1 > 1e-3 * lwl:
        raise ValueError(
            "the immersed hull reaches beyond the waterline ends (bulb or overhang under water); "
            "this solver needs pointed waterline ends"
        )
    nx, nz = cfg.nx_hull, cfg.nz_hull
    dx = lwl / nx
    frac_x = _station_fractions(nx, cfg.end_cluster)
    xs = x0 + lwl * frac_x
    xs[-1] = x1
    nodes = np.zeros((nx + 1, nz + 1, 3))
    for i, xc in enumerate(xs):
        if i in (0, nx):
            sec = _end_section(section_at, x0, x1, i == 0, nz)
        else:
            sec = _resample(section_at(xc), nz)
        nodes[i, :, 0] = xc
        nodes[i, :, 1:] = sec
    a = nodes[:-1, :-1].reshape(-1, 3)
    b = nodes[1:, :-1].reshape(-1, 3)
    c = nodes[1:, 1:].reshape(-1, 3)
    d = nodes[:-1, 1:].reshape(-1, 3)
    hull = make_panels(np.stack([a, d, c, b], axis=1))  # normal out of the hull

    up = lwl * _outer_columns(frac_x[1] - frac_x[0], 1.0 / nx, cfg.upstream, cfg.end_growth)
    dn = lwl * _outer_columns(frac_x[-1] - frac_x[-2], 1.0 / nx, cfg.downstream_extent, cfg.end_growth)
    n_up, n_dn = len(up), len(dn)
    nxf = n_up + nx + n_dn
    xn = np.concatenate([x0 - np.cumsum(up)[::-1], xs, x1 + np.cumsum(dn)])
    col = np.repeat(np.diff(xn), cfg.ny_fs)  # length of each free-surface panel along x
    ywl = np.zeros(nxf + 1)
    ywl[n_up : n_up + nx + 1] = nodes[:, nz, 1]
    width = cfg.half_width * lwl
    if width <= 2.0 * float(ywl.max()):
        raise ValueError("free-surface half width is too small for this hull")
    frac = _geometric_fractions(cfg.ny_fs, cfg.first_row * dx / width)
    yn = ywl[:, None] + (width - ywl[:, None]) * frac[None, :]
    fn = np.zeros((nxf + 1, cfg.ny_fs + 1, 3))
    fn[:, :, 0] = xn[:, None]
    fn[:, :, 1] = yn
    a = fn[:-1, :-1].reshape(-1, 3)
    b = fn[1:, :-1].reshape(-1, 3)
    c = fn[1:, 1:].reshape(-1, 3)
    d = fn[:-1, 1:].reshape(-1, 3)
    fs = make_panels(np.stack([a, d, c, b], axis=1))  # normal down, into the water
    fs_pts = fs.centre.copy()  # collocation on z = 0
    if cfg.fs_shift != 0.0:
        if cfg.fs_raise <= 0.0:
            raise ValueError("fs_shift needs raised free-surface panels (fs_raise > 0)")
        ymid = 0.5 * (yn[:, :-1] + yn[:, 1:])  # row centrelines at the station lines
        slope = (np.diff(ymid, axis=0) / np.diff(xn)[:, None]).reshape(-1)
        fs_pts[:, 0] -= cfg.fs_shift * col
        fs_pts[:, 1] -= cfg.fs_shift * col * slope
    if cfg.fs_raise > 0.0:
        lift = np.zeros((fs.n, 3))
        lift[:, 2] = cfg.fs_raise * col
        fs = PanelSet(
            corners=fs.corners + lift[:, None, :], centre=fs.centre + lift, normal=fs.normal, area=fs.area
        )
    return _Grid(
        hull=hull,
        fs=fs,
        fs_pts=fs_pts,
        nxf=nxf,
        ny=cfg.ny_fs,
        n_up=n_up,
        nx=nx,
        x_bow=x0,
        lwl=lwl,
        dx=dx,
        x_nodes=xn,
        wl_dy=np.diff(nodes[:, nz, 1]),
        half_width=width,
        wetted_area=2.0 * float(hull.area.sum()),
        row_frac=frac,
    )


# --------------------------------------------------------------------------------------------
# difference operators on the free-surface grid
# --------------------------------------------------------------------------------------------


def _d_xi(xp: Any, f: Any, *, upstream_zero: bool) -> Any:
    """Upstream difference along the grid lines (axis 0): Dawson's four-point operator.

    ``upstream_zero`` sets the derivative to zero in the first column (the radiation condition
    for the flow quantities); otherwise the first column uses a forward difference (metrics).
    """
    out = xp.empty_like(f)
    out[3:] = (10.0 * f[3:] - 15.0 * f[2:-1] + 6.0 * f[1:-2] - f[:-3]) / 6.0
    out[2] = 1.5 * f[2] - 2.0 * f[1] + 0.5 * f[0]
    out[1] = f[1] - f[0]
    out[0] = 0.0 if upstream_zero else f[1] - f[0]
    return out


def _d_eta(xp: Any, f: Any) -> Any:
    """Central difference across the grid lines (axis 1), one-sided at the two edges."""
    out = xp.empty_like(f)
    out[:, 1:-1] = 0.5 * (f[:, 2:] - f[:, :-2])
    out[:, 0] = -1.5 * f[:, 0] + 2.0 * f[:, 1] - 0.5 * f[:, 2]
    out[:, -1] = 1.5 * f[:, -1] - 2.0 * f[:, -2] + 0.5 * f[:, -3]
    return out


def _lateral_lowpass(xp: Any, f: Any, order: int) -> Any:
    """Row-to-row saw-tooth content of ``f`` across the grid lines (axis 1).

    The operator is ``(-delta^2 / 4)^(order / 2)``, with ``delta^2`` the second difference across
    the rows and an even reflection at both edges. It returns a row-to-row saw-tooth unchanged
    and a wave with ``m`` rows to its lateral wavelength multiplied by ``sin(pi / m)^order``:
    0.125 for 4 rows, 3.1e-3 for 8 and 5.5e-5 for 16 at the sixth order. It is symmetric and
    not negative, so the term it builds only damps.
    """
    out = f
    for _ in range(order // 2):
        nxt = xp.empty_like(out)
        nxt[:, 1:-1] = 0.5 * out[:, 1:-1] - 0.25 * (out[:, 2:] + out[:, :-2])
        nxt[:, 0] = 0.25 * (out[:, 0] - out[:, 1])
        nxt[:, -1] = 0.25 * (out[:, -1] - out[:, -2])
        out = nxt
    return out


# The free-surface operator of solve_fixed in one float32 pass: each thread makes one element of
# ca * d_xi(f) + cb * d_eta(f) + cc * f [+ coef * lateral_lowpass(f)] from the neighbours of that
# element in f, with the arithmetic of the array operations of _d_xi, _d_eta and _lateral_lowpass,
# operation for operation and in their order (implicit FMA off). The array operations make a
# dozen whole-matrix temporaries and some forty passes over a matrix of 36 million numbers at 60
# stations; this reads f once and writes the result once. The low-pass is rebuilt at each element
# from the 2 * order / 2 + 1 values around it across the rows. tests/test_panel_solver_gpu.py
# compares it with the array operations bit for bit.
_GPU_FS_OPERATOR_SOURCE = r"""
#define MAXR 4
extern "C" __global__ void fs_operator(const float* f, const float* ca, const float* cb,
        const float* cc, const float* coef, int nxf, int ny, int n, int half_order, float* out) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (size_t)nxf * ny * n) return;
    size_t c = index % n;
    size_t row = index / n;
    int j = (int)(row % ny);
    int i = (int)(row / ny);
    size_t si = (size_t)ny * n;  // step along the grid lines
    const float* p = f + index;
    float dxi;
    if (i >= 3) {
        dxi = 10.0f*p[0] - 15.0f*p[-(ptrdiff_t)si];
        dxi = dxi + 6.0f*p[-2*(ptrdiff_t)si];
        dxi = (dxi - p[-3*(ptrdiff_t)si]) / 6.0f;
    } else if (i == 2) {
        dxi = 1.5f*p[0] - 2.0f*p[-(ptrdiff_t)si];
        dxi = dxi + 0.5f*p[-2*(ptrdiff_t)si];
    } else if (i == 1) {
        dxi = p[0] - p[-(ptrdiff_t)si];
    } else {
        dxi = 0.0f;
    }
    float deta;
    if (j == 0) {
        deta = -1.5f*p[0] + 2.0f*p[n];
        deta = deta - 0.5f*p[2*n];
    } else if (j == ny - 1) {
        deta = 1.5f*p[0] - 2.0f*p[-(ptrdiff_t)n];
        deta = deta + 0.5f*p[-2*(ptrdiff_t)n];
    } else {
        deta = 0.5f*(p[n] - p[-(ptrdiff_t)n]);
    }
    float acc = ca[row]*dxi;
    acc = acc + cb[row]*deta;
    acc = acc + cc[row]*p[0];
    if (half_order > 0) {
        // w[k] holds row j - half_order + k of the current level, where that row exists
        float w[2*MAXR + 1];
        int r = half_order;
        #pragma unroll
        for (int k = 0; k < 2*MAXR + 1; ++k) {
            int m = j - r + k;
            if (k <= 2*r && m >= 0 && m < ny) w[k] = p[(ptrdiff_t)(m - j) * n];
        }
        for (int level = 1; level <= r; ++level) {
            float nw[2*MAXR + 1];
            // rows within r - level of j are needed at this level
            for (int k = level; k <= 2*r - level; ++k) {
                int m = j - r + k;
                if (m < 0 || m >= ny) continue;
                if (m == 0) nw[k] = 0.25f*(w[k] - w[k+1]);
                else if (m == ny - 1) nw[k] = 0.25f*(w[k] - w[k-1]);
                else nw[k] = 0.5f*w[k] - 0.25f*(w[k+1] + w[k-1]);
            }
            for (int k = level; k <= 2*r - level; ++k) w[k] = nw[k];
        }
        acc = acc + coef[row]*w[r];
    }
    out[index] = acc;
}
"""


@lru_cache(maxsize=1)
def _gpu_fs_operator_kernel(xp: Any) -> Any:  # pragma: no cover - GPU only
    return xp.RawKernel(_GPU_FS_OPERATOR_SOURCE, "fs_operator", options=("--fmad=false",))


def _free_surface_operator(xp: Any, f3: Any, ca: Any, cb: Any, cc: Any, coef: Any, order: int) -> Any:
    """``ca D_xi f + cb D_eta f + cc f``, plus ``coef S f`` (``_lateral_lowpass`` of ``order``) unless ``coef`` is None.

    ``f3`` is (nxf, ny, n), the others (nxf, ny). On a GPU in single precision this is one kernel
    with the bits of the array operations it stands for; elsewhere it is those operations.
    """
    nxf, ny, n = (int(s) for s in f3.shape)
    if (
        xp is not np
        and f3.dtype == np.float32
        and nxf >= 4
        and ny >= 3
        and (coef is None or order // 2 <= 4)
        and all(a.dtype == np.float32 for a in (ca, cb, cc) + (() if coef is None else (coef,)))
    ):  # pragma: no cover - GPU only
        f3 = xp.ascontiguousarray(f3)
        out = xp.empty_like(f3)
        ca, cb, cc = (xp.ascontiguousarray(a) for a in (ca, cb, cc))
        cf = ca if coef is None else xp.ascontiguousarray(coef)
        total = nxf * ny * n
        _gpu_fs_operator_kernel(xp)(
            ((total + 255) // 256,), (256,),
            (f3, ca, cb, cc, cf, np.int32(nxf), np.int32(ny), np.int32(n),
             np.int32(0 if coef is None else order // 2), out),
        )
        return out
    lmat = ca[:, :, None] * _d_xi(xp, f3, upstream_zero=True)
    lmat += cb[:, :, None] * _d_eta(xp, f3)
    lmat += cc[:, :, None] * f3
    if coef is not None:
        lmat += coef[:, :, None] * _lateral_lowpass(xp, f3, order)
    return lmat


def _reused_lu_solve(xp: Any, a: Any, rhs: Any, store: dict[str, Any], max_steps: int = 6) -> Any:
    """``xp.linalg.solve(a, rhs)``, or iterative refinement on the LU factors of a like matrix.

    ``store`` carries the factors of the last matrix factorised. If it has some, the solution is
    refined on them, ``x += LU_old^-1 (rhs - a x)``, until the relative residual is down to
    twice that of a fresh factorisation of the old matrix (``store["tol"]``); a refinement that
    stalls falls back to a fresh factorisation, which then becomes the stored one. Opt-in through
    ``rsi.panel_batch.running_wave_drag(..., reuse_lu=True)``: the matrices of the successive
    poses of one speed differ little, and a refinement step costs two triangular solves and a
    product with ``a`` instead of a factorisation. The result is the solution of ``a`` to the
    precision of the arithmetic, not the bits of a fresh solve.
    """
    from cupyx.scipy.linalg import lu_factor, lu_solve  # pragma: no cover - GPU only

    nb = float(xp.linalg.norm(rhs))
    prev = store.get("lu")
    if prev is not None and nb > 0.0:
        x = lu_solve(prev, rhs)
        last = math.inf
        for _ in range(max_steps):
            r = rhs - a @ x
            rel = float(xp.linalg.norm(r)) / nb
            if rel <= store["tol"]:
                store["refined"] = store.get("refined", 0) + 1
                store["steps"] = store.get("steps", 0) + _ + 1
                return x
            if rel > 0.5 * last:
                break
            last = rel
            x = x + lu_solve(prev, r)
    lu = lu_factor(a)
    x = lu_solve(lu, rhs)
    rel = float(xp.linalg.norm(rhs - a @ x)) / nb if nb > 0.0 else 0.0
    store.update(lu=lu, tol=max(2.0 * rel, 4.0 * float(np.finfo(a.dtype).eps)))
    store["fresh"] = store.get("fresh", 0) + 1
    return x


# --------------------------------------------------------------------------------------------
# the flow solve at one pose
# --------------------------------------------------------------------------------------------


def solve_fixed(
    tris_water: np.ndarray,
    speeds_mps: Any,
    cfg: PanelConfig = PanelConfig(),
    *,
    rho: float = 1025.0,
    g: float = G,
    backend: str = "numpy",
    h: float = 0.0,
    trim: float = 0.0,
    keep_profile: bool = False,
    _keep: dict[str, Any] | None = None,
    _grid: "_Grid | None" = None,
    _lu: dict[str, Any] | None = None,
) -> list[PanelResult]:
    """Flow about a hull held in the pose its triangles already have (water frame, bow at -x).

    ``tris_water`` are both sides of the hull, (n, 3, 3). The influence matrices do not depend
    on speed, so several speeds at one pose share one assembly. ``h`` and ``trim`` are only
    recorded in the results. ``_keep`` is filled by ``solve_wave_field`` with the grid and the
    source densities; it changes no result. ``_grid`` is ``_build_grid(tris_water, cfg)`` made
    by the caller beforehand (``rsi.panel_batch`` builds the grids of many poses on host threads
    while the card solves); ``tris_water`` is then not read. ``_lu`` (CuPy, one speed) solves
    by ``_reused_lu_solve`` with that store.
    """
    if cfg.linearisation not in ("dawson", "kelvin"):
        raise ValueError("linearisation must be 'dawson' or 'kelvin'")
    if cfg.waterline_eta not in ("row0", "extrapolated"):
        raise ValueError("waterline_eta must be 'row0' or 'extrapolated'")
    if cfg.precision not in ("double", "single"):
        raise ValueError("precision must be 'double' or 'single'")
    if cfg.lowpass < 0.0:
        raise ValueError("lowpass must not be negative: the term would feed the saw-tooth it is there to damp")
    if cfg.lowpass_order < 2 or cfg.lowpass_order % 2:
        raise ValueError("lowpass_order must be an even number, 2 or more")
    xp = get_backend(backend)
    dt = np.float64 if cfg.precision == "double" else np.float32
    speeds = [float(u) for u in np.atleast_1d(np.asarray(speeds_mps, dtype=float))]
    t0 = time.perf_counter()
    grid = _build_grid(tris_water, cfg) if _grid is None else _grid
    hull, fs = grid.hull, grid.fs
    nh, nf = hull.n, fs.n
    n = nh + nf
    kw: dict[str, Any] = dict(pair_budget=cfg.pair_budget, dtype=dt)
    nrm_h = xp.asarray(hull.normal, dtype=dt)
    area_h = xp.asarray(hull.area, dtype=dt)
    ctr_h = xp.asarray(hull.centre, dtype=dt)

    # influence of the hull panels on the hull, with and without the image in z = 0
    v_hh, v_hh_z = velocity_influence(xp, hull.centre, hull, self_term=True, z_image=True, **kw)
    # double-body flow for a unit stream
    a_db = ((v_hh + v_hh_z) * nrm_h[:, None, :]).sum(-1)
    sig_b = xp.linalg.solve(a_db, -nrm_h[:, 0])
    del a_db
    ex = xp.asarray([1.0, 0.0, 0.0], dtype=dt)
    vel_db_h = ex[None, :] + xp.einsum("mnc,n->mc", v_hh + v_hh_z, sig_b)
    del v_hh_z
    cp_db = 1.0 - (vel_db_h * vel_db_h).sum(-1)
    cfx_db = float(-2.0 * (cp_db * nrm_h[:, 0] * area_h).sum())

    v_hf = velocity_influence(xp, hull.centre, fs, **kw)  # at the hull, from the surface
    v_fh = velocity_influence(xp, grid.fs_pts, hull, **kw)  # at the surface, from the hull
    raised = cfg.fs_raise > 0.0
    v_ff = velocity_influence(
        xp, grid.fs_pts, fs, self_term=not raised, coplanar=not raised, **kw
    )

    if cfg.linearisation == "dawson":
        base_fx = 1.0 + 2.0 * (v_fh[:, :, 0] @ sig_b)
        base_fy = 2.0 * (v_fh[:, :, 1] @ sig_b)
        base_h = vel_db_h
    else:
        base_fx = xp.ones(nf, dtype=dt)
        base_fy = xp.zeros(nf, dtype=dt)
        base_h = xp.broadcast_to(ex, (nh, 3))

    # F sigma = D phi' at the free-surface points
    fmat = xp.empty((nf, n), dtype=dt)
    fmat[:, :nh] = base_fx[:, None] * v_fh[:, :, 0] + base_fy[:, None] * v_fh[:, :, 1]
    fmat[:, nh:] = base_fx[:, None] * v_ff[:, :, 0] + base_fy[:, None] * v_ff[:, :, 1]
    # d/dz at the surface points: from the hull, and from the surface panels (-1/2 I if not raised)
    zmat = xp.empty((nf, n), dtype=dt)
    zmat[:, :nh] = v_fh[:, :, 2]
    zmat[:, nh:] = v_ff[:, :, 2]
    del v_ff, v_fh

    shape = (grid.nxf, grid.ny)
    xc = xp.asarray(grid.fs_pts[:, 0], dtype=dt).reshape(shape)
    yc = xp.asarray(grid.fs_pts[:, 1], dtype=dt).reshape(shape)
    x_xi, y_xi = _d_xi(xp, xc, upstream_zero=False), _d_xi(xp, yc, upstream_zero=False)
    x_et, y_et = _d_eta(xp, xc), _d_eta(xp, yc)
    jac = x_xi * y_et - x_et * y_xi
    bx, by = base_fx.reshape(shape), base_fy.reshape(shape)
    ca = (bx * y_et - by * x_et) / jac
    cb = (by * x_xi - bx * y_xi) / jac
    q2 = bx * bx + by * by
    dq2 = ca * _d_xi(xp, q2, upstream_zero=True) + cb * _d_eta(xp, q2)
    cc = dq2 / (2.0 * q2)

    f3 = fmat.reshape(grid.nxf, grid.ny, n)
    coef = None
    if cfg.lowpass != 0.0:
        # mu S[D phi'] beside D(D phi'): ca * x_xi is the stream speed along the grid lines, so a
        # row-to-row saw-tooth of D phi' decays at the rate mu = lowpass / lwl per metre of x
        coef = (ca * x_xi) * dt(cfg.lowpass / grid.lwl)
    lmat = _free_surface_operator(xp, f3, ca, cb, cc, coef, cfg.lowpass_order).reshape(nf, n)

    a_mat = xp.empty((n, n), dtype=dt)
    a_mat[:nh, :nh] = (v_hh * nrm_h[:, None, :]).sum(-1)
    a_mat[:nh, nh:] = (v_hf * nrm_h[:, None, :]).sum(-1)
    rhs = xp.empty(n, dtype=dt)
    rhs[:nh] = -(base_h * nrm_h).sum(-1)
    rhs[nh:] = -0.5 * dq2.reshape(-1)
    _sync(xp)
    assembly_s = time.perf_counter() - t0

    ff_geom = None
    if cfg.farfield:
        ff_geom = _farfield_setup(xp, grid, cfg, max(speeds), g, kw)
    need_yc = ff_geom is not None or cfg.waterline_eta != "row0"
    yc_host = _host(yc) if need_yc else None
    if _keep is not None:
        _keep.update(grid=grid, sig_b=_host(sig_b), by_speed={})

    def one_speed(u: float, a: Any) -> PanelResult:
        """One speed. ``a`` holds the hull rows of the matrix; its other rows are overwritten."""
        t1 = time.perf_counter()
        k0 = g / (u * u)
        a[nh:, :] = lmat + k0 * zmat
        if _lu is not None and xp is not np and len(speeds) == 1:  # pragma: no cover - GPU only
            sig = _reused_lu_solve(xp, a, rhs, _lu)
        else:
            sig = xp.linalg.solve(a, rhs)

        vel_h = base_h + xp.einsum("mnc,n->mc", v_hh, sig[:nh]) + xp.einsum("mnc,n->mc", v_hf, sig[nh:])
        cp = 1.0 - (vel_h * vel_h).sum(-1)
        dphi = vel_h - base_h
        cp_lin = 1.0 - (base_h * base_h).sum(-1) - 2.0 * (base_h * dphi).sum(-1)
        qd = 0.5 * rho * u * u
        forces = xp.stack(
            [
                -2.0 * (cp * nrm_h[:, 0] * area_h).sum(),
                -2.0 * (cp_lin * nrm_h[:, 0] * area_h).sum(),
                -2.0 * (cp * nrm_h[:, 2] * area_h).sum(),
                -2.0
                * (cp * area_h * (ctr_h[:, 2] * nrm_h[:, 0] - ctr_h[:, 0] * nrm_h[:, 2])).sum(),
            ]
        ).astype(dt)
        eta = (u * u / (2.0 * g)) * (1.0 - q2.reshape(-1) - 2.0 * (fmat @ sig))
        # one transfer for this speed: on a GPU that other processes use, every wait for a result
        # costs a turn in its queue
        packed = _host(xp.concatenate([forces, eta] if _keep is None else [forces, eta, sig]))
        solve_s = time.perf_counter() - t1
        fx, fx_lin, fz, my = (float(v) for v in packed[:4])
        eta2 = packed[4 : 4 + nf].reshape(shape)
        if _keep is not None:
            _keep["by_speed"][u] = (packed[4 + nf :], eta2)
        # elevation beside the hull at the middle of each station interval: the collocation
        # points sit fs_shift spacings upstream of there
        rows = slice(grid.n_up, grid.n_up + grid.nx)
        nxt = slice(grid.n_up + 1, grid.n_up + grid.nx + 1)
        eta_hull = (1.0 - cfg.fs_shift) * eta2[rows, :2] + cfg.fs_shift * eta2[nxt, :2]
        if cfg.waterline_eta == "row0":
            eta_wl = eta_hull[:, 0]
        else:
            ych = (1.0 - cfg.fs_shift) * yc_host[rows, :2] + cfg.fs_shift * yc_host[nxt, :2]
            wl_mid = _waterline_mid(grid)
            d0, d1 = ych[:, 0] - wl_mid, ych[:, 1] - wl_mid
            eta_wl = eta_hull[:, 0] - (eta_hull[:, 1] - eta_hull[:, 0]) * d0 / (d1 - d0)
        rw_wl = rho * g * float((eta_wl**2 * grid.wl_dy).sum())
        rw_p = qd * (fx - cfx_db)
        ff_total, ff_parts, ff_s = None, None, 0.0
        if ff_geom is not None:
            t2 = time.perf_counter()
            ff_total, ff_parts = _farfield(
                xp, grid, cfg, ff_geom, sig, sig_b, eta2, yc_host, u, rho, g
            )
            _sync(xp)
            ff_s = time.perf_counter() - t2 + ff_geom["setup_s"] / len(speeds)
        res = PanelResult(
            speed_mps=u,
            froude=u / math.sqrt(g * grid.lwl),
            lwl_m=grid.lwl,
            wetted_area_m2=grid.wetted_area,
            rw_N=rw_p,
            rw_waterline_N=rw_wl,
            rw_doublebody_zero_N=qd * cfx_db,
            rw_pressure_linear_N=qd * (fx_lin - cfx_db),
            rw_farfield_N=ff_total,
            farfield_parts_N=ff_parts,
            fz_dyn_N=qd * fz,
            my_dyn_Nm=qd * my,
            cw=rw_p / (qd * grid.wetted_area),
            h_m=h,
            trim_rad=trim,
            n_hull=nh,
            n_fs=nf,
            assembly_s=assembly_s,
            solve_s=solve_s,
            farfield_s=ff_s,
            backend=backend,
        )
        if keep_profile:
            res.wave_profile = {
                "x_over_L": (
                    (0.5 * (grid.x_nodes[rows] + grid.x_nodes[nxt]) - grid.x_bow) / grid.lwl
                ).tolist(),
                "eta_m": [float(v) for v in eta_hull[:, 0]],
            }
        return res

    streams = 1 if xp is np else gpu_streams()
    if streams > 1 and len(speeds) > 1:  # pragma: no cover - GPU only
        try:
            return _map_on_streams(xp, one_speed, speeds, a_mat, streams)
        except Exception:  # noqa: BLE001 - usually no room on the card for several speeds at once
            # One speed after another gives the same numbers in a third of the memory, and fails
            # as this function did before if the fault is not one of room. CuPy's allocator,
            # cuBLAS and cuSOLVER each report a full card with an exception of their own.
            pass
        # Leave the card as it was before the attempt: end the threads (their solver handles hold
        # memory outside CuPy's pool), drop the failed calls and their arrays, which only the
        # exception still held, and give every thread's free blocks back.
        _gpu_pool_close()
        gc.collect()
        xp.get_default_memory_pool().free_all_blocks()
    return [one_speed(u, a_mat) for u in speeds]


def _waterline_mid(grid: _Grid) -> np.ndarray:
    """Waterline half-breadth at the middle of each hull station interval."""
    nodes_y = grid.fs.corners[:, :, 1].reshape(grid.nxf, grid.ny, 4)[grid.n_up : grid.n_up + grid.nx, 0]
    return 0.5 * (nodes_y[:, 0] + nodes_y[:, 3])


# --------------------------------------------------------------------------------------------
# control-surface (far-field) estimate
# --------------------------------------------------------------------------------------------


def _farfield_setup(
    xp: Any, grid: _Grid, cfg: PanelConfig, u_max: float, g: float, kw: dict[str, Any]
) -> dict[str, Any]:
    """Control planes of ``cfg`` and the velocity influence of every panel at their points."""
    t2 = time.perf_counter()
    ff_geom = _farfield_points(grid, cfg, u_max, g)
    ff_pts = np.concatenate([ff_geom["aft"], ff_geom["fwd"], ff_geom["side"]])
    if cfg.linearisation == "dawson":
        ff_geom["v_h"], ff_geom["w_h"] = velocity_influence(xp, ff_pts, grid.hull, z_image=True, **kw)
    else:
        ff_geom["v_h"] = velocity_influence(xp, ff_pts, grid.hull, **kw)
    ff_geom["v_f"] = velocity_influence(xp, ff_pts, grid.fs, **kw)
    _sync(xp)
    ff_geom["setup_s"] = time.perf_counter() - t2
    return ff_geom


def _farfield_points(grid: _Grid, cfg: PanelConfig, u_max: float, g: float) -> dict[str, Any]:
    """Quadrature points of the three control planes."""
    xcol = grid.fs_pts[:, 0].reshape(grid.nxf, grid.ny)[:, 0]
    x_stern = grid.x_bow + grid.lwl
    i_aft = int(np.argmin(np.abs(xcol - (x_stern + cfg.ff_behind_stern * grid.lwl))))
    i_fwd = int(np.argmin(np.abs(xcol - (grid.x_bow - cfg.ff_ahead_bow * grid.lwl))))
    i_aft = min(max(i_aft, grid.n_up + grid.nx), grid.nxf - 2)
    i_fwd = min(max(i_fwd, 1), grid.n_up - 1)
    y_side = cfg.ff_side * grid.half_width
    depth = cfg.ff_depth_wavelengths * 2.0 * math.pi * u_max * u_max / g
    tq, wq = np.polynomial.legendre.leggauss(cfg.ff_nz)
    tq, wq = 0.5 * (tq + 1.0), 0.5 * wq
    zq = -depth * tq * tq
    wz = depth * 2.0 * tq * wq
    yq = (np.arange(cfg.ff_ny) + 0.5) * y_side / cfg.ff_ny
    wy = np.full(cfg.ff_ny, y_side / cfg.ff_ny)

    def plane(x: float) -> np.ndarray:
        yy, zz = np.meshgrid(yq, zq, indexing="ij")
        return np.column_stack([np.full(yy.size, x), yy.ravel(), zz.ravel()])

    xs_side = xcol[i_fwd : i_aft + 1]  # collocation columns between the two planes
    xx, zz = np.meshgrid(xs_side, zq, indexing="ij")
    side = np.column_stack([xx.ravel(), np.full(xx.size, y_side), zz.ravel()])
    # trapezoid rule along the side plane, from plane to plane
    wx = np.zeros(len(xs_side))
    wx[:-1] += 0.5 * np.diff(xs_side)
    wx[1:] += 0.5 * np.diff(xs_side)
    return {
        "i_aft": i_aft,
        "i_fwd": i_fwd,
        "aft": plane(float(xcol[i_aft])),
        "fwd": plane(float(xcol[i_fwd])),
        "side": side,
        "wy": wy,
        "wz": wz,
        "wx": wx,
        "yq": yq,
        "y_side": y_side,
    }


def _farfield(
    xp: Any,
    grid: _Grid,
    cfg: PanelConfig,
    geo: dict[str, Any],
    sig: Any,
    sig_b: Any,
    eta2: np.ndarray,
    yc: np.ndarray,
    u: float,
    rho: float,
    g: float,
) -> tuple[float, dict[str, float]]:
    """Wave resistance from the momentum flux through the control planes.

    With (u, v, w) the velocity less the stream, for both sides of the hull::

        R = [rho g int eta^2 dy + rho int int (v^2 + w^2 - u^2) dz dy] (aft plane - forward plane)
            - 2 rho int int u v dz dx (side plane)

    with y from 0 to the side plane and z from the depth cut-off to 0.
    """
    nh = grid.hull.n
    vel = xp.einsum("mnc,n->mc", geo["v_f"], sig[nh:])
    if cfg.linearisation == "dawson":
        vel += xp.einsum("mnc,n->mc", geo["v_h"], sig[:nh] + sig_b)
        vel += xp.einsum("mnc,n->mc", geo["w_h"], sig_b)
    else:
        vel += xp.einsum("mnc,n->mc", geo["v_h"], sig[:nh])
    vel_all = _host(vel) * u
    n_plane = len(geo["aft"])
    pert = {"aft": vel_all[:n_plane], "fwd": vel_all[n_plane : 2 * n_plane], "side": vel_all[2 * n_plane :]}

    ny, nz = cfg.ff_ny, cfg.ff_nz
    parts: dict[str, float] = {}
    for name, col in (("aft", geo["i_aft"]), ("fwd", geo["i_fwd"])):
        vel = pert[name].reshape(ny, nz, 3)
        kin = vel[:, :, 1] ** 2 + vel[:, :, 2] ** 2 - vel[:, :, 0] ** 2
        t2 = rho * float((kin * geo["wy"][:, None] * geo["wz"][None, :]).sum())
        eta_q = np.interp(geo["yq"], yc[col], eta2[col])
        t1 = rho * g * float((eta_q**2 * geo["wy"]).sum())
        parts[f"{name}_potential"] = t1
        parts[f"{name}_kinetic"] = t2
    vel = pert["side"].reshape(len(geo["wx"]), nz, 3)
    t3 = -2.0 * rho * float((vel[:, :, 0] * vel[:, :, 1] * geo["wx"][:, None] * geo["wz"][None, :]).sum())
    parts["side"] = t3
    total = (
        parts["aft_potential"] + parts["aft_kinetic"] - parts["fwd_potential"] - parts["fwd_kinetic"] + t3
    )
    return total, parts


# --------------------------------------------------------------------------------------------
# wave resistance read from the wave field
# --------------------------------------------------------------------------------------------

# Defaults of the readings, in waterline lengths. They are choices about where to read a wave
# field, not properties of any hull.
READING_MARGIN = 0.25  # free surface that must lie beyond the last station a reading uses
CLOSE_BOX_CLEARANCE = 0.03  # side plane of the close box, outside the widest immersed section
CLOSE_BOX_BEHIND_STERN = 0.05
CLOSE_BOX_AHEAD_BOW = 0.10
CLOSE_BOX_NY = 96  # quadrature points across and down the close box: its planes cut steeper
CLOSE_BOX_NZ = 32  # gradients than those of the wide box
WAVE_CUT_START = 0.06  # first and last transverse cut behind the stern
WAVE_CUT_END = 0.55
WAVE_CUT_BANDS_DEG = (30.0, 45.0, 60.0, 70.0, 75.0)


@dataclass
class WaveField:
    """One pose solved at one or more speeds, kept so that its wave field can be read.

    Made by ``solve_wave_field``. ``results`` are what ``solve_fixed`` returns for the same
    arguments. The arrays are on the host: ``sig_b`` is the double-body source density of the
    hull panels for a unit stream, ``sig[i]`` the source density of the wave part at speed ``i``
    (hull panels, then free-surface panels, unit stream) and ``eta[i]`` the wave elevation in
    metres at the free-surface collocation points, shape (columns, rows).
    """

    cfg: PanelConfig
    rho: float
    g: float
    backend: str
    results: list[PanelResult]
    grid: _Grid = field(repr=False)
    sig_b: np.ndarray = field(repr=False)
    sig: list[np.ndarray] = field(repr=False)
    eta: list[np.ndarray] = field(repr=False)

    @property
    def speeds_mps(self) -> list[float]:
        return [r.speed_mps for r in self.results]

    @property
    def behind_stern(self) -> float:
        """Free surface behind the stern, in waterline lengths."""
        return float(self.grid.x_nodes[-1] - self.grid.x_bow - self.grid.lwl) / self.grid.lwl

    @property
    def ahead_bow(self) -> float:
        """Free surface ahead of the bow, in waterline lengths."""
        return float(self.grid.x_bow - self.grid.x_nodes[0]) / self.grid.lwl


def solve_wave_field(
    tris_water: np.ndarray,
    speeds_mps: Any,
    cfg: PanelConfig = PanelConfig(wave_field=True),
    *,
    rho: float = 1025.0,
    g: float = G,
    backend: str = "numpy",
    h: float = 0.0,
    trim: float = 0.0,
) -> WaveField:
    """``solve_fixed`` that also keeps the solution, for ``momentum_box``, ``wave_cut`` and ``wave_drag``.

    The hull is held in the pose its triangles have: for a running pose, pass
    ``pose_triangles(vertices, faces, h, trim)`` at that sinkage and trim. The flow solve, its
    cost and its results are those of ``solve_fixed``. The readings need a free surface that
    reaches well behind the stern (``PanelConfig(wave_field=True)`` or ``downstream`` of 1.0 or
    more); each reading checks the extent it needs and refuses a grid that is too short.
    """
    keep: dict[str, Any] = {}
    results = solve_fixed(tris_water, speeds_mps, cfg, rho=rho, g=g, backend=backend, h=h, trim=trim, _keep=keep)
    by_speed = keep["by_speed"]
    return WaveField(
        cfg=cfg,
        rho=rho,
        g=g,
        backend=backend,
        results=results,
        grid=keep["grid"],
        sig_b=keep["sig_b"],
        sig=[by_speed[r.speed_mps][0] for r in results],
        eta=[by_speed[r.speed_mps][1] for r in results],
    )


def _need_extent(case: WaveField, behind: float, ahead: float, what: str) -> None:
    if case.behind_stern < behind + READING_MARGIN - 1e-9:
        raise ValueError(
            f"{what} reads the wave field up to {behind:g} waterline lengths behind the stern and needs "
            f"{READING_MARGIN:g} more beyond it; the free surface ends at {case.behind_stern:.3f}. "
            "Solve with PanelConfig(wave_field=True) or a larger downstream."
        )
    if case.ahead_bow < ahead - 1e-9:
        raise ValueError(
            f"{what} needs {ahead:g} waterline lengths of free surface ahead of the bow; "
            f"the grid has {case.ahead_bow:.3f}"
        )


def momentum_box(
    case: WaveField,
    *,
    side: float | None = None,
    behind_stern: float | None = None,
    ahead_bow: float | None = None,
    ny: int | None = None,
    nz: int | None = None,
) -> list[tuple[float, dict[str, float]]]:
    """Wave resistance of each speed from the momentum flux through a box of control planes.

    This is the control-surface estimate of ``farfield=True`` (``_farfield``), evaluated on a
    kept solution, so one solve can be read through several boxes. With no arguments the box is
    the one the configuration describes (``ff_side``, ``ff_behind_stern``, ``ff_ahead_bow``,
    ``ff_ny``, ``ff_nz``) and the value is ``rw_farfield_N`` of that configuration. ``side`` is
    the distance of the side plane from the centreplane, ``behind_stern`` and ``ahead_bow`` the
    positions of the two transverse planes, all in waterline lengths; ``ny`` and ``nz`` are the
    quadrature points across and down each plane. The transverse planes go to the nearest
    free-surface column. Returns ``(newtons, parts)`` for each speed.
    """
    grid, cfg = case.grid, case.cfg
    box = replace(
        cfg,
        farfield=True,
        ff_side=cfg.ff_side if side is None else side * grid.lwl / grid.half_width,
        ff_behind_stern=cfg.ff_behind_stern if behind_stern is None else behind_stern,
        ff_ahead_bow=cfg.ff_ahead_bow if ahead_bow is None else ahead_bow,
        ff_ny=cfg.ff_ny if ny is None else ny,
        ff_nz=cfg.ff_nz if nz is None else nz,
    )
    y_side = box.ff_side * grid.half_width
    if not float(grid.hull.corners[:, :, 1].max()) < y_side < grid.half_width:
        raise ValueError("the side plane of the box must lie outside the hull and inside the free surface")
    _need_extent(case, box.ff_behind_stern, box.ff_ahead_bow, "the momentum box")
    xp = get_backend(case.backend)
    dt = np.float64 if cfg.precision == "double" else np.float32
    kw: dict[str, Any] = dict(pair_budget=cfg.pair_budget, dtype=dt)
    geo = _farfield_setup(xp, grid, box, max(case.speeds_mps), case.g, kw)
    yc = np.asarray(grid.fs_pts[:, 1], dtype=dt).reshape(grid.nxf, grid.ny)
    sig_b = xp.asarray(case.sig_b)
    out = [
        _farfield(xp, grid, box, geo, xp.asarray(sig), sig_b, eta, yc, u, case.rho, case.g)
        for u, sig, eta in zip(case.speeds_mps, case.sig, case.eta)
    ]
    del geo
    return out


def close_box(
    case: WaveField,
    clearance: float = CLOSE_BOX_CLEARANCE,
    *,
    ny: int = CLOSE_BOX_NY,
    nz: int = CLOSE_BOX_NZ,
) -> list[tuple[float, dict[str, float]]]:
    """``momentum_box`` drawn close to the hull.

    The side plane lies ``clearance`` waterline lengths outside the widest immersed section, the
    aft plane just behind the stern and the forward plane just ahead of the bow. Most of the
    wave momentum then leaves through the side plane, so this reading shares little quadrature
    with the wide box, and the waves have crossed little of the grid when they are read.
    """
    widest = float(case.grid.hull.corners[:, :, 1].max()) / case.grid.lwl
    return momentum_box(
        case,
        side=widest + clearance,
        behind_stern=CLOSE_BOX_BEHIND_STERN,
        ahead_bow=CLOSE_BOX_AHEAD_BOW,
        ny=ny,
        nz=nz,
    )


def wave_cut(
    case: WaveField,
    *,
    start: float = WAVE_CUT_START,
    end: float = WAVE_CUT_END,
    bands_deg: tuple[float, ...] = WAVE_CUT_BANDS_DEG,
    nyquist_fraction: float = 0.5,
) -> list[dict[str, Any]]:
    """Wave-pattern resistance of each speed from transverse cuts of the wave elevation.

    The elevation on every free-surface column between ``start`` and ``end`` waterline lengths
    behind the stern is expanded in a cosine series across the half width ``W`` (lateral
    wavenumbers ``n pi / W``). Along the track each lateral mode is fitted by least squares,
    weighted with the column length, to the one free wave the linear dispersion relation allows
    it, ``kx^2 = k0^2 [1 + sqrt(1 + 4 ky^2 / k0^2)] / 2`` with ``k0 = g / U^2``. A mode of
    amplitude ``a`` travelling at ``theta`` to the track (``tan(theta) = ky / kx``) carries the
    resistance ``rho g a^2 W (1 - cos^2(theta) / 2) / 2``, twice that for ``n = 0`` (Eggers'
    transverse-cut analysis). Only the elevation is used: no velocities, no hull quantities.

    Modes are taken up to ``nyquist_fraction`` of the shortest lateral wave the narrowest row
    can hold. A row-to-row saw-tooth is beyond that limit and is not counted. Returns for each
    speed ``total_N``, ``bands_N`` (the part within each angle of ``bands_deg`` from the track,
    cumulative), ``modes``, ``steepest_deg`` and ``unfitted`` (the share of the cuts' variance
    that the fitted free waves do not explain: local flow near the stern, decay along the track
    and waves the dispersion relation does not allow).
    """
    if not 0.0 <= start < end:
        raise ValueError("wave cuts need 0 <= start < end")
    _need_extent(case, end, 0.0, "the wave-cut analysis")
    grid = case.grid
    shape = (grid.nxf, grid.ny)
    xcol = grid.fs_pts[:, 0].reshape(shape)[:, 0]
    x_stern = grid.x_bow + grid.lwl
    cols = np.flatnonzero((xcol > x_stern + start * grid.lwl) & (xcol < x_stern + end * grid.lwl))
    if len(cols) < 8:
        raise ValueError(f"only {len(cols)} free-surface columns lie in the wave-cut window; 8 are needed")
    ycol = grid.fs_pts[:, 1].reshape(shape)[cols]
    if float(np.ptp(ycol, axis=0).max()) > 1e-9 * grid.lwl:  # pragma: no cover - behind the stern they are
        raise ValueError("the free-surface rows are not straight in the wave-cut window")
    y = ycol[0]
    width = grid.half_width
    wy = width * np.diff(grid.row_frac)  # behind the stern the rows run from the centreplane
    xs = xcol[cols] - x_stern
    wx = np.diff(grid.x_nodes)[cols]
    n_modes = int(nyquist_fraction * width / float(wy.min()))
    ky = np.arange(n_modes + 1) * math.pi / width
    basis = np.cos(ky[:, None] * y[None, :]) * wy[None, :]  # midpoint rule over each row
    norm = np.where(ky == 0.0, 1.0, 2.0) / width
    out: list[dict[str, Any]] = []
    for u, eta in zip(case.speeds_mps, case.eta):
        k0 = case.g / (u * u)
        coef = (np.asarray(eta, dtype=float)[cols] @ basis.T) * norm[None, :]  # (cuts, modes)
        kx = k0 * np.sqrt(0.5 * (1.0 + np.sqrt(1.0 + 4.0 * ky * ky / (k0 * k0))))
        cos_t = kx / np.hypot(kx, ky)
        sw = np.sqrt(wx)
        drag = np.empty(len(ky))
        misfit = 0.0
        for m in range(len(ky)):
            design = np.column_stack([np.cos(kx[m] * xs), np.sin(kx[m] * xs)]) * sw[:, None]
            amp = np.linalg.lstsq(design, coef[:, m] * sw, rcond=None)[0]
            misfit += float((((design @ amp) - coef[:, m] * sw) ** 2).sum()) * (1.0 if m == 0 else 0.5)
            energy = 0.5 if m == 0 else 0.25  # mean square of the mode across the width
            drag[m] = case.rho * case.g * float(amp @ amp) * 2.0 * width * energy * (1.0 - 0.5 * cos_t[m] ** 2)
        angle = np.degrees(np.arccos(cos_t))
        power = float(((coef * sw[:, None]) ** 2 * np.where(ky == 0.0, 1.0, 0.5)[None, :]).sum())
        out.append(
            {
                "total_N": float(drag.sum()),
                "bands_N": {f"{b:g}": float(drag[angle <= b].sum()) for b in bands_deg},
                "modes": int(len(ky)),
                "steepest_deg": float(angle[-1]),
                "unfitted": misfit / power if power > 0.0 else 0.0,
            }
        )
    return out


@dataclass(frozen=True)
class WaveDrag:
    """Wave resistance at one speed read from the wave field, in newtons, with an error estimate.

    ``value_N`` is the mean of the three wave-field readings. ``spread_N`` is half the range of
    the three. ``grid_N`` is the change of ``value_N`` between two station counts, when a second
    grid was supplied. ``error_N`` is the root sum of squares of the two. It measures how well
    the readings and the grids agree about this linear solution; it says nothing about the
    linearisation or about viscosity. ``pressure_N`` is the hull-pressure value ``rw_N`` of the
    same solution, for comparison; it is not part of ``value_N``.
    """

    speed_mps: float
    pressure_N: float
    wide_box_N: float
    close_box_N: float
    wave_cut_N: float
    value_N: float
    spread_N: float
    grid_N: float | None
    error_N: float
    second: "WaveDrag | None" = None  # the same readings on the second grid

    @classmethod
    def from_readings(
        cls,
        speed_mps: float,
        pressure_N: float,
        wide_box_N: float,
        close_box_N: float,
        wave_cut_N: float,
        second: "WaveDrag | None" = None,
    ) -> "WaveDrag":
        three = (wide_box_N, close_box_N, wave_cut_N)
        value = sum(three) / 3.0
        spread = 0.5 * (max(three) - min(three))
        grid_n = None if second is None else abs(value - second.value_N)
        return cls(
            speed_mps=speed_mps,
            pressure_N=pressure_N,
            wide_box_N=wide_box_N,
            close_box_N=close_box_N,
            wave_cut_N=wave_cut_N,
            value_N=value,
            spread_N=spread,
            grid_N=grid_n,
            error_N=math.hypot(spread, grid_n or 0.0),
            second=second,
        )

    def minus(self, other: "WaveDrag") -> "WaveDrag":
        """This hull less another at the same speed: each reading differenced, then combined.

        The spread and the grid change are those of the differences, which agree far better
        than the readings themselves when the two hulls are alike and share grid and pose.
        """
        if abs(self.speed_mps - other.speed_mps) > 1e-9 * max(abs(self.speed_mps), 1.0):
            raise ValueError("the two readings are at different speeds")
        if (self.second is None) != (other.second is None):
            raise ValueError("one reading has a second grid and the other has not")
        return WaveDrag.from_readings(
            self.speed_mps,
            self.pressure_N - other.pressure_N,
            self.wide_box_N - other.wide_box_N,
            self.close_box_N - other.close_box_N,
            self.wave_cut_N - other.wave_cut_N,
            None if self.second is None or other.second is None else self.second.minus(other.second),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def wave_drag(
    case: WaveField,
    second: WaveField | None = None,
    *,
    close_ny: int = CLOSE_BOX_NY,
    close_nz: int = CLOSE_BOX_NZ,
) -> list[WaveDrag]:
    """The three wave-field readings of each speed of ``case``, combined, with an error estimate.

    The readings are the momentum flux through the wide box of the configuration (``rw_farfield_N``
    when the solve already has it), the momentum flux through ``close_box`` and the ``wave_cut``
    total. ``second`` is the same hull, pose and speeds solved on another station count (for
    example ``case`` at 80 stations and ``second`` at 60): the values are those of ``case``, and
    the change between the two grids goes into the error estimate. See ``WaveDrag``.
    ``close_ny`` and ``close_nz`` are the quadrature points of the close box.
    """
    others: list[WaveDrag | None] = [None] * len(case.results)
    if second is not None:
        if not np.allclose(case.speeds_mps, second.speeds_mps, rtol=1e-12, atol=0.0):
            raise ValueError("the second grid was not solved at the same speeds")
        if (case.grid.nx, case.grid.ny) == (second.grid.nx, second.grid.ny):
            raise ValueError("the second grid must differ from the first")
        others = list(wave_drag(second, close_ny=close_ny, close_nz=close_nz))
    if all(r.rw_farfield_N is not None for r in case.results):
        wide = [float(r.rw_farfield_N) for r in case.results]  # type: ignore[arg-type]
    else:
        wide = [v for v, _ in momentum_box(case)]
    close = [v for v, _ in close_box(case, ny=close_ny, nz=close_nz)]
    cut = [c["total_N"] for c in wave_cut(case)]
    return [
        WaveDrag.from_readings(r.speed_mps, r.rw_N, wide[i], close[i], cut[i], others[i])
        for i, r in enumerate(case.results)
    ]


# --------------------------------------------------------------------------------------------
# free to sink and trim
# --------------------------------------------------------------------------------------------


class _FreeHull:
    """A hull free to sink and trim at fixed displacement and centre of gravity: its hydrostatic balance.

    ``solve_free`` and ``rsi.panel_batch`` both iterate the pose with this and ``_PoseIteration``,
    so the two take the same steps.

    ``device`` (off by default; opt-in through ``rsi.panel_batch.running_wave_drag(...,
    device_balance=True)``): CuPy, to evaluate the balance on the current GPU, on the calling
    thread's own stream. The static pose is still found on the host. The device sums the volume
    and its moment in another order than numpy, so the balance agrees with the host one to about
    1e-15 relative and the pose to the Newton tolerance, not to the last bit.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        volume_m3: float,
        vcg_m: float,
        lcg_m: float | None = None,
        rho: float = 1025.0,
        g: float = G,
        device: Any = None,
    ) -> None:
        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(faces, dtype=int)
        self._corner = np.ascontiguousarray(self.faces.T)
        self._xp = device
        if device is not None:  # pragma: no cover - GPU only
            self._dev = int(device.cuda.Device().id)
            with device.cuda.Stream.ptds:
                self._on_device = tuple(device.asarray(a) for a in (self.vertices, self.faces, self._corner))
                device.cuda.Stream.ptds.synchronize()
        self.rho, self.g = rho, g
        h0 = static_pose(self.vertices, self.faces, volume_m3, 0.0)
        hs0 = hydrostatics(pose_triangles(self.vertices, self.faces, h0, 0.0))
        lcg = float(hs0["xb"]) if lcg_m is None else float(lcg_m)
        self.weight = rho * g * volume_m3
        self.cg_body = np.array([lcg, 0.0, vcg_m])
        self.lwl_half = 0.5 * float(np.ptp(hs0["wl_x"]))
        if lcg_m is None:
            self.pose_static = np.array([h0, 0.0])
        else:
            self.pose_static = self.rebalance(np.array([h0, 0.0]), 0.0, 0.0, 0.0)

    def triangles(self, pose: np.ndarray) -> np.ndarray:
        """The triangles a flow solve at ``pose`` needs (``immersed_triangles``)."""
        return immersed_triangles(self.vertices, self.faces, float(pose[0]), float(pose[1]))

    def balance(self, pose: np.ndarray, fz: float, my_o: float, fx: float) -> np.ndarray:
        h, tr = float(pose[0]), float(pose[1])
        if self._xp is not None:  # pragma: no cover - GPU only
            xp = self._xp
            v, f, corner = self._on_device
            # this thread's default stream: the legacy one would wait for every flow solve on the card
            with xp.cuda.Device(self._dev), xp.cuda.Stream.ptds:
                w = v @ xp.asarray(_rot_trim(tr).T)
                w[:, 2] -= h
                vol, xb = _posed_volume_and_xb(w, f, corner, xp)
        else:
            # _volume_and_xb(immersed_triangles(...)), the same bits
            w = self.vertices @ _rot_trim(tr).T
            w[:, 2] -= h
            vol, xb = _posed_volume_and_xb(w, self.faces, self._corner)
        if xb is None:
            raise KeyError("xb")  # as hydrostatics(...)["xb"] of a hull lifted clear of the water
        gw = _rot_trim(tr) @ self.cg_body
        gw[2] -= h
        buoy = self.rho * self.g * vol
        my_g = my_o - (gw[2] * fx - gw[0] * fz)
        return np.array([(buoy + fz - self.weight) / self.weight, (-(xb - gw[0]) * buoy + my_g) / self.weight])

    def rebalance(self, start: np.ndarray, fz: float, my_o: float, fx: float, *, chord: bool = False) -> np.ndarray:
        """The pose at which weight, buoyancy and the given dynamic force and moment balance.

        ``chord`` (off by default) keeps the difference Jacobian of the first step for the later
        ones, and makes a new one only when a step fails to shrink the correction to a quarter.
        The stopping test is the same, so the pose agrees with the default to about 1e-11 m, not
        to the last bit; it takes about 7 evaluations of the hydrostatics in place of 15 to 20.
        """
        # Newton with fixed difference steps: the residual of a faceted mesh is only piecewise
        # smooth, so steps much smaller than a facet give a useless Jacobian
        pose = np.array(start, dtype=float)
        steps = np.array([1e-5, 1e-5])
        jac: np.ndarray | None = None
        last = math.inf
        for _ in range(40):
            r0 = self.balance(pose, fz, my_o, fx)
            if jac is None:
                jac = np.empty((2, 2))
                for k in range(2):
                    dp = np.zeros(2)
                    dp[k] = steps[k]
                    jac[:, k] = (self.balance(pose + dp, fz, my_o, fx) - self.balance(pose - dp, fz, my_o, fx)) / (
                        2.0 * steps[k]
                    )
            delta = np.linalg.solve(jac, -r0)
            pose = pose + delta
            size = float(np.abs(delta).max())
            if size < 1e-11:
                return pose
            if not chord or size > 0.25 * last:
                jac = None
            last = size
        raise RuntimeError("hydrostatic balance did not converge")


class _PoseIteration:
    """The pose iteration of one speed: ``pose`` is where the next flow solve is wanted.

    ``step`` takes the flow result at ``pose``, re-balances the hull under that result's dynamic
    force and moment and moves ``pose``. It returns True when the iteration has ended, converged
    or out of iterations; ``finish`` then returns the last flow result with the pose fields set.

    By default the iteration starts at the static pose and takes the re-balanced pose as the next
    one, with an Aitken extrapolation every third step. Two options change the path to the
    converged pose, not the test for it (the re-balanced pose within ``tol_m`` of the pose solved):

    ``start``: (sinkage in metres, change of trim in radians) from the static pose, for example
    the converged pose of a like hull at this speed.

    ``jacobian``: the 2 x 2 derivative of the re-balanced pose (height of the waterplane, trim)
    with respect to the pose solved, for example of a like hull at its converged pose. The next
    pose is then the Newton step ``pose + (I - J)^-1 (re-balanced - pose)``. If a step does not
    at least halve the distance between the two, the plain iteration takes over from there.
    """

    def __init__(
        self,
        hull: _FreeHull,
        max_iterations: int = 12,
        tol_m: float = 1e-6,
        *,
        start: Any = None,
        jacobian: Any = None,
        chord: bool = False,
    ) -> None:
        self.chord = chord  # passed to the hull's rebalance
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        self.hull = hull
        self.max_iterations, self.tol_m = max_iterations, tol_m
        self.pose = hull.pose_static.copy()
        if start is not None:
            self.pose = self.pose + np.asarray(start, dtype=float).reshape(2)
        self.newton: np.ndarray | None = None
        if jacobian is not None:
            self.newton = np.linalg.inv(np.eye(2) - np.asarray(jacobian, dtype=float).reshape(2, 2))
        self.last_step = math.inf
        self.res: PanelResult | None = None
        self.history: list[np.ndarray] = []
        self.converged = False
        self.it = 0

    def step(self, res: PanelResult) -> bool:
        self.res = res
        self.it += 1
        pose = self.pose
        new = self.hull.rebalance(pose, res.fz_dyn_N, res.my_dyn_Nm, res.rw_N, chord=self.chord)
        step = max(abs(new[0] - pose[0]), abs(new[1] - pose[1]) * self.hull.lwl_half)
        if step < self.tol_m:
            self.converged = True
            return True
        if self.newton is not None:
            if step <= 0.5 * self.last_step:
                self.last_step = step
                self.pose = pose + self.newton @ (new - pose)
                return self.it >= self.max_iterations
            self.newton = None  # the derivative does not fit this hull: go on as without it
        self.history.append(new)
        self.pose = new
        if len(self.history) == 3:
            # the plain iteration converges linearly: extrapolate its limit (Aitken) and restart
            p0, p1, p2 = self.history
            d1, d2 = p1 - p0, p2 - p1
            den = d2 - d1
            ok = np.abs(den) > 1e-14
            self.pose = np.where(ok, p2 - d2 * d2 / np.where(ok, den, 1.0), p2)
            self.history = []
        return self.it >= self.max_iterations

    def finish(self) -> PanelResult:
        res = self.res
        assert res is not None
        res.sinkage_m = float(res.h_m - self.hull.pose_static[0])
        res.trim_change_rad = float(res.trim_rad - self.hull.pose_static[1])
        res.pose_iterations = self.it
        res.pose_converged = self.converged
        return res


def solve_free(
    vertices: np.ndarray,
    faces: np.ndarray,
    speed_mps: float,
    cfg: PanelConfig = PanelConfig(),
    *,
    volume_m3: float,
    vcg_m: float,
    lcg_m: float | None = None,
    rho: float = 1025.0,
    g: float = G,
    backend: str = "numpy",
    max_iterations: int = 12,
    tol_m: float = 1e-6,
    keep_profile: bool = False,
    start: Any = None,
    jacobian: Any = None,
) -> PanelResult:
    """Wave resistance with the hull free to sink and trim at fixed displacement and LCG.

    ``vertices``/``faces``: the hull in its body frame (bow at -x, z up), closed below any
    waterplane it will reach. ``volume_m3`` is the displaced volume at rest. ``lcg_m`` defaults
    to the centre of buoyancy at level trim, so the hull floats level at rest. ``vcg_m`` is the
    height of the centre of gravity in the body frame. The dynamic pressure force and moment
    from the flow at the current pose are held while the pose is re-balanced hydrostatically;
    the flow is then solved again, until the pose moves less than ``tol_m`` (sinkage, and trim
    times half the waterline length). ``start`` and ``jacobian`` (both off by default) begin the
    iteration elsewhere than at the static pose and step it by Newton's method; see
    ``_PoseIteration``. They change the poses solved on the way and so the last digits of the
    result, within what ``tol_m`` allows.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    hull = _FreeHull(vertices, faces, volume_m3=volume_m3, vcg_m=vcg_m, lcg_m=lcg_m, rho=rho, g=g)
    run = _PoseIteration(hull, max_iterations, tol_m, start=start, jacobian=jacobian)
    while True:
        res = solve_fixed(
            hull.triangles(run.pose),
            speed_mps,
            cfg,
            rho=rho,
            g=g,
            backend=backend,
            h=float(run.pose[0]),
            trim=float(run.pose[1]),
            keep_profile=keep_profile,
        )[0]
        if run.step(res):
            return run.finish()


# --------------------------------------------------------------------------------------------
# test hulls
# --------------------------------------------------------------------------------------------


def wigley_mesh(
    length: float = 1.0,
    beam_ratio: float = 0.1,
    draft_ratio: float = 0.0625,
    freeboard_ratio: float = 0.03,
    nx: int = 240,
    nz: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh of the Wigley parabolic hull, wall-sided above the design waterplane.

    ``y = (B/2) (1 - (2x/L)^2) (1 - (z/T)^2)`` for -T <= z <= 0, with the still waterplane at
    z = 0 and the hull centred on x = 0. Both sides; open at the top. Normals point outwards.
    """
    b, t = beam_ratio * length, draft_ratio * length
    fb = freeboard_ratio * length
    xs = 0.5 * length * np.cos(np.linspace(math.pi, 0.0, nx + 1))  # finer at the ends
    nfb = max(2, round(nz * fb / (t + fb)))
    zs = np.concatenate([-t * np.cos(np.linspace(0.0, 0.5 * math.pi, nz - nfb + 1)), np.linspace(0.0, fb, nfb + 1)[1:]])
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    yy = 0.5 * b * (1.0 - (2.0 * xx / length) ** 2) * np.where(zz < 0.0, 1.0 - (zz / t) ** 2, 1.0)
    yy[0, :] = yy[-1, :] = 0.0
    yy[:, 0] = 0.0
    ni, nk = xx.shape
    stb = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    port = stb * np.array([1.0, -1.0, 1.0])
    idx = np.arange(ni * nk).reshape(ni, nk)
    a, b_, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    f_stb = np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b_], 1)])
    f_port = f_stb[:, ::-1] + ni * nk
    return np.concatenate([stb, port]), np.concatenate([f_stb, f_port])
