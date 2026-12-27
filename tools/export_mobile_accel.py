#!/usr/bin/env python3
"""Drop-in 0.0 um-parity C++ KTVSBM probe acceleration wrapper for M4 evaluation.

Provides:
  - ``build_native_accel()``: builds & caches ``liboraclarva_m4_accel`` with M3's
    verified KTVSBM flags and ``-ffp-contract=off`` (process-safe file lock).
  - ``export_static_bundle()``: exports candidate body/axial/muscles/cast fixtures
    once per candidate into a bundle directory (supporting all unified overrides).
  - ``run_planar_probe()``: runs a closed-loop ``PlanarLinearField`` trial in C++
    via ctypes with zero per-probe disk I/O and exact PRNG / float64 parity.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from oraclarva.brain_sim import BrainParams  # noqa: E402

NATIVE = ROOT / "native"
DEFAULT_BUILD_DIR = ROOT / "data/local/m4_native_accel_build"

KTVSBM_FLAGS = (
    "-DORACLARVA_PROBE_ACCEL=1",
    "-DORACLARVA_TEST_TWO_SITE=1",
    "-DORACLARVA_TEST_FUSED_TENDON=1",
    "-DORACLARVA_TEST_DIRECT_TENDON=1",
    "-DORACLARVA_TEST_TRIPLE_FORCE=1",
    "-DORACLARVA_TEST_IMPLICIT=1",
    "-DORACLARVA_TEST_ACTUATION=1",
    "-DORACLARVA_TEST_DENSE_DERIVATIVE=1",
    "-DORACLARVA_TEST_ZERO_ROWS=1",
    "-DORACLARVA_TEST_KINEMATICS=1",
    "-DORACLARVA_TEST_TRANSMISSION=1",
    "-DORACLARVA_TEST_VELOCITY=1",
    "-DORACLARVA_TEST_MAKEM=1",
    "-DORACLARVA_SINGLE_TREE=1",
    "-DORACLARVA_TEST_BRAIN_OPT=1",
)

SOURCE_FILES = (
    "lif_core.cpp",
    "mobile_brain.cpp",
    "mobile_plasticity.cpp",
    "mobile_cast.cpp",
    "mobile_muscles.cpp",
    "mobile_mujoco.cpp",
    "m4_probe_accel.cpp",
)

HEADER_FILES = (
    "lif_core.hpp",
    "mobile_axial.hpp",
    "mobile_brain.hpp",
    "mobile_cast.hpp",
    "mobile_feedback.hpp",
    "mobile_mujoco.hpp",
    "mobile_muscles.hpp",
    "mobile_plasticity.hpp",
    "m4_probe_accel.hpp",
    "research_implicit.hpp",
    "research_loop.hpp",
    "research_two_site.hpp",
)


class _M4BrainSpec(ctypes.Structure):
    _fields_ = [
        ("n_neurons", ctypes.c_uint32),
        ("nnz", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("bg_weight_mv", ctypes.c_double),
        ("decay_g", ctypes.c_double),
        ("indptr", ctypes.POINTER(ctypes.c_uint32)),
        ("indices", ctypes.POINTER(ctypes.c_uint16)),
        ("weights", ctypes.POINTER(ctypes.c_double)),
        ("bg_prob", ctypes.POINTER(ctypes.c_double)),
        ("transducer_hz", ctypes.c_double),
        ("beta", ctypes.c_double),
        ("tau_s", ctypes.c_double),
        ("inhibition_scale", ctypes.c_double),
        ("group_ptrs", ctypes.POINTER(ctypes.c_uint32) * 7),
        ("group_sizes", ctypes.c_uint32 * 7),
        ("pcg_state_lo", ctypes.c_uint64 * 2),
        ("pcg_state_hi", ctypes.c_uint64 * 2),
        ("pcg_inc_lo", ctypes.c_uint64 * 2),
        ("pcg_inc_hi", ctypes.c_uint64 * 2),
        ("ke_double", ctypes.POINTER(ctypes.c_uint64)),
        ("we_double", ctypes.POINTER(ctypes.c_double)),
        ("fe_double", ctypes.POINTER(ctypes.c_double)),
        ("ziggurat_exp_r", ctypes.c_double),
    ]


class _M4ProbeResult(ctypes.Structure):
    _fields_ = [
        ("displacement_y_um", ctypes.c_double),
        ("displacement_x_um", ctypes.c_double),
        ("pdm_dn_spikes", ctypes.c_int64),
        ("steering_dn_left", ctypes.c_int64),
        ("steering_dn_right", ctypes.c_int64),
        ("cast_steps", ctypes.c_int64),
        ("mdn_spikes", ctypes.c_int64),
        ("forward_dn_spikes", ctypes.c_int64),
    ]


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_ZIGGURAT_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None


def _ziggurat_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    global _ZIGGURAT_CACHE
    if _ZIGGURAT_CACHE is None:
        from numba.np.random._constants import fe_double, ke_double, we_double, ziggurat_exp_r  # noqa: PLC0415

        ke = np.ascontiguousarray(ke_double, dtype=np.uint64)
        we = np.ascontiguousarray(we_double, dtype=np.float64)
        fe = np.ascontiguousarray(fe_double, dtype=np.float64)
        assert ke.shape == (256,) and we.shape == (256,) and fe.shape == (256,)
        _ZIGGURAT_CACHE = (ke, we, fe, float(ziggurat_exp_r))
    return _ZIGGURAT_CACHE


def _build_fingerprint(mujoco_lib: Path) -> str:
    h = hashlib.sha256()
    h.update(str(mujoco_lib.resolve()).encode("utf-8"))
    for flag in KTVSBM_FLAGS:
        h.update(flag.encode("utf-8"))
    for name in (*SOURCE_FILES, *HEADER_FILES):
        p = NATIVE / name
        h.update(name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def build_native_accel(build_dir: Path | None = None) -> Path:
    """Compile (or reuse cached) ``liboraclarva_m4_accel`` with KTVSBM flags."""
    import mujoco  # noqa: PLC0415

    compiler = shutil.which("c++")
    if not compiler:
        raise RuntimeError("A C++17 compiler is required for --native-accel")
    directory = Path(build_dir) if build_dir is not None else DEFAULT_BUILD_DIR
    directory.mkdir(parents=True, exist_ok=True)
    home = Path(mujoco.__file__).parent
    lib = next(iter(sorted([*home.glob("libmujoco.*dylib"), *home.glob("libmujoco.so*")])))
    ext = "dylib" if sys.platform == "darwin" else "so"
    shared = directory / f"liboraclarva_m4_accel.{ext}"
    stamp_path = directory / "build_stamp.json"
    fingerprint = _build_fingerprint(lib)

    with (directory / "build.lock").open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if shared.is_file() and stamp_path.is_file():
            try:
                stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
                if stamp.get("fingerprint") == fingerprint:
                    return shared
            except (json.JSONDecodeError, OSError):
                pass

        if sys.platform == "darwin":
            fw = directory / "mujoco.framework/Versions/A"
            fw.mkdir(parents=True, exist_ok=True)
            link = fw / lib.name
            if not link.exists():
                link.symlink_to(lib)

        tmp_shared = directory / f"liboraclarva_m4_accel.tmp.{ext}"
        cmd = [
            compiler,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-fvisibility=hidden",
            "-fvisibility-inlines-hidden",
            "-shared",
            *KTVSBM_FLAGS,
            "-I",
            str(NATIVE),
            "-I",
            str(home / "include"),
            *(str(NATIVE / s) for s in SOURCE_FILES),
            str(lib),
            f"-Wl,-rpath,{home}",
            f"-Wl,-rpath,{directory}",
            "-o",
            str(tmp_shared),
        ]
        subprocess.run(cmd, check=True)
        tmp_shared.replace(shared)
        stamp_path.write_text(json.dumps({"fingerprint": fingerprint, "shared": str(shared)}, indent=2) + "\n")
        return shared


def _load_accel_lib(shared_path: Path) -> ctypes.CDLL:
    resolved = shared_path.resolve()
    lib = _LIB_CACHE.get(resolved)
    if lib is None:
        lib = ctypes.CDLL(str(resolved))
        fn = lib.oraclarva_m4_run_planar_probe
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(_M4BrainSpec),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(_M4ProbeResult),
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        fn.restype = ctypes.c_int
        _LIB_CACHE[resolved] = lib
    return lib


def export_static_bundle(
    bundle_dir: Path,
    params: Mapping[str, Any],
    seeds: Sequence[int] = tuple(range(6)),
) -> Path:
    """Export candidate body/axial/muscles/cast fixtures once for all probes."""
    from export_mobile_axial import export_axial  # noqa: PLC0415
    from export_mobile_body import export_body, reference_body  # noqa: PLC0415
    from export_mobile_cast import export_cast  # noqa: PLC0415
    from export_mobile_muscles import export_muscles  # noqa: PLC0415

    if params.get("transducer_hz") is None:
        raise ValueError("--native-accel requires OrnTransducer (transducer_hz != None)")
    if (params.get("transducer_kw") or {}).get("log_c0") is not None:
        raise ValueError("--native-accel supports only the linear OrnTransducer (log_c0 is None)")

    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    export_axial(bundle_dir / "axial", parameters=params)
    export_body(bundle_dir, reference_body(parameters=params))
    export_muscles(bundle_dir, parameters=params)
    for seed in seeds:
        export_cast(bundle_dir / f"cast_s{int(seed)}", seed=int(seed), parameters=params)
    return bundle_dir


def run_planar_probe(
    bundle_dir: Path,
    seed: int,
    trained_net: Any,
    background_hz: np.ndarray,
    background_mv: float,
    left_orn: np.ndarray,
    right_orn: np.ndarray,
    steer: Mapping[str, np.ndarray],
    groups: Mapping[str, np.ndarray],
    params: Mapping[str, Any],
    *,
    baseline: float,
    gx: float = 0.0,
    gy: float = 0.0,
    duration_s: float = 20.0,
    return_trace: bool = False,
    build_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one closed-loop PlanarLinearField probe in C++ KTVSBM with 0.0 um parity."""
    bp = BrainParams()
    w = trained_net.weights.tocsr()
    n = len(trained_net.skids)
    if w.shape != (n, n) or not 0 < n <= 65536 or w.nnz > 2**32 - 1:
        raise ValueError("unsupported brain graph size")
    w.check_format(full_check=True)
    prob = np.broadcast_to(np.asarray(background_hz, dtype=np.float64), (n,)) * bp.dt_ms / 1000.0
    if not np.isfinite(prob).all() or np.any(prob < 0) or not np.isfinite(w.data).all():
        raise ValueError("invalid probability or weight")
    if not background_mv:
        prob = np.zeros(n, dtype=np.float64)

    indptr = np.ascontiguousarray(w.indptr, dtype=np.uint32)
    indices = np.ascontiguousarray(w.indices, dtype=np.uint16)
    weights = np.ascontiguousarray(w.data, dtype=np.float64)
    bg_prob = np.ascontiguousarray(prob, dtype=np.float64)

    tkw = params.get("transducer_kw") or {}
    if params.get("transducer_hz") is None or tkw.get("log_c0") is not None:
        raise ValueError("--native-accel requires linear OrnTransducer")
    beta = 0.7 if tkw.get("beta") is None else float(tkw["beta"])
    tau_s = 1.0 if tkw.get("tau_s") is None else float(tkw["tau_s"])
    inh_scale = 0.2 if tkw.get("inhibition_scale") is None else float(tkw["inhibition_scale"])

    raw_groups = (
        left_orn,
        right_orn,
        steer["left"],
        steer["right"],
        groups["MDN"],
        groups["dVNC_to_A8_A9"],
        groups["PDM-DN"],
    )
    group_arrays = [np.ascontiguousarray(g, dtype=np.uint32) for g in raw_groups]

    ke, we, fe, zig_r = _ziggurat_tables()
    spec = _M4BrainSpec()
    spec.n_neurons = n
    spec.nnz = int(w.nnz)
    spec.seed = int(seed) % (2**32)
    spec.bg_weight_mv = float(background_mv)
    spec.decay_g = math.exp(-bp.dt_ms / bp.tau_ms)
    spec.indptr = indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
    spec.indices = indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    spec.weights = weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    spec.bg_prob = bg_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    spec.transducer_hz = float(params["transducer_hz"])
    spec.beta = beta
    spec.tau_s = tau_s
    spec.inhibition_scale = inh_scale

    for idx, arr in enumerate(group_arrays):
        spec.group_sizes[idx] = int(arr.size)
        spec.group_ptrs[idx] = (
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            if arr.size
            else ctypes.POINTER(ctypes.c_uint32)()
        )

    mask64 = (1 << 64) - 1
    for side_idx, side_seed in enumerate((int(seed), int(seed) + 7919)):
        st = np.random.PCG64(side_seed).state["state"]
        spec.pcg_state_lo[side_idx] = int(st["state"]) & mask64
        spec.pcg_state_hi[side_idx] = (int(st["state"]) >> 64) & mask64
        spec.pcg_inc_lo[side_idx] = int(st["inc"]) & mask64
        spec.pcg_inc_hi[side_idx] = (int(st["inc"]) >> 64) & mask64

    spec.ke_double = ke.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    spec.we_double = we.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    spec.fe_double = fe.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    spec.ziggurat_exp_r = zig_r

    duration_ms = int(round(float(duration_s) * 1000.0))
    if duration_ms < 1 or abs(duration_ms - float(duration_s) * 1000.0) > 1e-6:
        raise ValueError(f"duration_s must be an integer number of milliseconds, got {duration_s}")

    trace_arr = np.empty((duration_ms, 46), dtype=np.float64) if return_trace else None
    trace_ptr = (
        trace_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if trace_arr is not None
        else ctypes.POINTER(ctypes.c_double)()
    )

    shared_path = build_native_accel(build_dir)
    lib = _load_accel_lib(shared_path)
    result = _M4ProbeResult()
    err_buf = ctypes.create_string_buffer(1024)
    cast_path = Path(bundle_dir) / f"cast_s{int(seed)}"
    rc = lib.oraclarva_m4_run_planar_probe(
        str(bundle_dir).encode("utf-8"),
        str(cast_path).encode("utf-8"),
        ctypes.byref(spec),
        float(baseline),
        float(gx),
        float(gy),
        duration_ms,
        trace_ptr,
        ctypes.byref(result),
        err_buf,
        1024,
    )
    if rc != 0:
        raise RuntimeError(f"C++ probe failed (rc={rc}): {err_buf.value.decode('utf-8', errors='replace')}")

    out = {
        "displacement_y_um": float(result.displacement_y_um),
        "displacement_x_um": float(result.displacement_x_um),
        "pdm_dn_spikes": int(result.pdm_dn_spikes),
        "steering_dn_left": int(result.steering_dn_left),
        "steering_dn_right": int(result.steering_dn_right),
        "cast_steps": int(result.cast_steps),
        "mdn_spikes": int(result.mdn_spikes),
        "forward_dn_spikes": int(result.forward_dn_spikes),
    }
    if trace_arr is not None:
        out["trace"] = trace_arr
    return out
