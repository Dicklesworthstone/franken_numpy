"""Acceptance test suite (AT1, AT2, AT3) for measurable NumPy fallback and the
strict independent execution profile in ``fnp_python``.

Run against an installed wheel or extension module via:
    pytest -v tests/test_execution_profile_acceptance.py
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import weakref

import numpy as np
import pytest

import fnp_python as fnp


def _encode_scalar_or_array(value):
    """Canonical JSON-safe representation of an array/scalar/tuple preserving
    dtype, shape, strides, writeable flag, NaNs, infinities, and signed zeros."""
    if isinstance(value, tuple):
        return {
            "kind": "tuple",
            "items": [_encode_scalar_or_array(item) for item in value],
        }
    if isinstance(value, np.ndarray):
        flat = []
        for elem in np.ravel(value):
            flat.append(_encode_leaf(elem))
        return {
            "kind": "ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "strides": list(value.strides),
            "writeable": bool(value.flags.writeable),
            "values": flat,
        }
    return {
        "kind": "scalar",
        "dtype": str(np.asarray(value).dtype),
        "value": _encode_leaf(value),
    }


def _encode_leaf(elem):
    if isinstance(elem, (bool, np.bool_)):
        return {"t": "bool", "v": bool(elem)}
    if isinstance(elem, (int, np.integer)):
        return {"t": "int", "v": int(elem)}
    if isinstance(elem, (complex, np.complexfloating)):
        return {
            "t": "complex",
            "re": _encode_float(float(elem.real)),
            "im": _encode_float(float(elem.imag)),
        }
    return {"t": "float", "v": _encode_float(float(elem))}


def _encode_float(v: float):
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    if v == 0.0 and math.copysign(1.0, v) < 0:
        return "-0.0"
    return v


def _assert_encoded_close(actual, expected, *, rtol: float = 1e-10, atol: float = 1e-12, check_strides: bool = False):
    assert actual["kind"] == expected["kind"], f"kind mismatch: {actual['kind']} vs {expected['kind']}"
    if actual["kind"] == "tuple":
        assert len(actual["items"]) == len(expected["items"])
        for a_item, e_item in zip(actual["items"], expected["items"]):
            _assert_encoded_close(a_item, e_item, rtol=rtol, atol=atol, check_strides=check_strides)
        return
    assert actual["dtype"] == expected["dtype"], f"dtype mismatch: {actual['dtype']} vs {expected['dtype']}"
    if actual["kind"] == "scalar":
        _assert_leaf_close(actual["value"], expected["value"], rtol=rtol, atol=atol)
        return
    assert actual["shape"] == expected["shape"], f"shape mismatch: {actual['shape']} vs {expected['shape']}"
    if check_strides:
        assert actual["strides"] == expected["strides"], f"strides mismatch: {actual['strides']} vs {expected['strides']}"
    assert actual["writeable"] == expected["writeable"], (
        f"writeable mismatch: {actual['writeable']} vs {expected['writeable']}"
    )
    assert len(actual["values"]) == len(expected["values"])
    for a_v, e_v in zip(actual["values"], expected["values"]):
        _assert_leaf_close(a_v, e_v, rtol=rtol, atol=atol)


def _assert_leaf_close(a, e, *, rtol: float, atol: float):
    assert a["t"] == e["t"], f"leaf type mismatch: {a} vs {e}"
    if a["t"] in ("bool", "int"):
        assert a["v"] == e["v"], f"exact value mismatch: {a['v']} vs {e['v']}"
    elif a["t"] == "complex":
        _assert_float_close(a["re"], e["re"], rtol=rtol, atol=atol)
        _assert_float_close(a["im"], e["im"], rtol=rtol, atol=atol)
    else:
        _assert_float_close(a["v"], e["v"], rtol=rtol, atol=atol)


def _assert_float_close(a, e, *, rtol: float, atol: float):
    if isinstance(a, str) or isinstance(e, str):
        if a == "-0.0" and e == 0.0:
            return
        if e == "-0.0" and a == 0.0:
            return
        assert a == e, f"special float mismatch: {a!r} vs {e!r}"
        return
    assert abs(a - e) <= atol + rtol * abs(e), f"float mismatch: {a} vs {e}"


# ─────────────────────────────────────────────────────────────────────────────
# AT1: Clean wheel + structured workload trace across all 5 categories
# ─────────────────────────────────────────────────────────────────────────────


def test_at1_workload_trace_separates_native_delegated_interchange_unsupported():
    assert fnp.get_execution_profile() == "compat"

    supported = fnp.supported_strict_operations()
    for domain in ("ufunc", "reduction", "broadcasting", "slicing", "linalg", "interchange"):
        assert domain in supported and len(supported[domain]) > 0

    # 1. Observable compatibility mode: native + delegated + interchange all metered separately.
    with fnp.trace_execution("compat", reset=True) as compat_trace:
        # Interchange
        x = fnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=fnp.float64)
        y = fnp.asarray([10.0, 20.0, 30.0, 40.0], dtype=fnp.float64)
        m = fnp.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=fnp.float64)
        rhs = fnp.asarray([1.0, 2.0], dtype=fnp.float64)

        # Representative workloads across all 5 domains
        _ = fnp.add(x, y)
        _ = fnp.sin(x)
        _ = fnp.sum(x)
        _ = fnp.mean(m, axis=1)
        _ = fnp.broadcast_shapes((2, 1), (1, 4))
        _ = fnp.broadcast_to(x, (3, 4))
        _ = fnp.broadcast_arrays(x, np.ones((2, 4)))
        _ = fnp.sliding_window_view(x, 2)
        _ = fnp.flip(m, axis=0)
        _ = fnp.shares_memory(m, m.T)
        _ = fnp.matmul(m, m)
        _ = fnp.linalg.solve(m, rhs)

        # Explicitly unported / delegated calls in compat mode
        _ = fnp.linalg.eig(m)
        _ = fnp.linalg.eigvals(m)
        _ = fnp.packbits(np.array([1, 0, 1, 1], dtype=np.uint8))

    compat_snap = compat_trace.snapshot()
    assert compat_snap["profile"] == "compat"
    assert compat_snap["counts"]["native"] > 0
    assert compat_snap["counts"]["delegated"] >= 3
    assert compat_snap["counts"]["interchange"] > 0
    assert compat_snap["counts"]["unsupported"] == 0
    assert compat_snap["by_operation"]["linalg.eig"]["delegated"] >= 1
    assert compat_snap["by_operation"]["linalg.eigvals"]["delegated"] >= 1
    assert compat_snap["by_operation"]["packbits"]["delegated"] >= 1
    for cat in ("broadcasting", "slicing"):
        assert compat_snap["by_category"][cat]["native"] > 0
        assert compat_snap["by_category"][cat]["delegated"] == 0

    # 2. Strict independent execution profile: all 5 representative domains run natively
    #    with delegated == 0, while unported operations raise UnsupportedOperationError
    #    and are counted separately under unsupported.
    with fnp.trace_execution("strict", reset=True) as strict_trace:
        assert fnp.get_execution_profile() == "strict"

        # Ufunc
        a = fnp.array([1.0, 2.0, 3.0, 4.0], dtype=fnp.float64)
        b = fnp.array([4.0, 3.0, 2.0, 1.0], dtype=fnp.float64)
        u1 = fnp.add(a, b)
        u2 = fnp.multiply(u1, 2.0)
        u3 = fnp.sin(a)
        u4 = fnp.sqrt(a)
        u5 = fnp.arctan2(a, b)
        assert u2.shape == (4,) and u3.shape == (4,) and u4.shape == (4,) and u5.shape == (4,)

        # Reduction
        r1 = fnp.sum(u2)
        r2 = fnp.mean(u2)
        r3 = fnp.prod(a)
        r4 = fnp.std(a, ddof=1)
        r5 = fnp.add.reduce(a)
        assert float(r1) == pytest.approx(40.0)
        assert float(r2) == pytest.approx(10.0)
        assert float(r3) == pytest.approx(24.0)
        assert float(r5) == pytest.approx(10.0)
        assert float(r4) > 0.0

        # Broadcasting
        bs = fnp.broadcast_shapes((2, 1, 3), (4, 3))
        assert bs == (2, 4, 3)
        bt = fnp.broadcast_to(a, (3, 4))
        ba0, ba1 = fnp.broadcast_arrays(a, fnp.ones((3, 1)))
        assert bt.shape == (3, 4) and ba0.shape == (3, 4) and ba1.shape == (3, 4)

        # Slicing & views
        mat = fnp.reshape(fnp.arange(12.0), (3, 4))
        sw = fnp.sliding_window_view(mat, (2, 2))
        fl = fnp.flip(mat, axis=1)
        tr = fnp.transpose(mat)
        tk = fnp.take(mat, [0, 3, 2], axis=1)
        assert sw.shape == (2, 3, 2, 2)
        assert fl.shape == (3, 4)
        assert tr.shape == (4, 3)
        assert tk.shape == (3, 3)
        assert fnp.shares_memory(mat, fl) is True
        assert fnp.may_share_memory(mat, tr) is True

        # Linear algebra
        spd = fnp.array([[4.0, 1.0], [1.0, 3.0]], dtype=fnp.float64)
        rhs = fnp.array([1.0, 2.0], dtype=fnp.float64)
        _ = fnp.matmul(spd, spd)
        _ = fnp.dot(spd, rhs)
        _ = fnp.linalg.solve(spd, rhs)
        _ = fnp.linalg.inv(spd)
        _ = fnp.linalg.det(spd)
        _ = fnp.linalg.slogdet(spd)
        _ = fnp.linalg.cholesky(spd)
        _ = fnp.linalg.qr(spd)
        _ = fnp.linalg.svd(spd)
        _ = fnp.linalg.svdvals(spd)
        _ = fnp.linalg.eigh(spd)
        _ = fnp.linalg.eigvalsh(spd)
        _ = fnp.linalg.norm(rhs)
        _ = fnp.linalg.pinv(spd)
        _ = fnp.linalg.matrix_rank(spd)
        _ = fnp.linalg.lstsq(spd, rhs)

        # Unported operations MUST explicitly refuse with UnsupportedOperationError
        refused_calls = [
            ("linalg.eig", lambda: fnp.linalg.eig(spd)),
            ("linalg.eigvals", lambda: fnp.linalg.eigvals(spd)),
            ("linalg.tensorsolve", lambda: fnp.linalg.tensorsolve(spd, rhs)),
            ("packbits", lambda: fnp.packbits(np.array([1, 0, 1], dtype=np.uint8))),
            ("add.outer", lambda: fnp.add.outer(a, b)),
            ("fromfunction", lambda: fnp.fromfunction(lambda i: i, (3,))),
        ]
        for expected_op, fn in refused_calls:
            with pytest.raises(fnp.UnsupportedOperationError) as exc_info:
                fn()
            err = exc_info.value
            assert isinstance(err, NotImplementedError)
            assert err.profile == "strict"
            assert err.operation == expected_op
            assert isinstance(err.category, str) and len(err.category) > 0
            assert isinstance(err.reason, str) and len(err.reason) > 0

    strict_snap = strict_trace.snapshot()
    assert strict_snap["profile"] == "strict"
    assert strict_snap["counts"]["delegated"] == 0, f"strict leaked delegation: {strict_snap}"
    assert strict_snap["counts"]["native"] >= 30
    assert strict_snap["counts"]["interchange"] > 0
    assert strict_snap["counts"]["unsupported"] == len(refused_calls)
    for cat in ("ufunc", "reduction", "broadcasting", "slicing", "linalg"):
        assert strict_snap["by_category"][cat]["native"] > 0
        assert strict_snap["by_category"][cat]["delegated"] == 0
    # Context manager restores previous profile on exit while preserving frozen trace snapshots.
    assert fnp.get_execution_profile() == "compat"
    assert compat_trace.snapshot()["profile"] == "compat"
    assert compat_trace.snapshot()["counts"]["delegated"] >= 3
    assert strict_trace.profile == "strict"


def test_at1_env_var_execution_profile_fails_closed():
    def run_with_env(val):
        env = dict(os.environ)
        env.pop("FNP_EXECUTION_PROFILE", None)
        if val is not None:
            env["FNP_EXECUTION_PROFILE"] = val
        code = "import fnp_python as fnp; print(fnp.get_execution_profile())"
        return subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
        )

    for val, expected in [(None, "compat"), ("", "compat"), ("compat", "compat"), ("strict", "strict")]:
        proc = run_with_env(val)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == expected

    bad = run_with_env("strictish")
    assert bad.returncode != 0
    assert "FNP_EXECUTION_PROFILE" in bad.stderr


# ─────────────────────────────────────────────────────────────────────────────
# AT2: Strict profile with blocked reference NumPy vs separate-process NumPy
# ─────────────────────────────────────────────────────────────────────────────

_SEPARATE_ORACLE_SCRIPT = r"""
import json, math, numpy as np

def enc_float(v):
    if math.isnan(v): return "nan"
    if math.isinf(v): return "+inf" if v > 0 else "-inf"
    if v == 0.0 and math.copysign(1.0, v) < 0: return "-0.0"
    return v

def enc_leaf(e):
    if isinstance(e, (bool, np.bool_)): return {"t": "bool", "v": bool(e)}
    if isinstance(e, (int, np.integer)): return {"t": "int", "v": int(e)}
    if isinstance(e, (complex, np.complexfloating)):
        return {"t": "complex", "re": enc_float(float(e.real)), "im": enc_float(float(e.imag))}
    return {"t": "float", "v": enc_float(float(e))}

def enc(v):
    if isinstance(v, tuple):
        return {"kind": "tuple", "items": [enc(x) for x in v]}
    if isinstance(v, np.ndarray):
        return {
            "kind": "ndarray",
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "strides": list(v.strides),
            "writeable": bool(v.flags.writeable),
            "values": [enc_leaf(x) for x in np.ravel(v)],
        }
    return {"kind": "scalar", "dtype": str(np.asarray(v).dtype), "value": enc_leaf(v)}

def capture(fn):
    try:
        return {"ok": True, "val": enc(fn())}
    except Exception as exc:
        return {"ok": False, "err": type(exc).__name__}

a_f64 = np.array([[1.0, -2.5, 3.0, np.nan], [0.0, -0.0, np.inf, 4.0]], dtype=np.float64)
b_f64 = np.array([2.0, -1.0, 0.5, 2.0], dtype=np.float64)
a_i16 = np.array([1, -2, 3, 4], dtype=np.int16)
a_u8 = np.array([10, 20, 30, 40], dtype=np.uint8)
a_f32 = np.array([1.25, -2.5, 3.75, 0.5], dtype=np.float32)
a_rev = np.arange(12.0, dtype=np.float64).reshape(3, 4)[::-1, ::-2]
spd = np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 4.0]], dtype=np.float64)
rhs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
rhs2 = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, -1.0]], dtype=np.float64)
rect = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], dtype=np.float64)
rect_b = np.array([1.0, 2.0, 3.0], dtype=np.float64)
sing = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
scaled_diag = np.diag([1e10, 1.0, 1e-10])
out_target = np.zeros((2, 4), dtype=np.float64)
np.add(a_f64, b_f64, out=out_target)
overlap_arr = np.arange(10.0, dtype=np.float64)
np.add(overlap_arr[:-1], overlap_arr[1:], out=overlap_arr[1:])

cases = {
    "ufunc_add_bcast_nan": capture(lambda: np.add(a_f64, b_f64)),
    "ufunc_mul_neg_stride": capture(lambda: np.multiply(a_rev, np.array([2.0, -3.0]))),
    "ufunc_nep50_f32_weak": capture(lambda: np.add(a_f32, 1.5)),
    "ufunc_nep50_i16_weak": capture(lambda: np.add(a_i16, 5)),
    "ufunc_promo_i16_u8": capture(lambda: np.add(a_i16, a_u8)),
    "ufunc_promo_i16_f32": capture(lambda: np.multiply(a_i16, a_f32)),
    "ufunc_sin_f64": capture(lambda: np.sin(b_f64)),
    "ufunc_exp_f32": capture(lambda: np.exp(a_f32)),
    "ufunc_arctan2": capture(lambda: np.arctan2(b_f64, np.array([1.0, 1.0, -1.0, -1.0]))),
    "ufunc_out_target": capture(lambda: out_target),
    "ufunc_overlap_out": capture(lambda: overlap_arr),
    "red_sum_axis0": capture(lambda: np.sum(a_f64, axis=0)),
    "red_sum_axis1_kd": capture(lambda: np.sum(a_rev, axis=1, keepdims=True)),
    "red_mean_f32": capture(lambda: np.mean(a_f32)),
    "red_std_ddof1": capture(lambda: np.std(b_f64, ddof=1)),
    "red_var_axis0": capture(lambda: np.var(a_rev, axis=0)),
    "red_prod_i16": capture(lambda: np.prod(a_i16)),
    "red_min_nan": capture(lambda: np.min(a_f64, axis=1)),
    "red_max_rev": capture(lambda: np.max(a_rev, axis=0)),
    "red_argmin_nan": capture(lambda: np.argmin(a_f64, axis=1)),
    "red_argmax_rev": capture(lambda: np.argmax(a_rev, axis=1)),
    "red_cumsum_axis1": capture(lambda: np.cumsum(a_rev, axis=1)),
    "red_add_reduce": capture(lambda: np.add.reduce(a_rev, axis=0)),
    "bcast_to_strides": capture(lambda: np.broadcast_to(b_f64, (3, 4))),
    "bcast_arrays": capture(lambda: np.broadcast_arrays(a_i16.reshape(4, 1), a_f32.reshape(1, 4))),
    "slice_sliding_window": capture(lambda: np.lib.stride_tricks.sliding_window_view(a_rev, (2, 2))),
    "slice_flip_axis0": capture(lambda: np.flip(a_rev, axis=0)),
    "slice_transpose": capture(lambda: np.transpose(a_rev)),
    "slice_take_axis1": capture(lambda: np.take(a_rev, [1, 0, -1], axis=1)),
    "linalg_matmul": capture(lambda: np.matmul(spd, rhs2)),
    "linalg_dot_1d": capture(lambda: np.dot(rhs, rhs)),
    "linalg_solve_1d": capture(lambda: np.linalg.solve(spd, rhs)),
    "linalg_solve_2d": capture(lambda: np.linalg.solve(spd, rhs2)),
    "linalg_inv": capture(lambda: np.linalg.inv(spd)),
    "linalg_det_spd": capture(lambda: np.linalg.det(spd)),
    "linalg_det_scaled": capture(lambda: np.linalg.det(scaled_diag)),
    "linalg_slogdet": capture(lambda: tuple(np.linalg.slogdet(spd))),
    "linalg_cholesky_L": capture(lambda: np.linalg.cholesky(spd)),
    "linalg_cholesky_U": capture(lambda: np.linalg.cholesky(spd, upper=True)),
    "linalg_svdvals": capture(lambda: np.linalg.svdvals(rect)),
    "linalg_eigvalsh": capture(lambda: np.linalg.eigvalsh(spd)),
    "linalg_norm_fro": capture(lambda: np.linalg.norm(spd)),
    "linalg_norm_l1_ax0": capture(lambda: np.linalg.norm(spd, ord=1, axis=0)),
    "linalg_pinv": capture(lambda: np.linalg.pinv(rect)),
    "linalg_rank_full": capture(lambda: np.linalg.matrix_rank(spd)),
    "linalg_rank_sing": capture(lambda: np.linalg.matrix_rank(sing)),
    "linalg_lstsq_x": capture(lambda: np.linalg.lstsq(rect, rect_b, rcond=None)[0]),
    # Error-class parity
    "err_axis_oob": capture(lambda: np.sum(b_f64, axis=5)),
    "err_empty_min": capture(lambda: np.min(np.array([], dtype=np.float64))),
    "err_bcast_mismatch": capture(lambda: np.add(np.ones((2, 3)), np.ones((2, 4)))),
    "err_singular_solve": capture(lambda: np.linalg.solve(sing, np.array([1.0, 2.0]))),
    "err_non_spd_cholesky": capture(lambda: np.linalg.cholesky(np.array([[-1.0, 0.0], [0.0, 1.0]]))),
    "err_readonly_out": capture(lambda: np.add(b_f64, b_f64, out=np.broadcast_to(b_f64, (4,)))),
}
print(json.dumps({"numpy_version": np.__version__, "cases": cases}))
"""


def test_at2_strict_profile_blocked_numpy_matches_separate_process_oracle(monkeypatch):
    # 1. Obtain ground truth from a completely separate clean Python subprocess running pinned NumPy.
    oracle_proc = subprocess.run(
        [sys.executable, "-c", _SEPARATE_ORACLE_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
    )
    oracle = json.loads(oracle_proc.stdout)
    expected_cases = oracle["cases"]

    # Pre-construct input arrays BEFORE poisoning computational numpy entry points.
    a_f64 = np.array([[1.0, -2.5, 3.0, np.nan], [0.0, -0.0, np.inf, 4.0]], dtype=np.float64)
    b_f64 = np.array([2.0, -1.0, 0.5, 2.0], dtype=np.float64)
    a_i16 = np.array([1, -2, 3, 4], dtype=np.int16)
    a_u8 = np.array([10, 20, 30, 40], dtype=np.uint8)
    a_f32 = np.array([1.25, -2.5, 3.75, 0.5], dtype=np.float32)
    a_rev = np.arange(12.0, dtype=np.float64).reshape(3, 4)[::-1, ::-2]
    mul_rhs = np.array([2.0, -3.0], dtype=np.float64)
    atan_rhs = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    spd = np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 4.0]], dtype=np.float64)
    rhs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    rhs2 = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, -1.0]], dtype=np.float64)
    rect = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], dtype=np.float64)
    rect_b = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    sing = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    sing_b = np.array([1.0, 2.0], dtype=np.float64)
    non_spd = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    scaled_diag = np.diag([1e10, 1.0, 1e-10])
    empty_f64 = np.array([], dtype=np.float64)
    ones_23 = np.ones((2, 3), dtype=np.float64)
    ones_24 = np.ones((2, 4), dtype=np.float64)
    out_target = np.zeros((2, 4), dtype=np.float64)
    overlap_arr = np.arange(10.0, dtype=np.float64)
    bcast_ro = np.broadcast_to(b_f64, (4,))
    i16_col = a_i16.reshape(4, 1)
    f32_row = a_f32.reshape(1, 4)

    # 2. Poison ALL computational NumPy entry points in-process so any accidental
    #    computational delegation immediately crashes the test!
    poison_hits = []

    def make_poison(qualname: str):
        def _poison(*_args, **_kwargs):
            poison_hits.append(qualname)
            raise AssertionError(f"BLOCKED computational NumPy call in strict mode: {qualname}")

        return _poison

    top_level_compute = [
        "add", "subtract", "multiply", "divide", "floor_divide", "remainder", "power",
        "maximum", "minimum", "sin", "cos", "exp", "log", "sqrt", "abs", "absolute",
        "arctan2", "hypot", "invert", "sum", "mean", "prod", "min", "max", "std", "var",
        "argmin", "argmax", "all", "any", "cumsum", "cumprod", "broadcast_to",
        "broadcast_arrays", "broadcast_shapes", "flip", "flipud", "fliplr", "transpose",
        "swapaxes", "moveaxis", "rollaxis", "squeeze", "expand_dims", "reshape", "take",
        "may_share_memory", "shares_memory", "matmul", "dot", "vdot", "zeros", "ones",
        "arange", "linspace", "eye", "identity", "full", "packbits",
    ]
    for name in top_level_compute:
        if hasattr(np, name):
            monkeypatch.setattr(np, name, make_poison(f"numpy.{name}"))

    for name in (
        "solve", "inv", "det", "slogdet", "cholesky", "qr", "svd", "svdvals",
        "eigh", "eigvalsh", "norm", "pinv", "matrix_rank", "lstsq", "eig", "eigvals",
    ):
        monkeypatch.setattr(np.linalg, name, make_poison(f"numpy.linalg.{name}"))

    for name in ("sliding_window_view", "as_strided"):
        monkeypatch.setattr(
            np.lib.stride_tricks, name, make_poison(f"numpy.lib.stride_tricks.{name}")
        )

    # 3. Execute every case under fnp strict execution profile with tracing enabled.
    def run_fnp(fn):
        try:
            return {"ok": True, "val": _encode_scalar_or_array(fn())}
        except Exception as exc:
            return {"ok": False, "err": type(exc).__name__}

    with fnp.trace_execution("strict", reset=True) as strict_trace:
        fnp.add(a_f64, b_f64, out=out_target)
        fnp.add(overlap_arr[:-1], overlap_arr[1:], out=overlap_arr[1:])

        actual_cases = {
            "ufunc_add_bcast_nan": run_fnp(lambda: fnp.add(a_f64, b_f64)),
            "ufunc_mul_neg_stride": run_fnp(lambda: fnp.multiply(a_rev, mul_rhs)),
            "ufunc_nep50_f32_weak": run_fnp(lambda: fnp.add(a_f32, 1.5)),
            "ufunc_nep50_i16_weak": run_fnp(lambda: fnp.add(a_i16, 5)),
            "ufunc_promo_i16_u8": run_fnp(lambda: fnp.add(a_i16, a_u8)),
            "ufunc_promo_i16_f32": run_fnp(lambda: fnp.multiply(a_i16, a_f32)),
            "ufunc_sin_f64": run_fnp(lambda: fnp.sin(b_f64)),
            "ufunc_exp_f32": run_fnp(lambda: fnp.exp(a_f32)),
            "ufunc_arctan2": run_fnp(lambda: fnp.arctan2(b_f64, atan_rhs)),
            "ufunc_out_target": run_fnp(lambda: out_target),
            "ufunc_overlap_out": run_fnp(lambda: overlap_arr),
            "red_sum_axis0": run_fnp(lambda: fnp.sum(a_f64, axis=0)),
            "red_sum_axis1_kd": run_fnp(lambda: fnp.sum(a_rev, axis=1, keepdims=True)),
            "red_mean_f32": run_fnp(lambda: fnp.mean(a_f32)),
            "red_std_ddof1": run_fnp(lambda: fnp.std(b_f64, ddof=1)),
            "red_var_axis0": run_fnp(lambda: fnp.var(a_rev, axis=0)),
            "red_prod_i16": run_fnp(lambda: fnp.prod(a_i16)),
            "red_min_nan": run_fnp(lambda: fnp.min(a_f64, axis=1)),
            "red_max_rev": run_fnp(lambda: fnp.max(a_rev, axis=0)),
            "red_argmin_nan": run_fnp(lambda: fnp.argmin(a_f64, axis=1)),
            "red_argmax_rev": run_fnp(lambda: fnp.argmax(a_rev, axis=1)),
            "red_cumsum_axis1": run_fnp(lambda: fnp.cumsum(a_rev, axis=1)),
            "red_add_reduce": run_fnp(lambda: fnp.add.reduce(a_rev, axis=0)),
            "bcast_to_strides": run_fnp(lambda: fnp.broadcast_to(b_f64, (3, 4))),
            "bcast_arrays": run_fnp(lambda: fnp.broadcast_arrays(i16_col, f32_row)),
            "slice_sliding_window": run_fnp(lambda: fnp.sliding_window_view(a_rev, (2, 2))),
            "slice_flip_axis0": run_fnp(lambda: fnp.flip(a_rev, axis=0)),
            "slice_transpose": run_fnp(lambda: fnp.transpose(a_rev)),
            "slice_take_axis1": run_fnp(lambda: fnp.take(a_rev, [1, 0, -1], axis=1)),
            "linalg_matmul": run_fnp(lambda: fnp.matmul(spd, rhs2)),
            "linalg_dot_1d": run_fnp(lambda: fnp.dot(rhs, rhs)),
            "linalg_solve_1d": run_fnp(lambda: fnp.linalg.solve(spd, rhs)),
            "linalg_solve_2d": run_fnp(lambda: fnp.linalg.solve(spd, rhs2)),
            "linalg_inv": run_fnp(lambda: fnp.linalg.inv(spd)),
            "linalg_det_spd": run_fnp(lambda: fnp.linalg.det(spd)),
            "linalg_det_scaled": run_fnp(lambda: fnp.linalg.det(scaled_diag)),
            "linalg_slogdet": run_fnp(lambda: tuple(fnp.linalg.slogdet(spd))),
            "linalg_cholesky_L": run_fnp(lambda: fnp.linalg.cholesky(spd)),
            "linalg_cholesky_U": run_fnp(lambda: fnp.linalg.cholesky(spd, upper=True)),
            "linalg_svdvals": run_fnp(lambda: fnp.linalg.svdvals(rect)),
            "linalg_eigvalsh": run_fnp(lambda: fnp.linalg.eigvalsh(spd)),
            "linalg_norm_fro": run_fnp(lambda: fnp.linalg.norm(spd)),
            "linalg_norm_l1_ax0": run_fnp(lambda: fnp.linalg.norm(spd, ord=1, axis=0)),
            "linalg_pinv": run_fnp(lambda: fnp.linalg.pinv(rect)),
            "linalg_rank_full": run_fnp(lambda: fnp.linalg.matrix_rank(spd)),
            "linalg_rank_sing": run_fnp(lambda: fnp.linalg.matrix_rank(sing)),
            "linalg_lstsq_x": run_fnp(lambda: fnp.linalg.lstsq(rect, rect_b, rcond=None)[0]),
            # Error-class parity
            "err_axis_oob": run_fnp(lambda: fnp.sum(b_f64, axis=5)),
            "err_empty_min": run_fnp(lambda: fnp.min(empty_f64)),
            "err_bcast_mismatch": run_fnp(lambda: fnp.add(ones_23, ones_24)),
            "err_singular_solve": run_fnp(lambda: fnp.linalg.solve(sing, sing_b)),
            "err_non_spd_cholesky": run_fnp(lambda: fnp.linalg.cholesky(non_spd)),
            "err_readonly_out": run_fnp(lambda: fnp.add(b_f64, b_f64, out=bcast_ro)),
        }

        # Verify QR & SVD & EIGH reconstruction invariants directly in strict mode (sign-invariant).
        q, r = fnp.linalg.qr(rect)
        u, s, vh = fnp.linalg.svd(rect, full_matrices=False)
        w, v = fnp.linalg.eigh(spd)
        recon_qr = fnp.matmul(q, r)
        recon_svd = fnp.matmul(fnp.multiply(u, s), vh)
        recon_eigh = fnp.matmul(fnp.multiply(v, w), fnp.transpose(v))
        assert float(fnp.max(fnp.abs(fnp.subtract(recon_qr, rect)))) < 1e-11
        assert float(fnp.max(fnp.abs(fnp.subtract(recon_svd, rect)))) < 1e-11
        assert float(fnp.max(fnp.abs(fnp.subtract(recon_eigh, spd)))) < 1e-11

    snap = strict_trace.snapshot()
    assert snap["profile"] == "strict"
    assert poison_hits == [], f"Poisoned NumPy functions were called: {poison_hits}"
    assert snap["counts"]["delegated"] == 0, f"Strict profile recorded delegation: {snap}"
    assert snap["counts"]["native"] >= 50

    stride_checked = {
        "bcast_to_strides",
        "bcast_arrays",
        "slice_sliding_window",
        "slice_flip_axis0",
        "slice_transpose",
    }
    for name, expected in expected_cases.items():
        actual = actual_cases[name]
        assert actual["ok"] == expected["ok"], f"{name}: ok mismatch {actual} vs {expected}"
        if not expected["ok"]:
            assert actual["err"] == expected["err"], f"{name}: error mismatch {actual} vs {expected}"
        else:
            rtol = 1e-5 if actual["val"].get("dtype") == "float32" else 1e-10
            atol = 1e-6 if actual["val"].get("dtype") == "float32" else 1e-11
            _assert_encoded_close(
                actual["val"],
                expected["val"],
                rtol=rtol,
                atol=atol,
                check_strides=(name in stride_checked),
            )


# ─────────────────────────────────────────────────────────────────────────────
# AT3: Negative strides, non-contiguous views, read-only, overlapping buffers,
#      bounds rejection, and owner destruction
# ─────────────────────────────────────────────────────────────────────────────


def test_at3_negative_strides_and_non_contiguous_views():
    with fnp.trace_execution("strict", reset=True) as trace:
        base = np.arange(24.0, dtype=np.float64).reshape(4, 6)
        rev = base[::-1, ::-2]
        trans = base.T
        strided = base[::2, 1::2]

        # Zero-copy views preserve exact strides and share memory with base.
        fl = fnp.flip(rev, axis=0)
        assert fl.strides == np.flip(rev, axis=0).strides
        assert fnp.shares_memory(base, fl) is True
        assert np.array_equal(fl, np.flip(rev, axis=0))

        sw = fnp.sliding_window_view(rev, (2, 2))
        ref_sw = np.lib.stride_tricks.sliding_window_view(rev, (2, 2))
        assert sw.shape == ref_sw.shape
        assert sw.strides == ref_sw.strides
        assert sw.flags.writeable is False
        assert fnp.shares_memory(base, sw) is True
        assert np.array_equal(sw, ref_sw)

        # Arithmetic and reductions on negative-strided and transposed views match NumPy.
        assert np.allclose(fnp.add(rev, 1.5), np.add(rev, 1.5))
        assert np.allclose(fnp.sum(trans, axis=1), np.sum(trans, axis=1))
        assert np.allclose(fnp.mean(strided, axis=0), np.mean(strided, axis=0))
        assert np.allclose(fnp.matmul(strided, strided.T), np.matmul(strided, strided.T))

    assert trace.snapshot()["counts"]["delegated"] == 0


def test_at3_readonly_monotonicity_and_write_rejection():
    with fnp.trace_execution("strict", reset=True) as trace:
        ro = np.arange(8.0, dtype=np.float64)
        ro.flags.writeable = False
        orig_snapshot = ro.copy()

        # broadcast_to is always read-only even from a writeable base.
        w = np.arange(4.0, dtype=np.float64)
        bt = fnp.broadcast_to(w, (3, 4))
        assert bt.flags.writeable is False
        with pytest.raises(ValueError):
            fnp.add(bt, 1.0, out=bt)

        # Read-only monotonicity: writeable=True MUST NEVER upgrade a read-only source!
        sw_ro = fnp.sliding_window_view(ro, 3, writeable=True)
        assert sw_ro.flags.writeable is False
        as_ro = fnp.as_strided(ro, shape=(4,), strides=(ro.strides[0] * 2,), writeable=True)
        assert as_ro.flags.writeable is False
        fl_ro = fnp.flip(ro)
        assert fl_ro.flags.writeable is False
        tr_ro = fnp.transpose(ro.reshape(2, 4))
        assert tr_ro.flags.writeable is False
        ba_ro, _ = fnp.broadcast_arrays(ro, np.ones((2, 8)))
        assert ba_ro.flags.writeable is False

        # out= targeting any read-only buffer cleanly raises ValueError without mutating memory.
        with pytest.raises(ValueError):
            fnp.add(ro, ro, out=ro)
        with pytest.raises(ValueError):
            fnp.sin(ro, out=ro)
        with pytest.raises(ValueError):
            fnp.sum(np.ones((8, 2)), axis=1, out=ro)
        assert np.array_equal(ro, orig_snapshot)

    assert trace.snapshot()["counts"]["delegated"] == 0


def test_at3_overlapping_buffers_and_bounds_rejection():
    with fnp.trace_execution("strict", reset=True) as trace:
        # 1. Forward overlap: a[1:] = a[:-1] + a[1:]
        a_fnp = np.arange(12.0, dtype=np.float64)
        a_ref = a_fnp.copy()
        fnp.add(a_fnp[:-1], a_fnp[1:], out=a_fnp[1:])
        np.add(a_ref[:-1], a_ref[1:], out=a_ref[1:])
        assert np.array_equal(a_fnp, a_ref)

        # 2. Backward overlap: a[:-1] = a[1:] + a[:-1]
        b_fnp = np.arange(12.0, dtype=np.float64)
        b_ref = b_fnp.copy()
        fnp.subtract(b_fnp[1:], b_fnp[:-1], out=b_fnp[:-1])
        np.subtract(b_ref[1:], b_ref[:-1], out=b_ref[:-1])
        assert np.array_equal(b_fnp, b_ref)

        # 3. Reversed self-overlap: a = a + a[::-1]
        c_fnp = np.arange(11.0, dtype=np.float64)
        c_ref = c_fnp.copy()
        fnp.add(c_fnp, c_fnp[::-1], out=c_fnp)
        np.add(c_ref, c_ref[::-1], out=c_ref)
        assert np.array_equal(c_fnp, c_ref)

        # 4. Transposed self-overlap: m = m * m.T
        m_fnp = np.arange(16.0, dtype=np.float64).reshape(4, 4)
        m_ref = m_fnp.copy()
        fnp.multiply(m_fnp, m_fnp.T, out=m_fnp)
        np.multiply(m_ref, m_ref.T, out=m_ref)
        assert np.array_equal(m_fnp, m_ref)

        # 5. Interleaved disjoint strided slices vs overlapping views.
        arr = np.arange(16, dtype=np.int64)
        even = arr[::2]
        odd = arr[1::2]
        assert fnp.may_share_memory(even, odd) is True
        assert fnp.shares_memory(even, odd) is False
        assert fnp.shares_memory(arr, arr[::-1]) is True

        # 6. Out-of-bounds / invalid as_strided requests MUST be cleanly rejected (no UB!).
        small = np.arange(6, dtype=np.int64)
        with pytest.raises(ValueError):
            fnp.as_strided(small, shape=(10,), strides=(small.strides[0],))
        with pytest.raises(ValueError):
            fnp.as_strided(small, shape=(4,), strides=(-small.strides[0],))
        with pytest.raises(ValueError):
            fnp.as_strided(small, shape=(-2,), strides=(8,))
        with pytest.raises(ValueError):
            fnp.as_strided(small, shape=(2, 2), strides=(8,))

    assert trace.snapshot()["counts"]["delegated"] == 0


def test_at3_owner_destruction_preserves_view_lifetime_without_leaks():
    class TrackedOwner(np.ndarray):
        pass

    with fnp.trace_execution("strict", reset=True) as trace:
        # Plain ndarray owner + chained views (flip -> broadcast_to -> sliding_window_view).
        owner = np.arange(16, dtype=np.int64)
        expected_owner = owner.copy()

        v_flip = fnp.flip(owner)
        v_win = fnp.sliding_window_view(v_flip, 4)
        v_bcast = fnp.broadcast_to(v_win, (2, 13, 4))
        v_strided = fnp.as_strided(owner, shape=(4, 4), strides=(32, 8), writeable=True)

        # While any zero-copy view is alive, NumPy MUST refuse in-place resize of owner.
        with pytest.raises(ValueError):
            owner.resize((100,))

        # Mutating through writeable zero-copy strided view is visible in all aliased views
        # (proving no silent semantics-changing copy occurred!).
        v_strided[0, 0] = 999
        assert owner[0] == 999
        assert v_flip[-1] == 999
        assert v_win[-1, -1] == 999
        assert v_bcast[1, -1, -1] == 999

        # Restore sentinel and drop original owner + intermediate views, force GC & heap churn.
        v_strided[0, 0] = expected_owner[0]
        expected_bcast = np.broadcast_to(
            np.lib.stride_tricks.sliding_window_view(expected_owner[::-1], 4),
            (2, 13, 4),
        ).copy()

        del owner
        del v_flip
        del v_win
        del v_strided
        gc.collect()
        _churn = [np.full(4096, i, dtype=np.int64) for i in range(16)]
        del _churn
        gc.collect()

        # Surviving chained view MUST still hold live memory matching expected values.
        assert v_bcast.shape == (2, 13, 4)
        assert v_bcast.flags.writeable is False
        assert np.array_equal(v_bcast, expected_bcast)

        # Verify weakref lifetime on a weakrefable root owner (`tracked.base is None`):
        tracked = TrackedOwner((8,), dtype=np.int64)
        tracked[:] = np.arange(8, dtype=np.int64)
        assert tracked.base is None
        wref = weakref.ref(tracked)
        derived = fnp.as_strided(tracked, shape=(4,), strides=(16,))
        del tracked
        gc.collect()
        assert wref() is not None, "owner was prematurely freed while derived view is alive!"
        assert np.array_equal(derived, np.array([0, 2, 4, 6], dtype=np.int64))

        del derived
        del v_bcast
        gc.collect()
        assert wref() is None, "owner leaked after all derived views were deleted!"

    assert trace.snapshot()["counts"]["delegated"] == 0
