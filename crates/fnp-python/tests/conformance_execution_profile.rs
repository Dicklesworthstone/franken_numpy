//! Conformance and acceptance test shard (AT1, AT2, AT3) for measurable NumPy
//! fallback and the strict independent execution profile (`FNP_EXECUTION_PROFILE`,
//! `set_execution_profile`, `execution_profile`, `trace_execution`,
//! `get_execution_trace`, `reset_execution_trace`, `UnsupportedOperationError`).

mod support;

fn run_python(body: String) -> Result<String, String> {
    let script = support::fnp_script(body);
    let output = support::python_command()
        .args(["-c", &script])
        .output()
        .map_err(|error| format!("python should be available: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "python failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[test]
fn fnp_execution_profile_env_var_fails_closed_on_unknown_value() -> Result<(), String> {
    let result = run_python(
        r#"
import os, subprocess, sys
loader = (
    "import importlib.machinery, importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location('fnp_python', sys.argv[1], "
    "loader=importlib.machinery.ExtensionFileLoader('fnp_python', sys.argv[1]))\n"
    "m = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(m)\n"
    "print(m.get_execution_profile())\n"
)
def run(value):
    env = dict(os.environ)
    env.pop("FNP_EXECUTION_PROFILE", None)
    if value is not None:
        env["FNP_EXECUTION_PROFILE"] = value
    p = subprocess.run([sys.executable, "-c", loader, spec.origin], env=env,
                       capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr

for value in (None, "", "   ", "compat", "strict", " strict "):
    rc, out, _ = run(value)
    print(f"{value!r} rc={rc} profile={out}")
for value in ("strictish", "STRICT", "1"):
    rc, _, err = run(value)
    print(f"{value!r} rc={rc} named={'FNP_EXECUTION_PROFILE' in err}")
"#
        .into(),
    )?;
    let expected = "\
None rc=0 profile=compat
'' rc=0 profile=compat
'   ' rc=0 profile=compat
'compat' rc=0 profile=compat
'strict' rc=0 profile=strict
' strict ' rc=0 profile=strict
'strictish' rc=1 named=True
'STRICT' rc=1 named=True
'1' rc=1 named=True";
    assert_eq!(result, expected, "FNP_EXECUTION_PROFILE handling drifted");
    Ok(())
}

#[test]
fn default_compat_mode_preserves_surface_identity_and_trace_restores_it() -> Result<(), String> {
    let result = run_python(
        r#"
assert fnp.get_execution_profile() == "compat"
assert fnp.reshape is np.reshape
assert fnp.packbits is np.packbits

with fnp.trace_execution("compat", reset=True) as tr:
    assert fnp.packbits is not np.packbits
    out = fnp.packbits(np.array([1, 0, 1, 1], dtype=np.uint8))
    assert out.shape == (1,)
snap = tr.snapshot()
assert snap["counts"]["delegated"] >= 1
assert snap["by_operation"]["packbits"]["delegated"] >= 1

# Restored on exit
assert fnp.reshape is np.reshape
assert fnp.packbits is np.packbits

with fnp.execution_profile("strict"):
    assert fnp.get_execution_profile() == "strict"
    assert fnp.reshape is not np.reshape
    assert fnp.packbits is not np.packbits
    r = fnp.reshape(np.arange(6), (2, 3))
    assert r.shape == (2, 3)

assert fnp.get_execution_profile() == "compat"
assert fnp.reshape is np.reshape
assert fnp.packbits is np.packbits
print("IDENTITY_OK")
"#
        .into(),
    )?;
    assert_eq!(result, "IDENTITY_OK");
    Ok(())
}

#[test]
fn at1_workload_trace_separates_native_delegated_interchange_and_unsupported() -> Result<(), String>
{
    let result = run_python(
        r#"
# Observable compat mode trace
with fnp.trace_execution("compat", reset=True) as compat_tr:
    x = fnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=fnp.float64)
    y = fnp.asarray([10.0, 20.0, 30.0, 40.0], dtype=fnp.float64)
    m = fnp.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=fnp.float64)
    rhs = fnp.asarray([1.0, 2.0], dtype=fnp.float64)
    _ = fnp.add(x, y)
    _ = fnp.sin(x)
    _ = fnp.sum(x)
    _ = fnp.broadcast_shapes((2, 1), (1, 4))
    _ = fnp.broadcast_to(x, (3, 4))
    _ = fnp.sliding_window_view(x, 2)
    _ = fnp.flip(m, axis=0)
    _ = fnp.shares_memory(m, m.T)
    _ = fnp.matmul(m, m)
    _ = fnp.linalg.eig(m)
    _ = fnp.packbits(np.array([1, 0, 1], dtype=np.uint8))

cs = compat_tr.snapshot()
assert cs["profile"] == "compat"
assert cs["counts"]["native"] > 0
assert cs["counts"]["delegated"] >= 2
assert cs["counts"]["interchange"] > 0
assert cs["counts"]["unsupported"] == 0
assert cs["by_operation"]["linalg.eig"]["delegated"] >= 1
assert cs["by_operation"]["packbits"]["delegated"] >= 1

# Strict independent execution profile trace
with fnp.trace_execution("strict", reset=True) as strict_tr:
    a = fnp.array([1.0, 2.0, 3.0, 4.0], dtype=fnp.float64)
    b = fnp.array([4.0, 3.0, 2.0, 1.0], dtype=fnp.float64)
    _ = fnp.add(a, b)
    _ = fnp.sin(a)
    _ = fnp.arctan2(a, b)
    _ = fnp.sum(a)
    _ = fnp.mean(a)
    _ = fnp.std(a, ddof=1)
    _ = fnp.add.reduce(a)
    _ = fnp.broadcast_shapes((2, 1), (1, 4))
    _ = fnp.broadcast_to(a, (3, 4))
    _ = fnp.broadcast_arrays(a, fnp.ones((3, 1)))
    mat = fnp.reshape(fnp.arange(12.0), (3, 4))
    _ = fnp.sliding_window_view(mat, (2, 2))
    _ = fnp.flip(mat, axis=1)
    _ = fnp.transpose(mat)
    _ = fnp.take(mat, [0, 3, 2], axis=1)
    _ = fnp.shares_memory(mat, fnp.flip(mat))
    spd = fnp.array([[4.0, 1.0], [1.0, 3.0]], dtype=fnp.float64)
    rhs = fnp.array([1.0, 2.0], dtype=fnp.float64)
    _ = fnp.matmul(spd, spd)
    _ = fnp.dot(spd, rhs)
    _ = fnp.linalg.solve(spd, rhs)
    _ = fnp.linalg.inv(spd)
    _ = fnp.linalg.det(spd)
    _ = fnp.linalg.cholesky(spd)
    _ = fnp.linalg.qr(spd)
    _ = fnp.linalg.svd(spd)
    _ = fnp.linalg.eigh(spd)
    _ = fnp.linalg.norm(rhs)
    _ = fnp.linalg.pinv(spd)
    _ = fnp.linalg.matrix_rank(spd)
    _ = fnp.linalg.lstsq(spd, rhs)

    refused = 0
    for op_name, fn in [
        ("linalg.eig", lambda: fnp.linalg.eig(spd)),
        ("linalg.eigvals", lambda: fnp.linalg.eigvals(spd)),
        ("packbits", lambda: fnp.packbits(np.array([1, 0, 1], dtype=np.uint8))),
        ("add.outer", lambda: fnp.add.outer(a, b)),
    ]:
        try:
            fn()
            raise AssertionError(f"{op_name} should have refused in strict mode")
        except fnp.UnsupportedOperationError as exc:
            assert isinstance(exc, NotImplementedError)
            assert exc.operation == op_name
            assert exc.profile == "strict"
            refused += 1

ss = strict_tr.snapshot()
assert ss["profile"] == "strict"
assert ss["counts"]["delegated"] == 0, ss
assert ss["counts"]["native"] >= 25, ss
assert ss["counts"]["interchange"] > 0, ss
assert ss["counts"]["unsupported"] == refused == 4, ss
for cat in ("ufunc", "reduction", "broadcasting", "slicing", "linalg"):
    assert ss["by_category"][cat]["native"] > 0, (cat, ss)
    assert ss["by_category"][cat]["delegated"] == 0, (cat, ss)
print("AT1_OK")
"#
        .into(),
    )?;
    assert_eq!(result, "AT1_OK");
    Ok(())
}

#[test]
fn at2_strict_profile_blocks_numpy_computation_and_matches_separate_process_oracle()
-> Result<(), String> {
    let result = run_python(
        r#"
import json, math, subprocess, sys

oracle_code = r'''
import json, math, numpy as np
def ef(v):
    if math.isnan(v): return "nan"
    if math.isinf(v): return "+inf" if v > 0 else "-inf"
    return v
def enc(v):
    if isinstance(v, np.ndarray):
        return {
            "kind": "ndarray",
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "strides": list(v.strides),
            "writeable": bool(v.flags.writeable),
            "values": [ef(float(x)) if np.issubdtype(v.dtype, np.floating) else int(x) for x in np.ravel(v)],
        }
    return {"kind": "scalar", "dtype": str(np.asarray(v).dtype), "value": ef(float(v)) if isinstance(v, (float, np.floating)) else int(v)}
def cap(fn):
    try: return {"ok": True, "val": enc(fn())}
    except Exception as exc: return {"ok": False, "err": type(exc).__name__}

a = np.array([[1.0, -2.5, 3.0, np.nan], [0.0, 5.0, np.inf, 4.0]], dtype=np.float64)
b = np.array([2.0, -1.0, 0.5, 2.0], dtype=np.float64)
rev = np.arange(12.0, dtype=np.float64).reshape(3, 4)[::-1, ::-2]
f32 = np.array([1.25, -2.5, 3.75, 0.5], dtype=np.float32)
i16 = np.array([1, -2, 3, 4], dtype=np.int16)
u8 = np.array([10, 20, 30, 40], dtype=np.uint8)
spd = np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 4.0]], dtype=np.float64)
rhs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
sing = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
ov = np.arange(10.0, dtype=np.float64)
np.add(ov[:-1], ov[1:], out=ov[1:])

cases = {
    "add_nan_bcast": cap(lambda: np.add(a, b)),
    "nep50_f32": cap(lambda: np.add(f32, 1.5)),
    "promo_i16_u8": cap(lambda: np.add(i16, u8)),
    "sin_b": cap(lambda: np.sin(b)),
    "overlap_out": cap(lambda: ov),
    "sum_axis0": cap(lambda: np.sum(a, axis=0)),
    "mean_rev_ax1": cap(lambda: np.mean(rev, axis=1, keepdims=True)),
    "min_nan": cap(lambda: np.min(a, axis=1)),
    "argmin_nan": cap(lambda: np.argmin(a, axis=1)),
    "bcast_to": cap(lambda: np.broadcast_to(b, (3, 4))),
    "swv_rev": cap(lambda: np.lib.stride_tricks.sliding_window_view(rev, (2, 2))),
    "flip_rev": cap(lambda: np.flip(rev, axis=0)),
    "solve": cap(lambda: np.linalg.solve(spd, rhs)),
    "inv": cap(lambda: np.linalg.inv(spd)),
    "det_scaled": cap(lambda: np.linalg.det(np.diag([1e10, 1.0, 1e-10]))),
    "cholesky": cap(lambda: np.linalg.cholesky(spd)),
    "eigvalsh": cap(lambda: np.linalg.eigvalsh(spd)),
    "norm": cap(lambda: np.linalg.norm(spd)),
    "rank": cap(lambda: np.linalg.matrix_rank(sing)),
    "err_axis": cap(lambda: np.sum(b, axis=5)),
    "err_empty_min": cap(lambda: np.min(np.array([], dtype=np.float64))),
    "err_singular": cap(lambda: np.linalg.solve(sing, np.array([1.0, 2.0]))),
    "err_readonly": cap(lambda: np.add(b, b, out=np.broadcast_to(b, (4,)))),
}
print(json.dumps(cases))
'''

oracle = json.loads(subprocess.check_output([sys.executable, "-c", oracle_code], text=True))

# Pre-create arrays before poisoning computational NumPy functions.
a = np.array([[1.0, -2.5, 3.0, np.nan], [0.0, 5.0, np.inf, 4.0]], dtype=np.float64)
b = np.array([2.0, -1.0, 0.5, 2.0], dtype=np.float64)
rev = np.arange(12.0, dtype=np.float64).reshape(3, 4)[::-1, ::-2]
f32 = np.array([1.25, -2.5, 3.75, 0.5], dtype=np.float32)
i16 = np.array([1, -2, 3, 4], dtype=np.int16)
u8 = np.array([10, 20, 30, 40], dtype=np.uint8)
spd = np.array([[6.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 4.0]], dtype=np.float64)
rhs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
sing = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
sing_b = np.array([1.0, 2.0], dtype=np.float64)
scaled = np.diag([1e10, 1.0, 1e-10])
empty = np.array([], dtype=np.float64)
b_ro = np.broadcast_to(b, (4,))
ov = np.arange(10.0, dtype=np.float64)

poison_hits = []
saved = []
def poison(mod, name):
    orig = getattr(mod, name)
    saved.append((mod, name, orig))
    def _blocked(*_a, **_kw):
        poison_hits.append(f"{mod.__name__}.{name}")
        raise AssertionError(f"BLOCKED computational NumPy call: {mod.__name__}.{name}")
    setattr(mod, name, _blocked)

for name in ("add", "multiply", "sin", "sum", "mean", "min", "argmin", "broadcast_to",
             "flip", "matmul", "dot", "shares_memory", "may_share_memory"):
    poison(np, name)
for name in ("solve", "inv", "det", "cholesky", "eigvalsh", "norm", "matrix_rank"):
    poison(np.linalg, name)
for name in ("sliding_window_view", "as_strided"):
    poison(np.lib.stride_tricks, name)

def ef(v):
    if math.isnan(v): return "nan"
    if math.isinf(v): return "+inf" if v > 0 else "-inf"
    return v
def enc(v):
    if isinstance(v, np.ndarray):
        return {
            "kind": "ndarray",
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "strides": list(v.strides),
            "writeable": bool(v.flags.writeable),
            "values": [ef(float(x)) if np.issubdtype(v.dtype, np.floating) else int(x) for x in np.ravel(v)],
        }
    return {"kind": "scalar", "dtype": str(np.asarray(v).dtype), "value": ef(float(v)) if isinstance(v, (float, np.floating)) else int(v)}
def cap(fn):
    try: return {"ok": True, "val": enc(fn())}
    except Exception as exc: return {"ok": False, "err": type(exc).__name__}

try:
    with fnp.trace_execution("strict", reset=True) as tr:
        fnp.add(ov[:-1], ov[1:], out=ov[1:])
        actual = {
            "add_nan_bcast": cap(lambda: fnp.add(a, b)),
            "nep50_f32": cap(lambda: fnp.add(f32, 1.5)),
            "promo_i16_u8": cap(lambda: fnp.add(i16, u8)),
            "sin_b": cap(lambda: fnp.sin(b)),
            "overlap_out": cap(lambda: ov),
            "sum_axis0": cap(lambda: fnp.sum(a, axis=0)),
            "mean_rev_ax1": cap(lambda: fnp.mean(rev, axis=1, keepdims=True)),
            "min_nan": cap(lambda: fnp.min(a, axis=1)),
            "argmin_nan": cap(lambda: fnp.argmin(a, axis=1)),
            "bcast_to": cap(lambda: fnp.broadcast_to(b, (3, 4))),
            "swv_rev": cap(lambda: fnp.sliding_window_view(rev, (2, 2))),
            "flip_rev": cap(lambda: fnp.flip(rev, axis=0)),
            "solve": cap(lambda: fnp.linalg.solve(spd, rhs)),
            "inv": cap(lambda: fnp.linalg.inv(spd)),
            "det_scaled": cap(lambda: fnp.linalg.det(scaled)),
            "cholesky": cap(lambda: fnp.linalg.cholesky(spd)),
            "eigvalsh": cap(lambda: fnp.linalg.eigvalsh(spd)),
            "norm": cap(lambda: fnp.linalg.norm(spd)),
            "rank": cap(lambda: fnp.linalg.matrix_rank(sing)),
            "err_axis": cap(lambda: fnp.sum(b, axis=5)),
            "err_empty_min": cap(lambda: fnp.min(empty)),
            "err_singular": cap(lambda: fnp.linalg.solve(sing, sing_b)),
            "err_readonly": cap(lambda: fnp.add(b, b, out=b_ro)),
        }
finally:
    for mod, name, orig in saved:
        setattr(mod, name, orig)

snap = tr.snapshot()
assert poison_hits == [], f"poison hits: {poison_hits}"
assert snap["counts"]["delegated"] == 0, snap

for key, exp in oracle.items():
    act = actual[key]
    assert act["ok"] == exp["ok"], (key, act, exp)
    if not exp["ok"]:
        assert act["err"] == exp["err"], (key, act, exp)
        continue
    av, ev = act["val"], exp["val"]
    assert av["kind"] == ev["kind"] and av["dtype"] == ev["dtype"], (key, av, ev)
    if av["kind"] == "scalar":
        if isinstance(av["value"], str) or isinstance(ev["value"], str):
            assert av["value"] == ev["value"], (key, av, ev)
        else:
            assert abs(av["value"] - ev["value"]) <= 1e-10 + 1e-10 * abs(ev["value"]), (key, av, ev)
    else:
        assert av["shape"] == ev["shape"] and av["writeable"] == ev["writeable"], (key, av, ev)
        if key in ("bcast_to", "swv_rev", "flip_rev"):
            assert av["strides"] == ev["strides"], (key, av, ev)
        for x, y in zip(av["values"], ev["values"]):
            if isinstance(x, str) or isinstance(y, str):
                assert x == y, (key, x, y)
            else:
                tol = 1e-5 if av["dtype"] == "float32" else 1e-10
                assert abs(x - y) <= tol + tol * abs(y), (key, x, y)

print("AT2_OK")
"#
        .into(),
    )?;
    assert_eq!(result, "AT2_OK");
    Ok(())
}

#[test]
fn at3_strides_readonly_overlap_bounds_and_owner_destruction() -> Result<(), String> {
    let result = run_python(
        r#"
import gc, weakref

class TrackedOwner(np.ndarray):
    pass

with fnp.trace_execution("strict", reset=True) as tr:
    # Negative strides & non-contiguous views
    base = np.arange(24.0, dtype=np.float64).reshape(4, 6)
    rev = base[::-1, ::-2]
    fl = fnp.flip(rev, axis=0)
    assert fl.strides == np.flip(rev, axis=0).strides
    assert fnp.shares_memory(base, fl) is True
    assert np.array_equal(fl, np.flip(rev, axis=0))

    # Read-only monotonicity & write rejection
    ro = np.arange(8.0, dtype=np.float64)
    ro.flags.writeable = False
    snap_ro = ro.copy()
    assert fnp.sliding_window_view(ro, 3, writeable=True).flags.writeable is False
    assert fnp.as_strided(ro, shape=(4,), strides=(16,), writeable=True).flags.writeable is False
    assert fnp.broadcast_to(np.arange(4.0), (2, 4)).flags.writeable is False
    for fn in (
        lambda: fnp.add(ro, ro, out=ro),
        lambda: fnp.sin(ro, out=ro),
        lambda: fnp.sum(np.ones((8, 2)), axis=1, out=ro),
    ):
        try:
            fn()
            raise AssertionError("read-only out= should raise ValueError")
        except ValueError:
            pass
    assert np.array_equal(ro, snap_ro)

    # Overlapping out= buffers (forward, backward, reversed, transposed)
    a1, a2 = np.arange(12.0), np.arange(12.0)
    fnp.add(a1[:-1], a1[1:], out=a1[1:])
    np.add(a2[:-1], a2[1:], out=a2[1:])
    assert np.array_equal(a1, a2)

    b1, b2 = np.arange(11.0), np.arange(11.0)
    fnp.add(b1, b1[::-1], out=b1)
    np.add(b2, b2[::-1], out=b2)
    assert np.array_equal(b1, b2)

    m1 = np.arange(16.0).reshape(4, 4)
    m2 = m1.copy()
    fnp.multiply(m1, m1.T, out=m1)
    np.multiply(m2, m2.T, out=m2)
    assert np.array_equal(m1, m2)

    # Interleaved disjoint views
    arr = np.arange(16, dtype=np.int64)
    assert fnp.may_share_memory(arr[::2], arr[1::2]) is True
    assert fnp.shares_memory(arr[::2], arr[1::2]) is False
    assert fnp.shares_memory(arr, arr[::-1]) is True

    # Out-of-bounds as_strided cleanly rejected
    small = np.arange(6, dtype=np.int64)
    for bad_fn in (
        lambda: fnp.as_strided(small, shape=(10,), strides=(8,)),
        lambda: fnp.as_strided(small, shape=(4,), strides=(-8,)),
        lambda: fnp.as_strided(small, shape=(-1,), strides=(8,)),
    ):
        try:
            bad_fn()
            raise AssertionError("invalid as_strided should raise ValueError")
        except ValueError:
            pass

    # Owner destruction + zero-copy aliasing + weakref release
    owner = np.arange(16, dtype=np.int64)
    expected = np.broadcast_to(
        np.lib.stride_tricks.sliding_window_view(owner[::-1], 4), (2, 13, 4)
    ).copy()
    v1 = fnp.flip(owner)
    v2 = fnp.sliding_window_view(v1, 4)
    v3 = fnp.broadcast_to(v2, (2, 13, 4))
    v_mut = fnp.as_strided(owner, shape=(4, 4), strides=(32, 8), writeable=True)
    try:
        owner.resize((64,))
        raise AssertionError("owner.resize must fail while view is alive")
    except ValueError:
        pass
    v_mut[0, 0] = 777
    assert owner[0] == 777 and v3[1, -1, -1] == 777
    v_mut[0, 0] = 0
    del owner, v1, v2, v_mut
    gc.collect()
    churn = [np.full(4096, i, dtype=np.int64) for i in range(16)]
    del churn
    gc.collect()
    assert np.array_equal(v3, expected)
    del v3

    tracked = TrackedOwner((8,), dtype=np.int64)
    tracked[:] = np.arange(8, dtype=np.int64)
    wref = weakref.ref(tracked)
    derived = fnp.as_strided(tracked, shape=(4,), strides=(16,))
    del tracked
    gc.collect()
    assert wref() is not None
    assert np.array_equal(derived, np.array([0, 2, 4, 6], dtype=np.int64))
    del derived
    gc.collect()
    assert wref() is None

assert tr.snapshot()["counts"]["delegated"] == 0
print("AT3_OK")
"#
        .into(),
    )?;
    assert_eq!(result, "AT3_OK");
    Ok(())
}
