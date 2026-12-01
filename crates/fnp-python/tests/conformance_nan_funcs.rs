//! Conformance tests for numpy nan-ignoring functions against NumPy oracle.
//!
//! Tests nansum, nanmean, nanstd, nanvar, nanmin, nanmax, nanargmin, nanargmax,
//! nanprod, nancumsum, nancumprod, nanmedian, nanpercentile, nanquantile.
//!
//! `flat_multi_quantile_and_weighted_average_track_numpy` — the single test that made this
//! shard exceed a 120s budget — now lives in the companion shard
//! `conformance_nan_funcs_wide.rs`. Its array sizes are LOAD-BEARING (two 8M-element
//! arrays, a 2896x2896 matrix, a 64x512x256 tensor) because they cross the native parallel
//! dispatch gates, so it could not be shrunk without moving onto the serial path; it was
//! separated rather than weakened. Both shards run by default and coverage is unchanged.
//! Split under bead `deadlock-audit-syi8e`.
//!
//! RUNTIME IS HOST-SCOPED — DO NOT QUOTE A NUMBER WITHOUT ITS HOST. These same 41 tests
//! measured **9.03s** on 2026-08-09 (CreamGlen's box), **183.46s** on rch worker vmi1153651
//! and **617.62s** on rch worker vmi1152480, both on 2026-08-15, from one `cargo test` with
//! `--report-time` under default test parallelism. That is a 68x spread for identical
//! source, and the ranking moves too: on vmi1152480 five tests each exceeded 60s
//! (nanprod_complex_lastaxis 601.7s, int_nanargmax_nanargmin 345.9s,
//! narrow_int_argextreme_nonlast_axis 191.5s, nan_function_keyword_outcomes 186.7s,
//! nanvar_nanstd_axis0_first_axis 69.2s) while the same tests on vmi1153651 topped out at
//! 173.1s. "One slow test" is a property of the host that observed it, not of this file.
//! Each test shells out to `python3`, so a contended worker inflates every one of them.
//!
//! The split itself was measured the only way such a comparison is valid — parent and
//! companion in ONE `cargo test` invocation on ONE worker (vmi1153651): parent 183.46s,
//! companion 676.29s, so the companion carries 78.7% of the family's wall time. Never
//! compare a time from one worker against a time from another; see the fleet directive on
//! bead `deadlock-audit-alold`.
//!
//! Keep this shard's own work small: a new probe over multi-million-element arrays belongs
//! in the `_wide` companion. And whenever you run these under a time cap, CHECK THAT THE
//! BINARY REPORTED — a cap kills a shard mid-execution and the run then prints no
//! `test result:` line for it at all, which reads exactly like a pass if you are only
//! grepping for failures.

fn numpy_oracle(script: &str) -> Result<String, String> {
    let output = support::python_command()
        .args(["-c", script])
        .output()
        .map_err(|error| format!("python3 should be available: {error}\nScript: {script}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("NumPy oracle failed: {stderr}\nScript: {script}"));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

mod support;
use support::fnp_script;

fn outcome_body(setup: &str, call_expr: &str) -> String {
    format!(
        "{setup}\n\
         def outcome(op):\n\
         {I4}try:\n\
         {I8}value = {call_expr}\n\
         {I8}arr = np.asarray(value)\n\
         {I8}print('ok')\n\
         {I8}print(type(value).__name__)\n\
         {I8}print(str(arr.dtype))\n\
         {I8}print(tuple(arr.shape))\n\
         {I8}print(repr(arr.tolist()))\n\
         {I4}except Exception as exc:\n\
         {I8}print('err')\n\
         {I8}print(type(exc).__name__)\n\
         outcome(op)",
        I4 = "    ",
        I8 = "        ",
    )
}

fn numpy_outcome_script(function_expr: &str, setup: &str, call_expr: &str) -> String {
    format!(
        "import numpy as np\nop = {function_expr}\n{}",
        outcome_body(setup, call_expr)
    )
}

fn fnp_outcome_script(function_name: &str, setup: &str, call_expr: &str) -> String {
    fnp_script(format!(
        "op = fnp.{function_name}\n{}",
        outcome_body(setup, call_expr)
    ))
}

#[test]
fn nan_function_keyword_outcomes_match_numpy() -> Result<(), String> {
    let cases = [
        (
            "nansum",
            "np.nansum",
            "nansum",
            "",
            "op([[1.0, np.nan], [3.0, 4.0]], axis=1, keepdims=True)",
        ),
        (
            "nanmean",
            "np.nanmean",
            "nanmean",
            "",
            "op(((1.0, np.nan), (3.0, 5.0)), axis=0, dtype=np.float64, keepdims=True)",
        ),
        (
            "nanstd where ddof",
            "np.nanstd",
            "nanstd",
            "x = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]])\nmask = np.array([[True, False, True], [True, True, False]])",
            "op(x, axis=1, ddof=1, where=mask, keepdims=True)",
        ),
        (
            "nanmin keepdims",
            "np.nanmin",
            "nanmin",
            "",
            "op([[np.nan, 2.0], [3.0, 4.0]], axis=0, keepdims=True)",
        ),
        (
            "nanargmin keepdims",
            "np.nanargmin",
            "nanargmin",
            "",
            "op([[np.nan, 2.0], [3.0, 4.0]], axis=0, keepdims=True)",
        ),
        (
            "nanargmin all nan error type",
            "np.nanargmin",
            "nanargmin",
            "",
            "op([np.nan, np.nan])",
        ),
        (
            "nanpercentile q sequence method keepdims",
            "np.nanpercentile",
            "nanpercentile",
            "",
            "op(np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]]), [25, 75], axis=1, method='nearest', keepdims=True)",
        ),
        (
            "nanpercentile out forwarding",
            "np.nanpercentile",
            "nanpercentile",
            "x = np.array([[1.0, np.nan], [3.0, 5.0]])\nout = np.empty((2,), dtype=np.float64)",
            "op(x, 50, axis=0, out=out)",
        ),
        (
            "nanquantile q sequence method",
            "np.nanquantile",
            "nanquantile",
            "",
            "op(((1.0, np.nan, 3.0), (4.0, 5.0, np.nan)), [0.25, 0.75], axis=0, method='lower')",
        ),
        (
            "nanquantile out forwarding",
            "np.nanquantile",
            "nanquantile",
            "x = np.array([[1.0, np.nan], [3.0, 5.0]])\nout = np.empty((2,), dtype=np.float64)",
            "op(x, 0.5, axis=0, out=out)",
        ),
        (
            "nanmedian keepdims",
            "np.nanmedian",
            "nanmedian",
            "",
            "op(((1.0, np.nan, 3.0), (6.0, 4.0, np.nan)), axis=1, keepdims=True)",
        ),
        (
            "nanmedian axis error type",
            "np.nanmedian",
            "nanmedian",
            "",
            "op([1.0, np.nan, 3.0], axis=2)",
        ),
    ];

    for (label, numpy_name, fnp_name, setup, call_expr) in cases {
        let numpy_result = numpy_oracle(&numpy_outcome_script(numpy_name, setup, call_expr))?;
        let rust_result = numpy_oracle(&fnp_outcome_script(fnp_name, setup, call_expr))?;

        assert_eq!(
            numpy_result, rust_result,
            "nan function keyword outcome mismatch for {label}"
        );
    }

    Ok(())
}

#[test]
fn empty_median_family_preserves_numpy_nan_sign_bits() -> Result<(), String> {
    // One Python process owns both arms: this is a raw-bit differential check
    // against the live NumPy incumbent, not an equality-with-NaN comparison.
    let result = numpy_oracle(&fnp_script(
        // INDENTATION IS WRITTEN AS `\x20` ESCAPES, NOT AS SOURCE WHITESPACE.
        // A Rust `\n\` line continuation swallows the newline AND the next line's leading
        // whitespace, so Python block bodies written with real indentation arrive at the
        // interpreter flush left. This test did exactly that and had therefore NEVER RUN: every
        // invocation died with `IndentationError: expected an indented block after 'for'
        // statement on line 7` before reaching a single assertion, and the harness reported that
        // as an oracle failure rather than as a conformance result. The sibling suites already
        // avoid the trap with `{I4}` placeholders or `\x20`; this one was the outlier.
        "dtypes = [np.bool_, np.int8, np.int32, np.int64, np.uint8, np.uint64, np.float64]\n\
for dtype in dtypes:\n\
\x20\x20\x20\x20empty = np.zeros(0, dtype=dtype)\n\
\x20\x20\x20\x20for name, args in [(\"median\", ()), (\"nanmedian\", ()), (\"nanpercentile\", (50.0,)), (\"nanquantile\", (0.5,))]:\n\
\x20\x20\x20\x20\x20\x20\x20\x20incumbent = getattr(np, name)(empty, *args)\n\
\x20\x20\x20\x20\x20\x20\x20\x20candidate = getattr(fnp, name)(empty, *args)\n\
\x20\x20\x20\x20\x20\x20\x20\x20incumbent_bits = np.asarray(incumbent, dtype=np.float64).view(np.uint64).item()\n\
\x20\x20\x20\x20\x20\x20\x20\x20candidate_bits = np.asarray(candidate, dtype=np.float64).view(np.uint64).item()\n\
\x20\x20\x20\x20\x20\x20\x20\x20assert incumbent_bits == candidate_bits == 0xfff8000000000000, (name, dtype, incumbent_bits, candidate_bits)\n\
\x20\x20\x20\x20\x20\x20\x20\x20incumbent_axis = getattr(np, name)(empty, *args, axis=0, keepdims=True)\n\
\x20\x20\x20\x20\x20\x20\x20\x20candidate_axis = getattr(fnp, name)(empty, *args, axis=0, keepdims=True)\n\
\x20\x20\x20\x20\x20\x20\x20\x20incumbent_axis_bits = np.asarray(incumbent_axis, dtype=np.float64).view(np.uint64).tolist()\n\
\x20\x20\x20\x20\x20\x20\x20\x20candidate_axis_bits = np.asarray(candidate_axis, dtype=np.float64).view(np.uint64).tolist()\n\
\x20\x20\x20\x20\x20\x20\x20\x20assert incumbent_axis_bits == candidate_axis_bits == [0xfff8000000000000], (name, dtype, incumbent_axis_bits, candidate_axis_bits)\n\
all_nan = np.array([np.nan, np.nan])\n\
for name, args in [(\"median\", ()), (\"nanmedian\", ()), (\"nanpercentile\", (50.0,)), (\"nanquantile\", (0.5,))]:\n\
\x20\x20\x20\x20incumbent_bits = np.asarray(getattr(np, name)(all_nan, *args), dtype=np.float64).view(np.uint64).item()\n\
\x20\x20\x20\x20candidate_bits = np.asarray(getattr(fnp, name)(all_nan, *args), dtype=np.float64).view(np.uint64).item()\n\
\x20\x20\x20\x20assert incumbent_bits == candidate_bits, (name, incumbent_bits, candidate_bits)\n\
print(\"same_process_numpy_fnp_empty_median_bits=passed\")"
            .to_string(),
    ))?;
    assert_eq!(result, "same_process_numpy_fnp_empty_median_bits=passed");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nansum
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn standalone_nan_arithmetic_honors_axis_dtype_seed_and_mask() -> Result<(), String> {
    numpy_oracle(&fnp_script(
        r#"
source = np.arange(1, 13, dtype='float32').reshape(2, 3, 2)
source[0, 1, 0] = np.nan
mask = np.array([[[True, False], [False, True], [True, True]]])
native = fnp.PyNdArray(source)
for name in ('nansum', 'nanprod'):
    op = getattr(np, name)
    for axes in ((0, -1), (), None):
        kwargs = dict(axis=axes, dtype='float64', keepdims=True, initial=3, where=mask)
        expected = op(source, **kwargs)
        for got in (getattr(native, name)(**kwargs),
                    op(native, axes, 'float64', None, True, 3, mask)):
            got = np.asarray(got)
            assert got.dtype == expected.dtype and got.shape == expected.shape
            np.testing.assert_array_equal(got, expected)
    # Preserve the legacy direct method's positional keepdims.
    np.testing.assert_array_equal(np.asarray(getattr(native, name)(1, True)),
                                  op(source, axis=1, keepdims=True))
    large = np.array([[2**53 + 1, 1]], dtype='uint64')
    got = op(fnp.PyNdArray(large), 1, 'uint64', None, True, 1)
    np.testing.assert_array_equal(np.asarray(got), op(large, 1, 'uint64', None, True, 1))
    zeros = np.array([[-0.0, -0.0]])
    seedless = getattr(fnp.PyNdArray(zeros), name)(1, True, initial=None)
    assert seedless.tobytes() == op(zeros, 1, keepdims=True, initial=None).tobytes()
    for data in (zeros, large, np.array([[1+2j, np.nan+3j]], dtype='complex64')):
        expected = op(data, axis=1, keepdims=True, initial=None)
        dispatched = op(fnp.PyNdArray(data), axis=1, keepdims=True, initial=None)
        assert dispatched.tobytes() == expected.tobytes()
    selected = fnp.PyNdArray(np.array([[True, False]]))
    for data, opts in ((fnp.PyNdArray(zeros), {'where': False}),
                       (fnp.PyNdArray(zeros), {'where': selected}),
                       (selected, {'where': selected}),
                       (fnp.PyNdArray(np.empty((1, 0))), {})):
        for reduce in (lambda: op(data, axis=1, initial=None, **opts),
                       lambda: getattr(data, name)(axis=1, initial=None, **opts)):
            try:
                reduce()
            except ValueError:
                pass
            else:
                raise AssertionError('seedless reduction accepted without a first element')
    try:
        op(native, axis=(0, 0))
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate axis accepted')
"#
        .into(),
    ))?;
    Ok(())
}

#[test]
fn standalone_nan_statistics_honor_selected_counts_and_supplied_mean() -> Result<(), String> {
    numpy_oracle(&fnp_script(
        r#"
import warnings
source = np.arange(1, 13, dtype='float32').reshape(2, 3, 2)
source[0, 0, 1] = np.nan
source[1, 1, 0] = np.nan
mask = np.array([[[True, True], [True, False], [False, False]]])
native = fnp.PyNdArray(source)
mean = np.array([1, 4, 0], dtype='float64').reshape(1, 3, 1)
for name in ('nanmean', 'nanvar', 'nanstd'):
    op = getattr(np, name)
    options = dict(axis=(0, -1), keepdims=True, dtype='float64', where=mask)
    if name != 'nanmean':
        options.update(correction=0.5, mean=mean)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        expected = op(source, **options)
        for got in (op(native, **options), getattr(native, name)(**options)):
            got = np.asarray(got)
            assert got.shape == expected.shape and got.dtype == expected.dtype
            np.testing.assert_array_equal(got, expected)
    # Positional NumPy axes, dtype, out=None, and ddof are bound by NEP 18.
    args = ((1,), 'float64', None, True) if name == 'nanmean' else ((1,), 'float64', None, -1.5, True)
    np.testing.assert_array_equal(np.asarray(op(native, *args)), op(source, *args))
    scalar = fnp.PyNdArray(2.0)
    assert op(scalar, axis=0, where=True) == op(np.array(2.0), axis=0, where=True)
    if name != 'nanmean':
        try:
            op(native, ddof=1, correction=0.5)
        except ValueError:
            pass
        else:
            raise AssertionError('conflicting corrections accepted')
"#
        .into(),
    ))?;
    Ok(())
}

#[test]
fn nansum_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4])
result = fnp.nansum(a)
expected = np.nansum(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nansum basic should match numpy");
    Ok(())
}

#[test]
fn nansum_2d_axis() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([[1, np.nan], [3, 4]])
result = fnp.nansum(a, axis=0)
expected = np.nansum(a, axis=0)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nansum 2d axis should match numpy");
    Ok(())
}

/// A 1-D float64 array reduced along its only axis must carry numpy's pairwise-sum bits, as
/// `axis=None` does. It used to decline to a sequential sum (its 0-d output exposes no buffer
/// slice) and differ in the last bit from n = 100, with or without NaNs.
#[test]
fn nansum_along_the_only_axis_of_1d_float64_is_bit_exact() -> Result<(), String> {
    let script = fnp_script(
        r#"
rng = np.random.default_rng(3)
bad = []
cells = 0
naive_differs = 0
for n in (7, 100, 129, 1000, 4096, 70_000):
    for with_nan in (False, True):
        a = rng.standard_normal(n) * 7
        if with_nan:
            a[::13] = np.nan
        z = np.where(np.isnan(a), 0.0, a)
        naive = 0.0
        for v in z.tolist():
            naive += v
        naive_differs += np.float64(naive).tobytes() != np.float64(np.nansum(a)).tobytes()
        for axis in (0, -1, np.int64(0)):
            for keepdims in (False, True):
                cells += 1
                r = fnp.nansum(a, axis=axis, keepdims=keepdims)
                e = np.nansum(a, axis=axis, keepdims=keepdims)
                if type(r) is not type(e) or np.shape(r) != np.shape(e) or np.asarray(r).tobytes() != np.asarray(e).tobytes():
                    bad.append((n, with_nan, int(axis), keepdims))
print(cells, naive_differs, bad)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    let mut fields = result.trim().splitn(3, ' ');
    let cells: usize = fields.next().unwrap_or("").parse().unwrap_or(0);
    let naive_differs: usize = fields.next().unwrap_or("").parse().unwrap_or(0);
    assert_eq!(cells, 6 * 2 * 3 * 2, "cell table drifted: {result}");
    // Negative control: a left-to-right sum is a wrong answer these inputs must expose.
    assert!(
        naive_differs >= 4,
        "inputs too easy to separate pairwise from sequential summation: {result}"
    );
    assert_eq!(
        fields.next().unwrap_or(""),
        "[]",
        "nansum along a 1-D array's only axis must match numpy bit-for-bit: {result}"
    );
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanmean
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanmean_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4])
result = fnp.nanmean(a)
expected = np.nanmean(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmean basic should match numpy");
    Ok(())
}

#[test]
fn nanmean_2d_axis() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([[1, np.nan, 3], [4, 5, np.nan]])
result = fnp.nanmean(a, axis=1)
expected = np.nanmean(a, axis=1)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmean 2d axis should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanstd / nanvar
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanstd_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4, 5])
result = fnp.nanstd(a)
expected = np.nanstd(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanstd basic should match numpy");
    Ok(())
}

#[test]
fn nanvar_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4, 5])
result = fnp.nanvar(a)
expected = np.nanvar(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanvar basic should match numpy");
    Ok(())
}

#[test]
fn nanstd_ddof() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4, 5])
result = fnp.nanstd(a, ddof=1)
expected = np.nanstd(a, ddof=1)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanstd ddof should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanmin / nanmax
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanmin_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, np.nan, 5])
result = fnp.nanmin(a)
expected = np.nanmin(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmin basic should match numpy");
    Ok(())
}

#[test]
fn nanmax_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, np.nan, 5])
result = fnp.nanmax(a)
expected = np.nanmax(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmax basic should match numpy");
    Ok(())
}

#[test]
fn nanmin_2d_axis() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([[1, np.nan, 3], [np.nan, 5, 6]])
result = fnp.nanmin(a, axis=1)
expected = np.nanmin(a, axis=1)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmin 2d axis should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanargmin / nanargmax
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanargmin_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([np.nan, 2, 1, np.nan, 5])
result = fnp.nanargmin(a)
expected = np.nanargmin(a)
print(result == expected)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanargmin basic should match numpy");
    Ok(())
}

#[test]
fn nanargmax_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([np.nan, 2, 5, np.nan, 1])
result = fnp.nanargmax(a)
expected = np.nanargmax(a)
print(result == expected)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanargmax basic should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanprod
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanprod_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4])
result = fnp.nanprod(a)
expected = np.nanprod(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanprod basic should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nancumsum / nancumprod
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nancumsum_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, 4])
result = fnp.nancumsum(a)
expected = np.nancumsum(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nancumsum basic should match numpy");
    Ok(())
}

#[test]
fn nancumprod_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, 4])
result = fnp.nancumprod(a)
expected = np.nancumprod(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nancumprod basic should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanmedian
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanmedian_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, 4, np.nan])
result = fnp.nanmedian(a)
expected = np.nanmedian(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmedian basic should match numpy");
    Ok(())
}

#[test]
fn nanmedian_2d_axis() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([[1, np.nan, 3], [4, 5, np.nan]])
result = fnp.nanmedian(a, axis=1)
expected = np.nanmedian(a, axis=1)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nanmedian 2d axis should match numpy"
    );
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// nanpercentile / nanquantile
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanpercentile_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, 4, 5])
result = fnp.nanpercentile(a, 50)
expected = np.nanpercentile(a, 50)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nanpercentile basic should match numpy"
    );
    Ok(())
}

#[test]
fn nanquantile_basic() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, 4, 5])
result = fnp.nanquantile(a, 0.5)
expected = np.nanquantile(a, 0.5)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nanquantile basic should match numpy"
    );
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Relationship tests
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nanmean_no_nan_equals_mean() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, 3, 4, 5])  # no NaN
nanmean_result = fnp.nanmean(a)
mean_result = np.mean(a)
print(np.allclose(nanmean_result, mean_result))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nanmean without NaN should equal mean"
    );
    Ok(())
}

#[test]
fn nanstd_squared_equals_nanvar() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, 2, np.nan, 4, 5])
std = fnp.nanstd(a)
var = fnp.nanvar(a)
print(np.allclose(std**2, var))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanstd squared should equal nanvar");
    Ok(())
}

#[test]
fn nanpercentile_50_equals_nanmedian() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, 3, 4, 5])
percentile = fnp.nanpercentile(a, 50)
median = fnp.nanmedian(a)
print(np.allclose(percentile, median))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nanpercentile 50 should equal nanmedian"
    );
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// All-NaN array edge cases
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nansum_all_nan() -> Result<(), String> {
    let script = fnp_script(
        r#"
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    a = np.array([np.nan, np.nan, np.nan])
    result = fnp.nansum(a)
    expected = np.nansum(a)
    print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nansum all-nan should match numpy");
    Ok(())
}

#[test]
fn nanmean_all_nan() -> Result<(), String> {
    let script = fnp_script(
        r#"
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    a = np.array([np.nan, np.nan, np.nan])
    result = fnp.nanmean(a)
    expected = np.nanmean(a)
    print(np.isnan(result) and np.isnan(expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmean all-nan should return nan");
    Ok(())
}

#[test]
fn nanprod_all_nan() -> Result<(), String> {
    let script = fnp_script(
        r#"
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    a = np.array([np.nan, np.nan, np.nan])
    result = fnp.nanprod(a)
    expected = np.nanprod(a)
    print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanprod all-nan should match numpy");
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Inf handling in nan-ignoring functions
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn nansum_with_inf() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, np.inf, 4])
result = fnp.nansum(a)
expected = np.nansum(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nansum with inf should match numpy");
    Ok(())
}

#[test]
fn nanmean_with_inf() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, np.inf, 4])
result = fnp.nanmean(a)
expected = np.nanmean(a)
print(np.allclose(result, expected))
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmean with inf should match numpy");
    Ok(())
}

#[test]
fn nanmax_with_inf() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, np.inf, 4])
result = fnp.nanmax(a)
expected = np.nanmax(a)
print(result == expected)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmax with inf should match numpy");
    Ok(())
}

#[test]
fn nanmin_with_neg_inf() -> Result<(), String> {
    let script = fnp_script(
        r#"
a = np.array([1, np.nan, -np.inf, 4])
result = fnp.nanmin(a)
expected = np.nanmin(a)
print(result == expected)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(result.trim(), "True", "nanmin with -inf should match numpy");
    Ok(())
}

#[test]
fn nansum_signed_zero_parity() -> Result<(), String> {
    // Test signed-zero behavior for nansum (NaN-ignoring sum)
    let script = fnp_script(
        r#"
# Signed-zero nansum semantics
tests = [
    ([0.0, 0.0, np.nan], False),      # nansum([0.0, 0.0, nan]) = 0.0 (positive)
    ([-0.0, -0.0, np.nan], True),     # nansum([-0.0, -0.0, nan]) = -0.0 (negative)
    ([0.0, -0.0, np.nan], False),     # nansum([0.0, -0.0, nan]) = 0.0 (IEEE 754)
    ([np.nan, np.nan], False),        # nansum([nan, nan]) = 0.0 (default initial)
]
all_pass = True
for values, expected_signbit in tests:
    arr = np.array(values)
    fnp_result = fnp.nansum(arr)
    np_result = np.nansum(arr)
    if np.signbit(fnp_result) != np.signbit(np_result):
        print(f"FAIL: nansum({values}) fnp signbit={np.signbit(fnp_result)} np signbit={np.signbit(np_result)}")
        all_pass = False
print(all_pass)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nansum signed-zero parity should match numpy: {result}"
    );
    Ok(())
}

#[test]
fn nanprod_signed_zero_parity() -> Result<(), String> {
    // Test signed-zero behavior for nanprod (NaN-ignoring product)
    let script = fnp_script(
        r#"
# Signed-zero nanprod semantics (XOR sign rule)
tests = [
    ([0.0, 1.0, np.nan], False),      # nanprod([0.0, 1.0, nan]) = 0.0 (positive)
    ([-0.0, 1.0, np.nan], True),      # nanprod([-0.0, 1.0, nan]) = -0.0 (negative)
    ([0.0, -0.0, np.nan], True),      # nanprod([0.0, -0.0, nan]) = -0.0 (XOR)
    ([-0.0, -0.0, np.nan], False),    # nanprod([-0.0, -0.0, nan]) = 0.0 (XOR)
]
all_pass = True
for values, expected_signbit in tests:
    arr = np.array(values)
    fnp_result = fnp.nanprod(arr)
    np_result = np.nanprod(arr)
    if np.signbit(fnp_result) != np.signbit(np_result):
        print(f"FAIL: nanprod({values}) fnp signbit={np.signbit(fnp_result)} np signbit={np.signbit(np_result)}")
        all_pass = False
print(all_pass)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nanprod signed-zero parity should match numpy: {result}"
    );
    Ok(())
}

#[test]
fn nancumsum_nancumprod_match_numpy_across_dtype_axis_nan_and_edges() -> Result<(), String> {
    // Locks the native zero-copy nan-aware scan wiring: NaN treated as the additive (0)
    // / multiplicative (1) identity, flatten on axis=None (any ndim), integer == cum*,
    // float32 / per-axis multi-dim defer to numpy. Covers leading-NaN, all-NaN, -0.0,
    // and empty inputs.
    let script = fnp_script(
        r#"
ok = True
rng = np.random.default_rng(0)
for op in ["nancumsum", "nancumprod"]:
    ffn = getattr(fnp, op); nfn = getattr(np, op)
    for dt in [np.float64, np.float32, np.int8, np.int32, np.uint8, np.int64, np.bool_]:
        for shape in [(20,), (6, 5)]:
            if dt == np.bool_:
                a = rng.integers(0, 2, shape).astype(dt)
            elif np.issubdtype(dt, np.integer):
                a = rng.integers(0, 4, shape).astype(dt)
            else:
                a = rng.standard_normal(shape).astype(dt)
                a.flat[0] = np.nan; a.flat[3] = np.nan
            axes = [None, 0] if len(shape) == 1 else [None, 0, 1]
            for ax in axes:
                kw = {} if ax is None else {"axis": ax}
                f = np.asarray(ffn(a, **kw)); n = np.asarray(nfn(a, **kw))
                if f.dtype != n.dtype or f.shape != n.shape or not np.allclose(f, n, rtol=1e-9, atol=1e-9, equal_nan=True):
                    ok = False
    for arr in [np.array([np.nan, np.nan]), np.array([-0.0, 1.0]), np.array([np.nan, 5.0, np.nan, 2.0]), np.array([])]:
        f = np.asarray(ffn(arr)); n = np.asarray(nfn(arr))
        if f.dtype != n.dtype or f.shape != n.shape or not np.array_equal(f, n, equal_nan=True):
            ok = False
print(ok)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "nancumsum/nancumprod must match numpy across dtype/axis/NaN patterns and edges"
    );
    Ok(())
}

/// Locks the zero-copy NON-LAST-AXIS nanmax/nanmin reduction (the branchless
/// f64::max/min + saw-OR strided path). A deterministic 2-D and 3-D f64 array with
/// scattered NaN / +-inf / an all-NaN slice, reduced over axis 0 (and a middle
/// axis), must be byte-identical to numpy nanmax/nanmin plus a sha256 golden.
#[test]
fn nanextreme_nonlast_axis_matches_numpy_bytes_and_golden() -> Result<(), String> {
    let script = fnp_script(
        r#"
import hashlib, warnings
warnings.filterwarnings("ignore")
s = 0x9E3779B97F4A7C15
def nxt():
    global s
    s = (s * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
    return s
A = np.empty((130, 71), dtype=np.float64)
for i in range(130):
    for j in range(71):
        A[i, j] = ((nxt() >> 11) / (1 << 53)) * 10.0 - 5.0
A[::13, 4] = np.nan
A[7, ::9] = np.inf
A[9, ::11] = -np.inf
A[:, 20] = np.nan          # all-NaN column -> NaN (axis 0)
B = np.empty((11, 13, 9), dtype=np.float64)
for x in np.ndindex(11, 13, 9):
    B[x] = ((nxt() >> 11) / (1 << 53)) * 6.0 - 3.0
B[:, 4, :] = np.nan        # all-NaN slab over axis 1
h = hashlib.sha256()
allmatch = True
for (arr, ax) in ((A, 0), (B, 0), (B, 1)):
    for fn, nf in ((fnp.nanmax, np.nanmax), (fnp.nanmin, np.nanmin)):
        r = np.asarray(fn(arr, axis=ax))
        e = np.asarray(nf(arr, axis=ax))
        if r.shape != e.shape or r.dtype != e.dtype or r.tobytes() != e.tobytes():
            allmatch = False
        h.update(r.tobytes())
print(allmatch)
print(h.hexdigest())
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    let mut lines = result.lines();
    assert_eq!(
        lines.next().unwrap_or("").trim(),
        "True",
        "non-last-axis nanmax/nanmin must be byte-identical to numpy"
    );
    assert_eq!(
        lines.next().unwrap_or("").trim(),
        "6f715e77a90ef5083737c8ef7e03aa02a8cda84c6354328b16b66ccefd5fe908",
        "nanextreme non-last-axis golden sha256 drifted"
    );
    Ok(())
}

#[test]
fn nanvar_nanstd_multiaxis_trailing_matches_numpy() -> Result<(), String> {
    // Exercises the native multi-axis trailing nanvar/nanstd fold (axis a tuple
    // resolving to the contiguous trailing axes) against numpy bit-exactly
    // (atol=0, equal_nan=True) incl dtype/shape: nanvar and nanstd, ddof 0/1,
    // keepdims, reversed axis order (symmetric), a 3-axis reduce, plain 2-D
    // axis=(0,1), a non-trailing axis fallthrough, and blocks containing NaN
    // (and an all-NaN block, which must defer + match numpy's NaN + warning).
    let script = fnp_script(
        r#"
import warnings
def same(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.allclose(a, b, rtol=0, atol=0, equal_nan=True)

rng = np.random.default_rng(11)
s3 = rng.standard_normal((4, 5, 6)); s3[s3 < -0.8] = np.nan
s4 = rng.standard_normal((2, 3, 4, 5)); s4[s4 > 1.0] = np.nan
m2 = rng.standard_normal((7, 8)); m2[0, 0] = np.nan
allnan = np.full((3, 4, 4), np.nan, dtype=np.float64)
allnan[1] = rng.standard_normal((4, 4))
cases = [
    (s3, (-2, -1), 0, False, False),
    (s3, (-2, -1), 1, True, False),
    (s3, (-1, -2), 0, False, False),
    (s4, (-3, -2, -1), 0, False, False),
    (s4, (-2, -1), 0, False, True),
    (m2, (0, 1), 0, False, False),
    (s3, (0, 1), 0, False, False),
    (allnan, (-2, -1), 0, False, False),
]
ok = True
for arr, axis, ddof, keepdims, use_std in cases:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if use_std:
            f = fnp.nanstd(arr, axis=axis, ddof=ddof, keepdims=keepdims)
            n = np.nanstd(arr, axis=axis, ddof=ddof, keepdims=keepdims)
        else:
            f = fnp.nanvar(arr, axis=axis, ddof=ddof, keepdims=keepdims)
            n = np.nanvar(arr, axis=axis, ddof=ddof, keepdims=keepdims)
    if not same(f, n):
        print("FAIL", axis, ddof, keepdims, use_std, np.asarray(f), np.asarray(n)); ok = False
print(ok)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "multi-axis trailing nanvar/nanstd parity should match numpy: {result}"
    );
    Ok(())
}

#[test]
fn nanvar_nanstd_axis0_first_axis_matches_numpy() -> Result<(), String> {
    // Exercises the native first-axis (axis=0) streaming nanvar/nanstd fold against
    // numpy bit-exactly (atol=0, equal_nan=True) incl dtype/shape: nanvar and nanstd,
    // ddof 0/1, keepdims, negative axis, 3-D axis=0, NaN-containing columns, an Inf
    // column, and an all-NaN column (which defers + matches numpy NaN + warning).
    let script = fnp_script(
        r#"
import warnings
def same(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.allclose(a, b, rtol=0, atol=0, equal_nan=True)

rng = np.random.default_rng(19)
m2 = rng.standard_normal((1000, 257)); m2[rng.random((1000, 257)) < 0.1] = np.nan
tall = rng.standard_normal((50000, 16)); tall[rng.random((50000, 16)) < 0.1] = np.nan
s3 = rng.standard_normal((64, 9, 7)); s3[rng.random((64, 9, 7)) < 0.1] = np.nan
infm = rng.standard_normal((40, 8)); infm[3, 2] = np.inf
allnan = rng.standard_normal((20, 5)); allnan[:, 2] = np.nan  # column 2 all NaN -> defer
ok = True
cases = [
    (m2, 0, 0, False, False),
    (m2, 0, 1, True, False),
    (m2, -2, 0, False, False),
    (tall, 0, 0, False, True),
    (s3, 0, 0, False, False),
    (infm, 0, 0, False, False),
    (allnan, 0, 0, False, False),
]
for arr, axis, ddof, keepdims, use_std in cases:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if use_std:
            f = fnp.nanstd(arr, axis=axis, ddof=ddof, keepdims=keepdims)
            n = np.nanstd(arr, axis=axis, ddof=ddof, keepdims=keepdims)
        else:
            f = fnp.nanvar(arr, axis=axis, ddof=ddof, keepdims=keepdims)
            n = np.nanvar(arr, axis=axis, ddof=ddof, keepdims=keepdims)
    if not same(f, n):
        print("FAIL", axis, ddof, keepdims, use_std, np.asarray(f), np.asarray(n)); ok = False
print(ok)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "axis=0 nanvar/nanstd parity should match numpy: {result}"
    );
    Ok(())
}

#[test]
fn nanmean_axis0_first_axis_matches_numpy() -> Result<(), String> {
    // Exercises the native first-axis (axis=0) streaming nanmean fold against numpy
    // bit-exactly (atol=0, equal_nan=True) incl dtype/shape: keepdims, negative axis,
    // 3-D axis=0, NaN columns, an Inf column, and an all-NaN column (-> NaN + "Mean of
    // empty slice" warning, computed directly as 0/0, not deferred).
    let script = fnp_script(
        r#"
import warnings
def same(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.allclose(a, b, rtol=0, atol=0, equal_nan=True)

rng = np.random.default_rng(23)
m2 = rng.standard_normal((1000, 257)); m2[rng.random((1000, 257)) < 0.1] = np.nan
tall = rng.standard_normal((50000, 16)); tall[rng.random((50000, 16)) < 0.1] = np.nan
s3 = rng.standard_normal((64, 9, 7)); s3[rng.random((64, 9, 7)) < 0.1] = np.nan
infm = rng.standard_normal((40, 8)); infm[3, 2] = np.inf
allnan = rng.standard_normal((20, 5)); allnan[:, 2] = np.nan  # column 2 all NaN
ok = True
cases = [
    (m2, 0, False),
    (m2, 0, True),
    (m2, -2, False),
    (tall, 0, True),
    (s3, 0, False),
    (infm, 0, False),
    (allnan, 0, False),
]
for arr, axis, keepdims in cases:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = fnp.nanmean(arr, axis=axis, keepdims=keepdims)
        n = np.nanmean(arr, axis=axis, keepdims=keepdims)
    if not same(f, n):
        print("FAIL", axis, keepdims, np.asarray(f), np.asarray(n)); ok = False
print(ok)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "axis=0 nanmean parity should match numpy: {result}"
    );
    Ok(())
}

// The native parallel-across-lanes complex nanprod (np.nanprod) along the LAST contiguous axis must be
// byte-identical to numpy: numpy replaces NaN-complex with 1+0j and runs the slow multiply.reduce chain;
// this kernel replaces NaN inline during the identical per-lane sequential product. Exercises the engaged
// path (large arrays past the 1<<18 gate, c128 + c64, keepdims) with sprinkled NaNs, the NaN-edge lanes
// (all-NaN -> 1+0j, (nan,x), (x,nan), (inf,nan), overflow, zero), and every defer path (below gate,
// axis=0, flatten, non-contiguous) — all of which must equal numpy bit-for-bit.
#[test]
fn nanprod_complex_lastaxis_parallel_bit_exact_matches_numpy() -> Result<(), String> {
    let script = fnp_script(
        r#"
import hashlib, warnings
rng = np.random.default_rng(20260701)
ok = True
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for cdt in (np.complex128, np.complex64):
        chunks_f, chunks_n = [], []
        def add(arr, **kw):
            chunks_f.append(np.ascontiguousarray(fnp.nanprod(arr, **kw)).tobytes())
            chunks_n.append(np.ascontiguousarray(np.nanprod(arr, **kw)).tobytes())
        # engaged last-axis path (rows*cols >= 1<<18) with sprinkled NaNs
        for shp in [(2000, 2000), (512, 2049), (2, 131072), (262144, 2), (100, 50, 80)]:
            x = (rng.standard_normal(shp) + 1j * rng.standard_normal(shp)).astype(cdt)
            x.ravel()[::11] = np.nan
            add(x, axis=-1)
            add(x, axis=-1, keepdims=True)
        # NaN-edge lanes
        xe = (rng.standard_normal((2000, 2000)) + 1j * rng.standard_normal((2000, 2000))).astype(cdt)
        xe[0, :] = np.nan
        xe[1, 5] = complex(np.nan, 1.0)
        xe[2, 7] = complex(1.0, np.nan)
        xe[3, 9] = complex(np.inf, np.nan)
        xe[4, :] = complex(1e30, 1e30) if cdt == np.complex128 else complex(1e18, 1e18)
        xe[5, 11] = complex(0.0, 0.0)
        add(xe, axis=1)
        # defer paths (must still equal numpy)
        sm = (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))).astype(cdt)
        add(sm, axis=1)
        big = (rng.standard_normal((2000, 2000)) + 1j * rng.standard_normal((2000, 2000))).astype(cdt)
        big.ravel()[::13] = np.nan
        add(big, axis=0)
        chunks_f.append(np.asarray(fnp.nanprod(big)).tobytes())
        chunks_n.append(np.asarray(np.nanprod(big)).tobytes())
        add(np.asfortranarray(big), axis=1)
        add(big[:, ::2], axis=1)
        if hashlib.sha256(b"".join(chunks_f)).hexdigest() != hashlib.sha256(b"".join(chunks_n)).hexdigest():
            ok = False
print(ok)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.trim(),
        "True",
        "native complex last-axis nanprod must be bit-identical to numpy: {result}"
    );
    Ok(())
}

#[test]
fn int_nanargmax_nanargmin_route_to_argextreme_bit_exact_matches_numpy() -> Result<(), String> {
    // Integer/bool nanargmax/nanargmin route to fnp's argmax/argmin (numpy's
    // _replace_nan returns non-inexact arrays untouched, so the nan* forms
    // equal the plain reductions byte-exactly); fnp's native int/bool axis
    // kernels cover the strided forms numpy runs serially. Ties (first-max),
    // keepdims, flat, and float inputs (nan machinery intact) all pinned.
    let script = fnp_script(
        r#"
import time
rng = np.random.default_rng(193)
verdicts = []
M = rng.integers(-2**40, 2**40, (2048, 1024))
for fname, nfname in (("nanargmax", "nanargmax"), ("nanargmin", "nanargmin")):
    ff = getattr(fnp, fname); nf = getattr(np, nfname)
    for kw in [dict(), dict(axis=0), dict(axis=1), dict(axis=-1), dict(axis=0, keepdims=True)]:
        r = ff(M, **kw); e = nf(M, **kw)
        ra = np.asarray(r); ea = np.asarray(e)
        if ra.dtype != ea.dtype or ra.shape != ea.shape or ra.tobytes() != ea.tobytes():
            verdicts.append(f"FAIL {fname} {kw}")
# ties resolve to FIRST occurrence
T = np.zeros((512, 512), dtype=np.int64); T[7] = 5; T[300] = 5
if np.asarray(fnp.nanargmax(T, axis=0)).tobytes() != np.asarray(np.nanargmax(T, axis=0)).tobytes():
    verdicts.append("FAIL tie first-max")
# bool + narrow widths
B = rng.random((2048, 1024)) > 0.9
if np.asarray(fnp.nanargmax(B, axis=0)).tobytes() != np.asarray(np.nanargmax(B, axis=0)).tobytes():
    verdicts.append("FAIL bool")
M8 = rng.integers(-100, 100, (2048, 1024)).astype(np.int8)
if np.asarray(fnp.nanargmin(M8, axis=1)).tobytes() != np.asarray(np.nanargmin(M8, axis=1)).tobytes():
    verdicts.append("FAIL int8")
# float inputs keep the nan machinery (regression)
F = rng.standard_normal((1024, 512)); F[rng.random((1024, 512)) < 0.01] = np.nan
if np.asarray(fnp.nanargmax(F, axis=1)).tobytes() != np.asarray(np.nanargmax(F, axis=1)).tobytes():
    verdicts.append("FAIL float nan regression")

def best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    return min(ts)

W = rng.integers(-2**40, 2**40, (8192, 4096))
tn = best(lambda: np.nanargmax(W, axis=0)); tf = best(lambda: fnp.nanargmax(W, axis=0))
print(f"NANARGMAX_INT_AX0_AB numpy_ms={tn:.3f} fnp_ms={tf:.3f} ratio={tn / tf:.3f}")
print(verdicts if verdicts else True)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    println!("{result}"); // surfaces NANARGMAX_INT_AX0_AB under --nocapture
    let last = result.lines().last().unwrap_or("").trim();
    assert_eq!(
        last, "True",
        "int nanargmax/nanargmin routing must be bit-identical to numpy: {result}"
    );
    Ok(())
}

#[test]
fn narrow_int_argextreme_nonlast_axis_bit_exact_matches_numpy() -> Result<(), String> {
    // The narrow-int (1/2-byte) argmax/argmin axis delegate is now LAST-axis
    // only; non-last axes engage the native narrow arms (numpy's strided walk
    // probed 249.1ms int16 axis=0 at (8192,4096) vs 4.4ms last-axis). First-
    // occurrence ties and the last-axis delegate stay pinned. Also reaches
    // through nanargmax/nanargmin via the int routing.
    let script = fnp_script(
        r#"
import time
rng = np.random.default_rng(199)
verdicts = []
for dt in [np.int16, np.int8, np.uint16, np.uint8]:
    info = np.iinfo(dt)
    M = rng.integers(info.min, int(info.max) + 1, (2048, 1024)).astype(dt)
    for fname in ("argmax", "argmin"):
        ff = getattr(fnp, fname); nf = getattr(np, fname)
        for ax in (0, -2):
            r = ff(M, axis=ax); e = nf(M, axis=ax)
            ra = np.asarray(r); ea = np.asarray(e)
            if ra.dtype != ea.dtype or ra.tobytes() != ea.tobytes():
                verdicts.append(f"FAIL {fname} {dt.__name__} ax={ax}")
        # last axis stays a byte-identical delegate
        if np.asarray(ff(M, axis=1)).tobytes() != np.asarray(nf(M, axis=1)).tobytes():
            verdicts.append(f"FAIL {fname} {dt.__name__} last-axis delegate")
# 3-D middle axis + dense ties (first occurrence)
M3 = rng.integers(-100, 100, (64, 256, 256)).astype(np.int16)
if np.asarray(fnp.argmax(M3, axis=1)).tobytes() != np.asarray(np.argmax(M3, axis=1)).tobytes():
    verdicts.append("FAIL 3-D mid-axis")
T = np.zeros((512, 512), dtype=np.int8); T[9] = 5; T[400] = 5
if np.asarray(fnp.argmax(T, axis=0)).tobytes() != np.asarray(np.argmax(T, axis=0)).tobytes():
    verdicts.append("FAIL tie first-max")
if np.asarray(fnp.nanargmax(T, axis=0)).tobytes() != np.asarray(np.nanargmax(T, axis=0)).tobytes():
    verdicts.append("FAIL nanargmax narrow ax0")

def best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    return min(ts)

W = rng.integers(-30000, 30000, (8192, 4096)).astype(np.int16)
tn = best(lambda: np.argmax(W, axis=0)); tf = best(lambda: fnp.argmax(W, axis=0))
print(f"ARGMAX_INT16_AX0_AB numpy_ms={tn:.3f} fnp_ms={tf:.3f} ratio={tn / tf:.3f}")
print(verdicts if verdicts else True)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    println!("{result}"); // surfaces ARGMAX_INT16_AX0_AB under --nocapture
    let last = result.lines().last().unwrap_or("").trim();
    assert_eq!(
        last, "True",
        "narrow-int non-last-axis argextreme must be bit-identical to numpy: {result}"
    );
    Ok(())
}

// numpy's nan reductions take initial= and where= (nanmean takes where= only).
// fnp did not declare them, so the documented call raised TypeError here while
// numpy answered - and the native kernels do not implement either, so a
// non-None value has to delegate the same way dtype=/out= already do. This walks
// both the values and the surfaces where numpy is deliberately awkward: an
// all-False where= (nansum gives 0.0, nanmean gives nan + a RuntimeWarning),
// and nanmax(where=) WITHOUT initial=, which numpy rejects because fmax has no
// identity - fnp must reproduce that ValueError rather than inventing an answer.
#[test]
fn nan_reduction_initial_and_where_surfaces_match_numpy() -> Result<(), String> {
    let script = fnp_script(
        r#"
import platform
import warnings

x = np.array([1.0, 2.0, np.nan, 4.0])
mask = np.array([True, False, True, True])
all_false = np.zeros(4, dtype=bool)
finite = np.array([1.0, 2.0, 3.0, 4.0])
with_zero = np.array([1.0, 0.0, 3.0])
y = np.array([[1.0, np.nan], [3.0, 4.0]])
mask_2d = np.array([[True, True], [False, True]])

cases = [
    ("nansum where", "nansum", (x,), {"where": mask}),
    ("nansum initial", "nansum", (x,), {"initial": 10.0}),
    ("nansum initial+where", "nansum", (x,), {"where": mask, "initial": 10.0}),
    ("nansum where all-false", "nansum", (x,), {"where": all_false}),
    ("nansum where keepdims", "nansum", (x,), {"where": mask, "keepdims": True}),
    ("nansum 2-D axis where", "nansum", (y,), {"axis": 1, "where": mask_2d}),
    ("nanmax initial", "nanmax", (x,), {"initial": 99.0}),
    ("nanmax initial+where", "nanmax", (x,), {"where": mask, "initial": -np.inf}),
    ("nanmax where without initial", "nanmax", (x,), {"where": mask}),
    ("nanmin initial", "nanmin", (x,), {"initial": -99.0}),
    ("nanmin initial+where", "nanmin", (x,), {"where": mask, "initial": np.inf}),
    ("nanmin where without initial", "nanmin", (x,), {"where": mask}),
    ("nanmean where", "nanmean", (x,), {"where": mask}),
    ("nanmean where all-false", "nanmean", (x,), {"where": all_false}),
    ("nanmean 2-D axis where", "nanmean", (y,), {"axis": 0, "where": mask_2d}),
    ("nanmean where keepdims", "nanmean", (x,), {"where": mask, "keepdims": True}),
    # initial=None IS "not passed at all" for numpy (nanmax(initial=None) ==
    # nanmax(x)), so those cases sit alongside the where=None ones below.
    ("nanmax initial=None", "nanmax", (x,), {"initial": None}),
    ("nanmin initial=None", "nanmin", (x,), {"initial": None}),
    ("nansum initial=None", "nansum", (x,), {"initial": None}),
    # where=None is NOT "not passed": numpy reads it as a mask that selects
    # nothing, and the answer differs per function - nansum 0.0, nanprod 1.0,
    # nanmean/nanstd/nanvar nan, nanmax/nanmin a ValueError because fmax/fmin
    # have no identity. Telling it from an omitted argument is what
    # deadlock-audit-where-none-vs-absent-sentinel-bbk62 added the three-state
    # WhereArg for; these cases are that bead's closing probe and would all have
    # returned the UNMASKED answer before it.
    ("nansum where=None", "nansum", (x,), {"where": None}),
    ("nanmean where=None", "nanmean", (x,), {"where": None}),
    ("nanprod where=None", "nanprod", (x,), {"where": None}),
    ("nanstd where=None", "nanstd", (x,), {"where": None}),
    ("nanvar where=None", "nanvar", (x,), {"where": None}),
    ("nanmax where=None", "nanmax", (x,), {"where": None}),
    ("nanmin where=None", "nanmin", (x,), {"where": None}),
    ("nansum where=None keepdims", "nansum", (x,), {"where": None, "keepdims": True}),
    ("nanstd where=None ddof", "nanstd", (x,), {"where": None, "ddof": 1}),
    # And the omitted spelling for the same functions, so the fix is proven to
    # have changed only the explicit-None case.
    ("nansum omitted", "nansum", (x,), {}),
    ("nanmean omitted", "nanmean", (x,), {}),
    ("nanprod omitted", "nanprod", (x,), {}),
    ("nanstd omitted", "nanstd", (x,), {}),
    ("nanvar omitted", "nanvar", (x,), {}),
    # The NON-nan reductions have the same numpy semantic - where=None reduces
    # over nothing, so sum gives 0.0, prod 1.0, mean/std/var raise, max/min
    # raise, any gives False and all gives the identity True. These wrappers
    # take **kwargs and gate every native path on the kwargs dict being empty,
    # so a supplied where= (None included) already delegates - but nothing
    # asserted that, and the assumption is exactly what
    # deadlock-audit-nonnan-reductions-where-none-nh23c was filed over. These
    # cases hold it.
    #
    # `all` uses an input CONTAINING A ZERO on purpose: all(where=None) returns
    # the identity True regardless of input, which coincides with the unmasked
    # answer whenever that answer is already True. An all-nonzero input would
    # make this case vacuous.
    ("sum where=None", "sum", (finite,), {"where": None}),
    ("sum omitted", "sum", (finite,), {}),
    ("prod where=None", "prod", (finite,), {"where": None}),
    ("prod omitted", "prod", (finite,), {}),
    ("mean where=None", "mean", (finite,), {"where": None}),
    ("mean omitted", "mean", (finite,), {}),
    ("std where=None", "std", (finite,), {"where": None}),
    ("var where=None", "var", (finite,), {"where": None}),
    ("max where=None", "max", (finite,), {"where": None}),
    ("min where=None", "min", (finite,), {"where": None}),
    ("any where=None", "any", (finite,), {"where": None}),
    ("any omitted", "any", (finite,), {}),
    ("all where=None with a zero", "all", (with_zero,), {"where": None}),
    ("all omitted with a zero", "all", (with_zero,), {}),
    ("sum where=mask", "sum", (finite,), {"where": mask}),
    ("all where=mask with a zero", "all", (with_zero,), {"where": np.array([True, False, True])}),
]

def outcome(module, name, args, kwargs):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(getattr(module, name)(*args, **kwargs))
        return ("ok", str(result.dtype), tuple(result.shape), result.tobytes().hex())
    except Exception as exc:
        return ("err", type(exc).__name__)

ok = True
for label, name, args, kwargs in cases:
    actual = outcome(fnp, name, args, kwargs)
    expected = outcome(np, name, args, kwargs)
    if actual != expected:
        print(label)
        print(actual)
        print(expected)
        ok = False
print(ok)
print("oracle", platform.node(), np.__version__)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    let mut lines = result.trim().lines().rev();
    let provenance = lines.next().unwrap_or("").trim();
    let verdict = lines.next().unwrap_or("").trim();
    assert_eq!(
        verdict, "True",
        "nan reduction initial=/where= surfaces should match numpy ({provenance}): {result}"
    );
    Ok(())
}

/// NumPy warns once per all-NaN slice ("All-NaN slice encountered") in nanmin/nanmax/
/// nanmedian/nanpercentile/nanquantile, and "Degrees of freedom <= 0 for slice." in nanvar.
/// fnp's generic native tails returned the NaN SILENTLY (30 cells, found by running numpy's
/// own test_nanfunctions against fnp), so `-W error` code and `pytest.warns` checks behaved
/// differently. A NaN native result now recomputes through numpy. The warning LIST (category,
/// message, count) must equal numpy's, as must the value outcome.
#[test]
fn all_nan_slices_emit_numpy_warnings_with_numpy_counts() -> Result<(), String> {
    let script = fnp_script(
        r#"
import warnings
nan = np.nan
inputs = {
    "0d": np.array(nan), "1d-all": np.full(5, nan),
    "2d-row": np.array([[nan, nan, nan], [1.0, 2.0, 3.0]]), "2d-all": np.full((2, 3), nan),
    "big-1d": np.full(4096, nan), "inf-pair": np.array([-np.inf, np.inf, nan]),
}
funcs = {
    "nanmin": lambda m, x, ax: m.nanmin(x, axis=ax), "nanmax": lambda m, x, ax: m.nanmax(x, axis=ax),
    "nanmean": lambda m, x, ax: m.nanmean(x, axis=ax), "nanvar": lambda m, x, ax: m.nanvar(x, axis=ax),
    "nanstd": lambda m, x, ax: m.nanstd(x, axis=ax), "nanmedian": lambda m, x, ax: m.nanmedian(x, axis=ax),
    "nanpercentile": lambda m, x, ax: m.nanpercentile(x, 30, axis=ax),
    "nanquantile": lambda m, x, ax: m.nanquantile(x, 0.3, axis=ax),
    "nanquantile-multi": lambda m, x, ax: m.nanquantile(x, [0.3, 0.6], axis=ax),
}
def run(m, f, x, ax):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = np.asarray(f(m, x, ax)); value = ("ok", str(r.dtype), r.shape, r.tobytes())
        except Exception as exc:
            value = ("err", type(exc).__name__)
    return value, sorted((c.category.__name__, str(c.message)) for c in caught)
bad = []
for fname, f in funcs.items():
    for iname, x in inputs.items():
        for ax in ([None] if x.ndim < 2 else [None, 0, 1]):
            got, want = run(fnp, f, x, ax), run(np, f, x, ax)
            if got != want:
                bad.append(f"{fname}[{iname}, axis={ax}]: fnp={got[1]} numpy={want[1]}")
print(bad if bad else True)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.lines().last().unwrap_or("").trim(),
        "True",
        "all-NaN warnings must match numpy: {result}"
    );
    Ok(())
}

/// With the default linear method, an integer or bool `q` gives integral virtual indices and
/// numpy takes the order statistic with `take`, PRESERVING the input dtype:
/// `np.nanquantile(int8_arr, 1)` is `np.int8`, `np.quantile(int8_arr, [0, 1])` is int8. fnp's
/// kernels interpolated in f64 and returned float64 (60 cells). Float `q` and the
/// discontinuous methods must keep matching as well; they are the control rows.
#[test]
fn integer_q_quantile_preserves_input_dtype_like_numpy() -> Result<(), String> {
    let script = fnp_script(
        r#"
rng = np.random.default_rng(0)
bad = []
for dt in (np.int8, np.int64, np.uint16, np.float64):
    for shape, ax in (((50,), None), ((6, 40), 1), ((6, 40), 0)):
        a = rng.integers(0, 100, shape).astype(dt)
        for name in ("quantile", "nanquantile"):
            for q in (0, 1, [0, 1], (1, 0), np.int64(1), np.array([0, 1]), True, 0.3, [0.3, 1]):
                for method in (None, "lower", "nearest"):
                    kw = {} if method is None else {"method": method}
                    outcomes = []
                    for m in (fnp, np):
                        try:
                            r = getattr(m, name)(a, q, axis=ax, **kw)
                            outcomes.append(("ok", type(r).__name__, str(np.asarray(r).dtype), np.asarray(r).tobytes()))
                        except Exception as exc:
                            outcomes.append(("err", type(exc).__name__))
                    if outcomes[0] != outcomes[1]:
                        bad.append(f"{name}({dt.__name__}{shape}, q={q!r}, axis={ax}, method={method}): fnp={outcomes[0][:3]} numpy={outcomes[1][:3]}")
print(bad[:10] if bad else True)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.lines().last().unwrap_or("").trim(),
        "True",
        "integer-q quantile dtype must match numpy: {result}"
    );
    Ok(())
}

/// float32 flat `nanargmax` / `nanargmin` (`nan_skip_first_extreme_f32`): the first extreme among
/// the non-NaN values, found by a blocked SIMD scan. The negative case a NaN-skipping scan gets
/// wrong: numpy REPLACES NaN with -inf (nanargmax) / +inf (nanargmin) before its argmax / argmin,
/// so when the extreme IS that infinity a NaN before it wins - `[nan, -inf]` is 0, not 1. Also
/// ties across the 256-element blocks and the parallel chunks, signed zeros, all-NaN (ValueError).
#[test]
fn f32_nanargextreme_follows_numpy_nan_replacement() -> Result<(), String> {
    let script = fnp_script(
        r#"
import warnings
warnings.simplefilter("ignore")
rng = np.random.default_rng(20261013)
bad = []
count = 0
def outcome(fn, a):
    try:
        r = fn(a)
        return ("ok", type(r).__name__, int(r))
    except Exception as ex:
        return ("raise", type(ex).__name__, str(ex))
def check(a, label):
    global count
    for name in ("nanargmax", "nanargmin"):
        count += 1
        theirs, ours = outcome(getattr(np, name), a), outcome(getattr(fnp, name), a)
        if theirs != ours:
            bad.append((label, name, a.size, theirs, ours))
for n in [2, 255, 257, 70001, (1 << 23) + 5]:
    x = rng.standard_normal(n).astype(np.float32)
    check(x, "normal")
    y = x.copy(); y[rng.random(n) < 0.3] = np.nan; check(y, "nan")
    check(np.where(rng.random(n) < 0.5, np.float32(-0.0), np.float32(0.0)), "signed zeros")
    for inf in (np.inf, -np.inf):
        y = np.full(n, np.nan, dtype=np.float32); y[n // 2] = inf; check(y, "nan then inf")
    check(np.full(n, np.nan, dtype=np.float32), "all nan")
big = rng.standard_normal((1 << 23) + 5).astype(np.float32)
big[(1 << 22) + 7] = 50.0; big[1 << 23] = 50.0; big[300] = 50.0
check(big, "tie across blocks and chunks")
check(np.array([np.nan, -np.inf], dtype=np.float32), "[nan, -inf]")
print(bad if bad else True, count)
"#
        .into(),
    );
    assert_eq!(numpy_oracle(&script)?, "True 64");
    Ok(())
}

/// numpy's nanprod is `prod` of its NaN -> 1 copy, and that multiply.reduce reports "underflow
/// encountered in reduce" for a lane whose product lands below the smallest normal. fnp's float64
/// routes (full reduction and per-axis) computed it silently. Products that underflow - to zero and
/// to a subnormal - overflow and stay normal, NaNs mixed in, flat and along either axis, with and
/// without keepdims, must give numpy's bytes, warnings and exceptions under the default errstate
/// and errstate(all=) warn / raise / ignore.
#[test]
fn float64_nanprod_reports_numpys_reduce_underflow() -> Result<(), String> {
    let script = fnp_script(
        r#"
import warnings

def outcome(m, a, axis, keepdims, mode):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with (np.errstate() if mode == "default" else np.errstate(all=mode)):
                r = np.asarray(m.nanprod(a, axis=axis, keepdims=keepdims))
            got = ("ok", r.dtype.str, r.shape, r.tobytes())
        except Exception as ex:
            got = (type(ex).__name__, str(ex))
    return got, [str(w.message) for w in caught]

rng = np.random.default_rng(73)
mixed = rng.random(4096) * 0.01 + 0.995
mixed[::97] = np.nan
cases = {
    "underflow to zero, flat": (np.full(2048, 0.7), None),
    "underflow, rows": (np.full((64, 2048), 0.7), 1),
    "underflow, columns": (np.full((2048, 64), 0.7), 0),
    "subnormal product": (np.array([1e-300, 1e-10, np.nan, 3.0]), None),
    "overflow": (np.full(64, 1e10), None),
    "normal with nans": (mixed, None),
    "normal with nans, rows": (mixed.reshape(64, 64), 1),
}
cells, bad = 0, []
for label, (a, axis) in cases.items():
    for keepdims in (False, True):
        for mode in ("default", "warn", "raise", "ignore"):
            cells += 1
            if outcome(fnp, a, axis, keepdims, mode) != outcome(np, a, axis, keepdims, mode):
                bad.append(f"{label} keepdims={keepdims} {mode}")
print(cells, bad)
"#
        .into(),
    );
    let result = numpy_oracle(&script)?;
    assert_eq!(
        result.lines().last().unwrap_or("").trim(),
        "56 []",
        "float64 nanprod must report numpy's reduce underflow: {result}"
    );
    Ok(())
}

#[test]
fn integer_and_bool_nan_reductions_are_the_plain_reductions() -> Result<(), String> {
    // numpy's nansum / nanprod / nanmean of an integer or bool array ARE np.sum / np.prod /
    // np.mean with the same arguments (`_replace_nan` returns no mask), and its nanmax / nanmin
    // are fmax / fmin reductions that answer as max / min over NaN-free data; fnp answers them
    // through its own sum / prod / mean / max / min. Every argument form must give numpy's
    // dtype, shape, values, `out` identity and error - an EMPTY nanmax raises numpy's "fmax"
    // text, not "maximum" - and numpy's nan-function must not run on a non-empty exact integer
    // array. A byte-swapped integer and a matrix keep their old route.
    let script = fnp_script(
        r#"
import warnings
def describe(r):
    a = np.asarray(r)
    return (type(r).__name__, a.dtype.str, a.dtype.char, a.shape, repr(a.tolist()))
def outcome(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ("ok", describe(fn(*args, **kwargs)))
        except Exception as exc:
            return ("raise", type(exc).__name__, str(exc))
rng = np.random.default_rng(31)
cells, bad = 0, []
arrays = {}
for code in ("?", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"):
    dt = np.dtype(code)
    if dt.kind == "b":
        arrays[code] = rng.integers(0, 2, (4, 6)).astype(dt)
    else:
        info = np.iinfo(dt)
        arrays[code] = rng.integers(max(info.min, -120), min(info.max, 120), (4, 6)).astype(dt)
arrays["byteswapped >i8"] = np.arange(24, dtype=">i8").reshape(4, 6)
arrays["empty"] = np.zeros((0, 3), dtype=np.int64)
arrays["0-d"] = np.array(7, dtype=np.int32)
arrays["overflow int8"] = np.full((4, 6), 100, dtype=np.int8)
arrays["matrix"] = np.matrix(np.arange(6).reshape(2, 3))
forms = [((), {}), ((), {"axis": 0}), ((), {"axis": -1}), ((), {"axis": (0, 1)}), ((), {"axis": 3}),
         ((), {"keepdims": True}), ((), {"keepdims": False}), ((), {"dtype": np.float32}),
         ((), {"dtype": np.int8}), ((), {"where": True}), ((), {"axis": 0, "where": "row"})]
for name in ("nansum", "nanprod", "nanmean", "nanmax", "nanmin"):
    ours, theirs = getattr(fnp, name), getattr(np, name)
    extra = [((), {"initial": 5})] if name != "nanmean" else []
    for label, a in arrays.items():
        for args, kwargs in forms + extra:
            kw = dict(kwargs)
            if kw.get("where") == "row":
                if a.ndim != 2:
                    continue
                kw["where"] = np.arange(a.shape[1]) % 2 == 0
            cells += 1
            if outcome(ours, a, *args, **kw) != outcome(theirs, a, *args, **kw):
                bad.append(f"{name} {label} {kw}")
        if type(a) is np.ndarray and a.ndim == 2 and a.dtype.kind in "iub" and a.shape[0]:
            res_dtype = theirs(a, axis=0).dtype
            o1, o2 = np.empty(a.shape[1], res_dtype), np.empty(a.shape[1], res_dtype)
            r1, r2 = ours(a, axis=0, out=o1), theirs(a, axis=0, out=o2)
            cells += 1
            if (r1 is not o1) != (r2 is not o2) or not np.array_equal(o1, o2):
                bad.append(f"{name} {label} out=")
    real, calls = getattr(np, name), []
    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    setattr(np, name, spy)
    try:
        for code in ("b", "l", "q", "Q", "?"):
            ours(arrays[code]); ours(arrays[code], axis=0)
    finally:
        setattr(np, name, real)
    if calls:
        bad.append(f"{name} reached numpy's {name} {len(calls)} times on exact integer arrays")
print(cells, bad[:8])
"#
        .into(),
    );
    let out = numpy_oracle(&script)?;
    let (cells, bad) = out.trim().split_once(' ').unwrap_or(("0", &out));
    assert_eq!(
        bad, "[]",
        "integer nan reductions must be numpy's plain reductions: {out}"
    );
    assert!(
        cells.parse::<usize>().unwrap_or(0) > 500,
        "cell table shrank: {out}"
    );
    Ok(())
}
