//! Conformance matrix: reductions family.
//!
//! Drives the same harness through reduction ufuncs against numpy.
//! Functions covered: sum, prod, min, max, mean, median, std, var,
//! ptp, all, any, argmin, argmax, cumsum, cumprod. Edge axes:
//! axis=None / 0 / 1, keepdims=True/False, empty input, NaN
//! propagation, dtype promotion (int → float64 for mean/var/std).

mod common;

use common::{CompareMode, RequirementLevel, Totals, run_case, with_fnp_and_numpy};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

#[test]
fn standalone_statistics_use_the_requested_accumulator_on_the_original_input() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
cases = [
    # Narrow integer addition wraps before the mean divides.
    ("mean", [120, 120, 119, 119], "int8", 0),
    # The default float16 mean widens; an explicit float16 accumulator does not.
    ("mean", [40000, 40000, 40000, 40000], "float16", 0),
    # Subtract the float32 mean from the original float64 values.
    ("var", [2**25+1, 2**25-1, 2**25+1, 2**25-1], "float32", 0),
    ("std", [2**25+1, 2**25-1, 2**25+1, 2**25-1], "float32", 1),
]
with np.errstate(all="ignore"):
    for name, values, dtype, ddof in cases:
        reference = np.array(values, dtype="float64").reshape(2, 2)
        native = fnp.PyNdArray(reference)
        op = getattr(np, name)
        for axis in [None, 0, -1, (0, 1), (), (-1,)]:
            kwargs = dict(axis=axis, dtype=dtype, keepdims=True)
            if name != "mean":
                kwargs["ddof"] = ddof
            expected = op(reference, **kwargs)
            for result in (getattr(native, name)(**kwargs), op(native, **kwargs)):
                assert isinstance(result, fnp.PyNdArray)
                actual = np.asarray(result)
                np.testing.assert_array_equal(actual, expected, strict=True)
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_arithmetic_reductions_combine_dtype_masks_and_exact_seeds() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
for op, ufunc in [(np.sum, np.add), (np.prod, np.multiply)]:
    values = np.array([120, 120, -12, -127, 31, 45, 22, -2], dtype="int16").reshape(2, 2, 2)
    native = fnp.PyNdArray(values)
    for mask in [True, False, None, [[[True, False]], [[False, True]]]]:
        for axis in [None, 0, (), (-1, 0)]:
            kwargs = dict(axis=axis, where=mask, initial=3, dtype=np.int8, keepdims=True)
            expected = op(values, **kwargs)
            for actual in [getattr(native, op.__name__)(**kwargs), op(native, **kwargs),
                           ufunc.reduce(native, **kwargs)]:
                np.testing.assert_array_equal(np.asarray(actual), expected, strict=True)
    np.testing.assert_array_equal(np.asarray(ufunc.reduce(native)), ufunc.reduce(values), strict=True)

    seed = 2**64 - 3
    positive = np.ones((2, 1), dtype=np.uint64)
    native = fnp.PyNdArray(positive)
    for kwargs in [dict(initial=seed), dict(axis=(), initial=seed)]:
        result = op(native, **kwargs)
        np.testing.assert_array_equal(result if np.isscalar(result) else np.asarray(result),
                                      op(positive, **kwargs))
    with np.testing.assert_raises(OverflowError):
        op(native, initial=256, dtype=np.uint8)
    with np.testing.assert_raises(TypeError):
        op(native, where=np.array([1], dtype="int32"))

for op, values, seed in [
    (np.sum, [[-1e16, -1e16], [1., 1.]], 1e16),
    (np.prod, [[1e-100, 1e-100], [1e100, 1e100]], 1e-250),
]:
    values = np.array(values)
    kwargs = dict(axis=(0,), initial=seed)
    np.testing.assert_array_equal(np.asarray(op(fnp.PyNdArray(values), **kwargs)),
                                  op(values, **kwargs), strict=True)
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_statistics_combine_masks_means_and_real_corrections() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings
with warnings.catch_warnings(), np.errstate(all="ignore"):
    warnings.simplefilter("ignore", RuntimeWarning)
    for dtype in [np.int16, np.float16, np.float32, np.complex64]:
        x = np.arange(12).reshape(2, 2, 3).astype(dtype)
        if dtype == np.complex64:
            x += 1j * x[::-1]
        a = fnp.PyNdArray(x)
        for axis in [None, 0, (), (-1, 0)]:
            for mask in [True, False, np.array([True, False, True])]:
                kw = dict(axis=axis, keepdims=True, where=mask)
                ref_mean = np.mean(x, **kw)
                actual_mean = a.mean(**kw)
                for actual in [actual_mean, np.mean(a, **kw)]:
                    np.testing.assert_array_equal(np.asarray(actual), ref_mean, strict=True)
                for op in [np.var, np.std]:
                    for extra in [dict(ddof=-1.5), dict(correction=0.5),
                                  dict(ddof=0, correction=-1, mean=ref_mean + 1),
                                  dict(ddof=1, mean=ref_mean)]:
                        expected = op(x, **kw, **extra)
                        for actual in [getattr(a, op.__name__)(**kw, **extra), op(a, **kw, **extra)]:
                            np.testing.assert_allclose(np.asarray(actual), expected,
                                                       rtol=2*np.finfo(expected.dtype).eps,
                                                       atol=0, strict=True)
                    native_mean = op(a, **kw, mean=actual_mean)
                    np.testing.assert_array_equal(np.asarray(native_mean),
                                                  op(x, **kw, mean=ref_mean), strict=True)

    kw = dict(axis=(-1, 0), dtype="float32", where=[True, False, True], keepdims=True)
    x = np.arange(12, dtype="float64").reshape(2, 2, 3)
    a = fnp.PyNdArray(x)
    for op in [np.mean, np.var, np.std]:
        np.testing.assert_array_equal(np.asarray(op(a, **kw)), op(x, **kw), strict=True)
        with np.testing.assert_raises(TypeError):
            op(a, where=None)
        empty = x[:0]
        missing = dict(where=None, axis=0, keepdims=True)
        np.testing.assert_array_equal(np.asarray(op(fnp.PyNdArray(empty), **missing)),
                                      op(empty, **missing), strict=True)
    for op in [np.var, np.std]:
        with np.testing.assert_raises(ValueError):
            op(a, ddof=0.5, correction=-1)
        with np.testing.assert_raises(TypeError):
            op(a, correction=None)
        with np.testing.assert_raises(ValueError):
            op(a, mean=np.ones(5))
    for op in [np.var, np.std, np.nanvar, np.nanstd]:
        with np.testing.assert_raises(ValueError):
            op(a, ddof=1, correction=None)
    with np.testing.assert_raises(TypeError):
        a.mean(where=np.ones(3, dtype="int32"))
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

#[test]
fn standalone_quantiles_preserve_joint_axes_and_method_on_numpy_dispatch() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
import warnings
x = np.array([3.5, np.nan, 2., 4., -1., 5., -3., 0., 1., 8., 9., 4.5]).reshape(2, 2, 3)
a = fnp.PyNdArray(x)
methods = ["linear", "lower", "higher", "nearest", "midpoint", "inverted_cdf",
           "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
           "hazen", "weibull", "median_unbiased", "normal_unbiased"]
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    for name in ("quantile", "nanquantile", "percentile", "nanpercentile"):
        op = getattr(np, name)
        q = 37.5 if "percentile" in name else 0.375
        for axis in [None, 0, (), (-1, 0)]:
            for method in methods:
                kw = dict(axis=axis, method=method, keepdims=True)
                expected = op(x, q, **kw)
                for result in [getattr(a, name)(q, **kw), op(a, q, **kw),
                               op(a, q, axis, None, False, method, True)]:
                    np.testing.assert_allclose(np.asarray(result), expected, strict=True)
        with np.testing.assert_raises(ValueError):
            op(a, q, axis=(0, -3))
        with np.testing.assert_raises(ValueError):
            op(a, q, method="misspelled")
        with np.testing.assert_raises(TypeError):
            op(a, q, 1, axis=0)

wide = np.arange(24, dtype=np.uint64).reshape(2, 3, 4) + np.uint64(2**63)
expected = np.quantile(wide, 0.5, axis=(0, 2), method="lower")
result = np.quantile(fnp.PyNdArray(wide), 0.5, axis=(0, 2), method="lower")
np.testing.assert_array_equal(np.asarray(result), expected, strict=True)
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

fn no_kwargs<'py>(_py: Python<'py>) -> PyResult<Option<pyo3::Bound<'py, PyDict>>> {
    Ok(None)
}

#[test]
fn standalone_numpy_dispatch_binds_the_positional_reduction_signature() {
    with_fnp_and_numpy(|py, module, numpy| {
        let locals = PyDict::new(py);
        locals.set_item("fnp", module)?;
        locals.set_item("np", numpy)?;
        py.run(
            pyo3::ffi::c_str!(
                r#"
values = np.arange(12, dtype="int16").reshape(2, 2, 3)
native = fnp.PyNdArray(values)
for op, args in [
    (np.sum, ((0, -1), np.int8, None, True, 7, [[[True, False, True]]])),
    (np.prod, ((), np.int16, None, False, 3)),
    (np.mean, (1, np.float32, None, True)),
    (np.var, ((1, 2), np.float64, None, 1, True)),
    (np.std, (0, np.float64, None, 1, True)),
]:
    expected = op(values, *args)
    np.testing.assert_array_equal(np.asarray(op(native, *args)), expected, strict=True)
    with np.testing.assert_raises(TypeError):
        op(native, args[0], axis=args[0])
"#
            ),
            Some(&locals),
            Some(&locals),
        )?;
        Ok(())
    });
}

fn np_int_1d<'py>(
    py: Python<'py>,
    items: Vec<i64>,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyAny>> {
    py.import("numpy")?.getattr("array")?.call1((items,))
}

fn np_int_1d_dtype<'py>(
    py: Python<'py>,
    items: Vec<i64>,
    dtype: &str,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyAny>> {
    let numpy = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr(dtype)?)?;
    numpy.getattr("array")?.call((items,), Some(&kwargs))
}

fn np_float_1d<'py>(
    py: Python<'py>,
    items: Vec<f64>,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyAny>> {
    py.import("numpy")?.getattr("array")?.call1((items,))
}

fn np_int_2d<'py>(
    py: Python<'py>,
    rows: Vec<Vec<i64>>,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyAny>> {
    py.import("numpy")?.getattr("array")?.call1((rows,))
}

fn np_complex_1d<'py>(
    py: Python<'py>,
    values: &[(f64, f64)],
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyAny>> {
    let np = py.import("numpy")?;
    let complex_list: Vec<_> = values
        .iter()
        .map(|(r, i)| pyo3::types::PyComplex::from_doubles(py, *r, *i))
        .collect();
    let arr = np.getattr("array")?.call1((complex_list,))?;
    arr.call_method1("astype", (np.getattr("complex128")?,))
}

fn axis_kwargs<'py>(py: Python<'py>, axis: i64) -> PyResult<Option<pyo3::Bound<'py, PyDict>>> {
    let kw = PyDict::new(py);
    kw.set_item("axis", axis)?;
    Ok(Some(kw))
}

fn axis_keepdims<'py>(
    py: Python<'py>,
    axis: i64,
    keepdims: bool,
) -> PyResult<Option<pyo3::Bound<'py, PyDict>>> {
    let kw = PyDict::new(py);
    kw.set_item("axis", axis)?;
    kw.set_item("keepdims", keepdims)?;
    Ok(Some(kw))
}

fn dtype_kwargs<'py>(py: Python<'py>, dtype: &str) -> PyResult<Option<pyo3::Bound<'py, PyDict>>> {
    let numpy = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", numpy.getattr(dtype)?)?;
    Ok(Some(kw))
}

fn axis_dtype_keepdims<'py>(
    py: Python<'py>,
    axis: i64,
    dtype: &str,
    keepdims: bool,
) -> PyResult<Option<pyo3::Bound<'py, PyDict>>> {
    let numpy = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("axis", axis)?;
    kw.set_item("dtype", numpy.getattr(dtype)?)?;
    kw.set_item("keepdims", keepdims)?;
    Ok(Some(kw))
}

#[test]
fn conformance_reductions_matrix() {
    static TOTALS: Totals = Totals::new();

    with_fnp_and_numpy(|py, module, numpy| {
        let t = &TOTALS;

        // ─── sum ────────────────────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-1d-int",
            "sum",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4, 5])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-2d-axis-none",
            "sum",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_int_2d(py, vec![vec![1, 2], vec![3, 4], vec![5, 6]])?],
                )
            },
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-2d-axis-0",
            "sum",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_int_2d(py, vec![vec![1, 2], vec![3, 4], vec![5, 6]])?],
                )
            },
            |py| axis_kwargs(py, 0),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-2d-axis-1-keepdims",
            "sum",
            RequirementLevel::Should,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_2d(py, vec![vec![1, 2], vec![3, 4]])?]),
            |py| axis_keepdims(py, 1, true),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-empty",
            "sum",
            RequirementLevel::Should,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-explicit-dtype-float32",
            "sum",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d_dtype(py, vec![1, 2, 3, 4, 5], "int16")?]),
            |py| dtype_kwargs(py, "float32"),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-axis-explicit-dtype-keepdims",
            "sum",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_int_2d(py, vec![vec![1, 2], vec![3, 4], vec![5, 6]])?],
                )
            },
            |py| axis_dtype_keepdims(py, 0, "int64", true),
        );

        // ─── prod ───────────────────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-prod-1d",
            "prod",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-prod-empty",
            "prod",
            RequirementLevel::Should,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-prod-explicit-dtype-float64",
            "prod",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d_dtype(py, vec![2, 3, 4], "int16")?]),
            |py| dtype_kwargs(py, "float64"),
        );

        // ─── min / max ──────────────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-min-1d",
            "min",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![3, 1, 4, 1, 5, 9])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-max-2d-axis-0",
            "max",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_int_2d(py, vec![vec![5, 1], vec![2, 8], vec![3, 4]])?],
                )
            },
            |py| axis_kwargs(py, 0),
        );

        // ─── mean / median / std / var ──────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-mean-int-promotes-float",
            "mean",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4, 5])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-mean-2d-axis-1",
            "mean",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_2d(py, vec![vec![1, 2, 3], vec![4, 5, 6]])?]),
            |py| axis_kwargs(py, 1),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-mean-explicit-dtype-float32",
            "mean",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d_dtype(py, vec![1, 2, 3, 4, 5], "int16")?]),
            |py| dtype_kwargs(py, "float32"),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-median-odd-len",
            "median",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 3, 5, 7, 9])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-median-even-len",
            "median",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4, 5, 6])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-std-default",
            "std",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_float_1d(py, vec![1.0, 2.0, 3.0, 4.0, 5.0])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-var-default",
            "var",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_float_1d(py, vec![1.0, 2.0, 3.0, 4.0, 5.0])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-var-ddof-1",
            "var",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_float_1d(py, vec![1.0, 2.0, 3.0, 4.0, 5.0])?]),
            |py| {
                let kw = PyDict::new(py);
                kw.set_item("ddof", 1_i64)?;
                Ok(Some(kw))
            },
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-var-explicit-dtype-float32",
            "var",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d_dtype(py, vec![1, 2, 3, 4, 5], "int16")?]),
            |py| dtype_kwargs(py, "float32"),
        );

        // ─── ptp ────────────────────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-ptp-1d",
            "ptp",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![3, 1, 4, 1, 5, 9, 2, 6])?]),
            no_kwargs,
        );

        // ─── all / any ──────────────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-all-true",
            "all",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-all-with-zero",
            "all",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 0, 3])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-any-all-zero",
            "any",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![0, 0, 0])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-any-empty",
            "any",
            RequirementLevel::Should,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![])?]),
            no_kwargs,
        );

        // ─── argmin / argmax ─────────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-argmin-1d",
            "argmin",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![3, 1, 4, 1, 5, 9])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-argmax-2d-axis-1",
            "argmax",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_2d(py, vec![vec![5, 1, 8], vec![2, 9, 3]])?]),
            |py| axis_kwargs(py, 1),
        );

        // ─── cumsum / cumprod ───────────────────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumsum-1d",
            "cumsum",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4, 5])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumsum-2d-axis-0",
            "cumsum",
            RequirementLevel::Should,
            CompareMode::Strict,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_int_2d(py, vec![vec![1, 2], vec![3, 4], vec![5, 6]])?],
                )
            },
            |py| axis_kwargs(py, 0),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumsum-explicit-dtype-int64",
            "cumsum",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d_dtype(py, vec![1, 2, 3, 4, 5], "int16")?]),
            |py| dtype_kwargs(py, "int64"),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumprod-1d",
            "cumprod",
            RequirementLevel::Must,
            CompareMode::Strict,
            t,
            |py| PyTuple::new(py, [np_int_1d(py, vec![1, 2, 3, 4])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumprod-explicit-dtype-float64",
            "cumprod",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_int_1d_dtype(py, vec![2, 3, 4], "int16")?]),
            |py| dtype_kwargs(py, "float64"),
        );

        // ─── NaN propagation in float reducers ──────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-mean-with-nan-propagates",
            "mean",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_float_1d(py, vec![1.0, f64::NAN, 3.0])?]),
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-with-inf",
            "sum",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_float_1d(py, vec![1.0, f64::INFINITY, 3.0])?]),
            no_kwargs,
        );

        // ─── NaN-aware reducers (May tier — niche) ─────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-nansum-with-nan",
            "nansum",
            RequirementLevel::May,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_float_1d(py, vec![1.0, f64::NAN, 3.0, f64::NAN, 5.0])?],
                )
            },
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-nansum-explicit-dtype-float32",
            "nansum",
            RequirementLevel::Must,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_float_1d(py, vec![1.0, f64::NAN, 3.0, f64::NAN, 5.0])?],
                )
            },
            |py| dtype_kwargs(py, "float32"),
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-nanmean-with-nan",
            "nanmean",
            RequirementLevel::May,
            CompareMode::Close,
            t,
            |py| PyTuple::new(py, [np_float_1d(py, vec![1.0, f64::NAN, 3.0])?]),
            no_kwargs,
        );

        // ─── complex dtype tests (SHOULD) ──────────────────────────────
        run_case(
            py,
            &module,
            &numpy,
            "reductions-sum-complex",
            "sum",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_complex_1d(py, &[(1.0, 1.0), (2.0, -1.0), (3.0, 2.0)])?],
                )
            },
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-prod-complex",
            "prod",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_complex_1d(py, &[(1.0, 1.0), (2.0, -1.0), (0.5, 0.5)])?],
                )
            },
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-mean-complex",
            "mean",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_complex_1d(py, &[(1.0, 1.0), (2.0, -1.0), (3.0, 2.0)])?],
                )
            },
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumsum-complex",
            "cumsum",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_complex_1d(py, &[(1.0, 1.0), (2.0, -1.0), (3.0, 2.0)])?],
                )
            },
            no_kwargs,
        );
        run_case(
            py,
            &module,
            &numpy,
            "reductions-cumprod-complex",
            "cumprod",
            RequirementLevel::Should,
            CompareMode::Close,
            t,
            |py| {
                PyTuple::new(
                    py,
                    [np_complex_1d(py, &[(1.0, 1.0), (2.0, -1.0), (0.5, 0.5)])?],
                )
            },
            no_kwargs,
        );

        Ok(())
    });

    let summary = TOTALS.summarize("reductions");
    eprintln!("\n=== fnp-python conformance matrix: reductions ===");
    eprintln!("{summary}");
    let failures = TOTALS.fail_count.load(std::sync::atomic::Ordering::Relaxed);
    if failures > 0 {
        panic!(
            "{failures} conformance case(s) failed in reductions family \
             (MUST failures already panicked; SHOULD/MAY failures aggregated above)"
        );
    }
}
