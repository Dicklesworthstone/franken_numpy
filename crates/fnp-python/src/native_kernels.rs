//! Independent pure-Rust execution kernels for `fnp_python` across all five
//! core NumPy domains: ufunc, reduction, broadcasting, slicing/views, and linear algebra.
//!
//! Every numerical and structural computation in this module executes in safe Rust
//! using `fnp-ndarray`, `fnp-dtype`, `fnp-ufunc`, and `fnp-linalg`. NumPy is used
//! strictly through [`crate::interchange`] for container/buffer interchange (never
//! for numerical computation).

use crate::execution_profile::{record_interchange, record_native, strict_refusal_err};
use crate::interchange::{
    CheckedBufferInfo, alloc_empty_container, build_zero_copy_view, compute_view_byte_span,
    ensure_ndarray_container, export_scalar_from_storage, export_storage_as_ndarray,
    export_ufunc_array, inspect_ndarray_buffer, logical_shape, read_any_as_ufunc_array,
    write_ufunc_array_to_out,
};
use crate::{
    PyDType, UFuncKind, cached_numpy, cached_numpy_linalg_error, map_ufunc_error, numpy_axis_error,
};
use fnp_dtype::{ArrayStorage, DType};
use fnp_ndarray::{
    MemoryOrder, broadcast_shape, broadcast_shapes, contiguous_strides, element_count,
    fix_unknown_dimension, views_overlap,
};
use fnp_ufunc::{BinaryOp, UFuncArray, UFuncError, UnaryOp};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyComplex, PyDict, PyFloat, PyInt, PyString, PyTuple};

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn map_linalg_error(py: Python<'_>, err: impl std::fmt::Display) -> PyErr {
    let msg = err.to_string();
    match cached_numpy_linalg_error(py).and_then(|cls| cls.call1((msg.as_str(),))) {
        Ok(val) => PyErr::from_value(val),
        Err(_) => PyValueError::new_err(msg),
    }
}

fn map_ufunc_err_py(py: Python<'_>, err: UFuncError) -> PyErr {
    match err {
        UFuncError::AxisOutOfBounds { axis, ndim } => numpy_axis_error(py, axis, ndim),
        UFuncError::EmptyReduction { op } => PyValueError::new_err(format!(
            "zero-size array to reduction operation {op} which has no identity"
        )),
        other => map_ufunc_error(other),
    }
}

fn parse_shape_tuple(obj: &Bound<'_, PyAny>, allow_negative: bool) -> PyResult<Vec<isize>> {
    if obj.is_instance_of::<PyBool>() {
        return Ok(vec![isize::from(obj.is_truthy()?)]);
    }
    if let Ok(single) = obj.extract::<isize>() {
        if !allow_negative && single < 0 {
            return Err(PyValueError::new_err(
                "all elements of shape must be non-negative",
            ));
        }
        return Ok(vec![single]);
    }
    let mut dims = Vec::new();
    for item in obj.try_iter()? {
        let dim: isize = item?.extract()?;
        if !allow_negative && dim < 0 {
            return Err(PyValueError::new_err(
                "all elements of shape must be non-negative",
            ));
        }
        dims.push(dim);
    }
    Ok(dims)
}

fn parse_usize_shape(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let signed = parse_shape_tuple(obj, false)?;
    signed
        .into_iter()
        .map(|d| {
            usize::try_from(d)
                .map_err(|_| PyValueError::new_err("all elements of shape must be non-negative"))
        })
        .collect()
}

fn normalize_axis_strict(py: Python<'_>, axis: isize, ndim: usize) -> PyResult<usize> {
    let nd = ndim as isize;
    let norm = if axis < 0 { axis + nd } else { axis };
    if norm < 0 || norm >= nd {
        return Err(numpy_axis_error(py, axis, ndim));
    }
    Ok(norm as usize)
}

fn parse_optional_axes(
    py: Python<'_>,
    axis: Option<&Bound<'_, PyAny>>,
    ndim: usize,
) -> PyResult<Option<Vec<usize>>> {
    let Some(ax_obj) = axis else {
        return Ok(None);
    };
    if ax_obj.is_none() {
        return Ok(None);
    }
    if let Ok(single) = ax_obj.extract::<isize>() {
        if ax_obj.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "'bool' object cannot be interpreted as an integer axis",
            ));
        }
        return Ok(Some(vec![normalize_axis_strict(py, single, ndim)?]));
    }
    let raw: Vec<isize> = ax_obj.extract()?;
    let mut out = Vec::with_capacity(raw.len());
    for a in raw {
        let norm = normalize_axis_strict(py, a, ndim)?;
        if out.contains(&norm) {
            return Err(PyValueError::new_err("duplicate value in 'axis'"));
        }
        out.push(norm);
    }
    Ok(Some(out))
}

/// Identifies Python weak scalars (`bool`, `int`, `float`, `complex`) so binary ufuncs
/// follow NumPy 2.x NEP 50 promotion semantics when mixed with typed arrays.
#[derive(Clone, Copy)]
enum WeakScalar {
    Bool(bool),
    Int(i128),
    Float(f64),
    Complex(f64, f64),
}

fn detect_weak_scalar(obj: &Bound<'_, PyAny>) -> Option<WeakScalar> {
    if obj.is_exact_instance_of::<PyBool>() {
        return obj.extract::<bool>().ok().map(WeakScalar::Bool);
    }
    if obj.is_exact_instance_of::<PyInt>() {
        return obj.extract::<i128>().ok().map(WeakScalar::Int);
    }
    if obj.is_exact_instance_of::<PyFloat>() {
        return obj.extract::<f64>().ok().map(WeakScalar::Float);
    }
    if obj.is_exact_instance_of::<PyComplex>() {
        let re = obj.getattr("real").ok()?.extract::<f64>().ok()?;
        let im = obj.getattr("imag").ok()?.extract::<f64>().ok()?;
        return Some(WeakScalar::Complex(re, im));
    }
    None
}

fn int_fits_dtype(val: i128, dt: DType) -> bool {
    match dt {
        DType::I8 => (i128::from(i8::MIN)..=i128::from(i8::MAX)).contains(&val),
        DType::I16 => (i128::from(i16::MIN)..=i128::from(i16::MAX)).contains(&val),
        DType::I32 => (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&val),
        DType::I64 => (i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&val),
        DType::U8 => (0..=i128::from(u8::MAX)).contains(&val),
        DType::U16 => (0..=i128::from(u16::MAX)).contains(&val),
        DType::U32 => (0..=i128::from(u32::MAX)).contains(&val),
        DType::U64 => (0..=i128::from(u64::MAX)).contains(&val),
        DType::F16 | DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128 => true,
        _ => false,
    }
}

/// Applies NEP 50 weak-scalar promotion against a strongly typed array `DType`.
fn promote_array_with_weak_scalar(arr_dt: DType, scalar: WeakScalar) -> PyResult<DType> {
    match scalar {
        WeakScalar::Bool(_) => Ok(fnp_dtype::promote(arr_dt, DType::Bool)),
        WeakScalar::Int(v) => {
            if arr_dt == DType::Bool {
                if int_fits_dtype(v, DType::I64) {
                    Ok(DType::I64)
                } else if int_fits_dtype(v, DType::U64) {
                    Ok(DType::U64)
                } else {
                    Err(PyValueError::new_err(
                        "Python int too large to convert to C long",
                    ))
                }
            } else if arr_dt.is_integer() {
                if int_fits_dtype(v, arr_dt) {
                    Ok(arr_dt)
                } else {
                    Err(pyo3::exceptions::PyOverflowError::new_err(format!(
                        "Python integer {v} out of bounds for {}",
                        PyDType::canonical_name(arr_dt)
                    )))
                }
            } else {
                // Float / complex array + Python int keeps the array's precision.
                Ok(arr_dt)
            }
        }
        WeakScalar::Float(_) => match arr_dt {
            DType::F16 | DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128 => {
                Ok(arr_dt)
            }
            _ => Ok(DType::F64),
        },
        WeakScalar::Complex(_, _) => match arr_dt {
            DType::F16 | DType::F32 | DType::Complex64 => Ok(DType::Complex64),
            _ => Ok(DType::Complex128),
        },
    }
}

fn weak_scalar_to_ufunc_array(scalar: WeakScalar, target: DType) -> PyResult<UFuncArray> {
    let storage = match (scalar, target) {
        (WeakScalar::Bool(b), DType::Bool) => ArrayStorage::Bool(vec![b]),
        (WeakScalar::Int(v), DType::I8) => ArrayStorage::I8(vec![v as i8]),
        (WeakScalar::Int(v), DType::I16) => ArrayStorage::I16(vec![v as i16]),
        (WeakScalar::Int(v), DType::I32) => ArrayStorage::I32(vec![v as i32]),
        (WeakScalar::Int(v), DType::I64) => ArrayStorage::I64(vec![v as i64]),
        (WeakScalar::Int(v), DType::U8) => ArrayStorage::U8(vec![v as u8]),
        (WeakScalar::Int(v), DType::U16) => ArrayStorage::U16(vec![v as u16]),
        (WeakScalar::Int(v), DType::U32) => ArrayStorage::U32(vec![v as u32]),
        (WeakScalar::Int(v), DType::U64) => ArrayStorage::U64(vec![v as u64]),
        (WeakScalar::Int(v), DType::F16) => {
            ArrayStorage::F16(vec![fnp_dtype::f16_from_f64(v as f64)])
        }
        (WeakScalar::Int(v), DType::F32) => ArrayStorage::F32(vec![v as f32]),
        (WeakScalar::Int(v), DType::F64) => ArrayStorage::F64(vec![v as f64]),
        (WeakScalar::Int(v), DType::Complex64) => ArrayStorage::Complex64(vec![(v as f32, 0.0)]),
        (WeakScalar::Int(v), DType::Complex128) => ArrayStorage::Complex128(vec![(v as f64, 0.0)]),
        (WeakScalar::Float(f), DType::F16) => ArrayStorage::F16(vec![fnp_dtype::f16_from_f64(f)]),
        (WeakScalar::Float(f), DType::F32) => ArrayStorage::F32(vec![f as f32]),
        (WeakScalar::Float(f), DType::F64) => ArrayStorage::F64(vec![f]),
        (WeakScalar::Float(f), DType::Complex64) => ArrayStorage::Complex64(vec![(f as f32, 0.0)]),
        (WeakScalar::Float(f), DType::Complex128) => ArrayStorage::Complex128(vec![(f, 0.0)]),
        (WeakScalar::Complex(r, i), DType::Complex64) => {
            ArrayStorage::Complex64(vec![(r as f32, i as f32)])
        }
        (WeakScalar::Complex(r, i), DType::Complex128) => ArrayStorage::Complex128(vec![(r, i)]),
        (WeakScalar::Bool(b), other) => {
            let base = UFuncArray::from_storage(vec![], ArrayStorage::Bool(vec![b]))
                .map_err(map_ufunc_error)?;
            let (casted, _) = base
                .cast_numeric_with_flags(other)
                .map_err(map_ufunc_error)?;
            return Ok(casted);
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "cannot convert Python scalar to dtype {}",
                PyDType::canonical_name(target)
            )));
        }
    };
    UFuncArray::from_storage(vec![], storage).map_err(map_ufunc_error)
}

fn is_scalar_input(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    if detect_weak_scalar(obj).is_some() {
        return true;
    }
    if let Ok(generic) = crate::cached_numpy_generic(py)
        && obj.is_instance(generic).unwrap_or(false)
    {
        return true;
    }
    false
}

fn resolve_optional_dtype(dtype: Option<&Bound<'_, PyAny>>) -> PyResult<Option<DType>> {
    match dtype {
        None => Ok(None),
        Some(d) if d.is_none() => Ok(None),
        Some(d) => PyDType::resolve_spec(Some(d)).map(Some),
    }
}

fn ufunc_kind_to_binary_op(kind: UFuncKind) -> BinaryOp {
    match kind {
        UFuncKind::Add => BinaryOp::Add,
        UFuncKind::Subtract => BinaryOp::Sub,
        UFuncKind::Multiply => BinaryOp::Mul,
        UFuncKind::Divide => BinaryOp::Div,
        UFuncKind::FloorDivide => BinaryOp::FloorDivide,
        UFuncKind::Remainder => BinaryOp::Remainder,
        UFuncKind::Power => BinaryOp::Power,
        UFuncKind::Maximum => BinaryOp::Maximum,
        UFuncKind::Minimum => BinaryOp::Minimum,
        UFuncKind::BitwiseAnd => BinaryOp::BitwiseAnd,
        UFuncKind::BitwiseOr => BinaryOp::BitwiseOr,
        UFuncKind::BitwiseXor => BinaryOp::BitwiseXor,
        UFuncKind::LogicalAnd => BinaryOp::LogicalAnd,
        UFuncKind::LogicalOr => BinaryOp::LogicalOr,
        UFuncKind::LogicalXor => BinaryOp::LogicalXor,
        UFuncKind::Equal => BinaryOp::Equal,
        UFuncKind::NotEqual => BinaryOp::NotEqual,
        UFuncKind::Greater => BinaryOp::Greater,
        UFuncKind::GreaterEqual => BinaryOp::GreaterEqual,
        UFuncKind::Less => BinaryOp::Less,
        UFuncKind::LessEqual => BinaryOp::LessEqual,
    }
}

/// Maps a ufunc name to its core [`UnaryOp`] when natively supported in Rust.
#[must_use]
pub fn unary_op_for_name(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "abs" | "absolute" => UnaryOp::Abs,
        "fabs" => UnaryOp::Fabs,
        "negative" => UnaryOp::Negative,
        "positive" => UnaryOp::Positive,
        "sign" => UnaryOp::Sign,
        "sqrt" => UnaryOp::Sqrt,
        "cbrt" => UnaryOp::Cbrt,
        "square" => UnaryOp::Square,
        "exp" => UnaryOp::Exp,
        "exp2" => UnaryOp::Exp2,
        "expm1" => UnaryOp::Expm1,
        "log" => UnaryOp::Log,
        "log2" => UnaryOp::Log2,
        "log10" => UnaryOp::Log10,
        "log1p" => UnaryOp::Log1p,
        "sin" => UnaryOp::Sin,
        "cos" => UnaryOp::Cos,
        "tan" => UnaryOp::Tan,
        "arcsin" | "asin" => UnaryOp::Arcsin,
        "arccos" | "acos" => UnaryOp::Arccos,
        "arctan" | "atan" => UnaryOp::Arctan,
        "sinh" => UnaryOp::Sinh,
        "cosh" => UnaryOp::Cosh,
        "tanh" => UnaryOp::Tanh,
        "arcsinh" | "asinh" => UnaryOp::Arcsinh,
        "arccosh" | "acosh" => UnaryOp::Arccosh,
        "arctanh" | "atanh" => UnaryOp::Arctanh,
        "floor" => UnaryOp::Floor,
        "ceil" => UnaryOp::Ceil,
        "trunc" => UnaryOp::Trunc,
        "rint" => UnaryOp::Rint,
        "round" | "around" => UnaryOp::Round,
        "reciprocal" => UnaryOp::Reciprocal,
        "degrees" | "rad2deg" => UnaryOp::Degrees,
        "radians" | "deg2rad" => UnaryOp::Radians,
        "logical_not" => UnaryOp::LogicalNot,
        "isnan" => UnaryOp::Isnan,
        "isinf" => UnaryOp::Isinf,
        "isfinite" => UnaryOp::Isfinite,
        "signbit" => UnaryOp::Signbit,
        "invert" | "bitwise_not" | "bitwise_invert" => UnaryOp::Invert,
        _ => return None,
    })
}

/// Maps a binary ufunc proxy name (beyond the 21 `PyUFunc` kinds) to [`BinaryOp`].
#[must_use]
pub fn binary_op_for_proxy_name(name: &str) -> Option<BinaryOp> {
    Some(match name {
        "arctan2" | "atan2" => BinaryOp::Arctan2,
        "hypot" => BinaryOp::Hypot,
        "copysign" => BinaryOp::Copysign,
        "nextafter" => BinaryOp::Nextafter,
        "fmod" => BinaryOp::Fmod,
        "fmax" => BinaryOp::Fmax,
        "fmin" => BinaryOp::Fmin,
        "logaddexp" => BinaryOp::Logaddexp,
        "logaddexp2" => BinaryOp::Logaddexp2,
        "heaviside" => BinaryOp::Heaviside,
        "float_power" => BinaryOp::FloatPower,
        "left_shift" | "bitwise_left_shift" => BinaryOp::LeftShift,
        "right_shift" | "bitwise_right_shift" => BinaryOp::RightShift,
        _ => return None,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. BROADCASTING (fnp_ndarray + zero-copy _StridedViewExport)
// ─────────────────────────────────────────────────────────────────────────────

/// Pure-Rust `broadcast_shapes(*args)` powered by `fnp_ndarray::broadcast_shapes`.
pub fn native_broadcast_shapes(py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let mut owned_shapes: Vec<Vec<usize>> = Vec::with_capacity(args.len());
    for arg in args.iter() {
        owned_shapes.push(parse_usize_shape(&arg)?);
    }
    let refs: Vec<&[usize]> = owned_shapes.iter().map(Vec::as_slice).collect();
    let result = broadcast_shapes(&refs).map_err(|err| {
        PyValueError::new_err(format!(
            "shape mismatch: objects cannot be broadcast to a single shape: {err}"
        ))
    })?;
    record_native(
        "broadcast_shapes",
        "broadcasting",
        "fnp_ndarray::broadcast_shapes",
    );
    Ok(PyTuple::new(py, &result)?.into_any().unbind())
}

/// Pure-Rust `broadcast_to(array, shape, subok=False)` powered by
/// `fnp_ndarray::NdLayout::broadcast_to` + zero-copy [`crate::interchange::build_zero_copy_view`].
///
/// Returns `Ok(None)` only when `subok=True` on an `ndarray` subclass in `"compat"` mode
/// so the caller can decide whether to delegate or refuse.
pub fn native_broadcast_to(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    shape: &Bound<'_, PyAny>,
    subok: bool,
) -> PyResult<Option<Py<PyAny>>> {
    if subok && crate::ndarray_subclass_needs_numpy(py, array)? {
        return Ok(None);
    }
    let target_shape = parse_usize_shape(shape)?;
    let arr = ensure_ndarray_container(py, array)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Ok(None);
    };
    let layout = info.to_nd_layout();
    let bcast = layout.broadcast_to(target_shape).map_err(|err| {
        PyValueError::new_err(format!(
            "operands could not be broadcast together with remapped shapes: {err}"
        ))
    })?;
    // Match NumPy: `broadcast_to` always yields a read-only view (`writeable = false`).
    let view = build_zero_copy_view(py, &info, info.data_ptr, bcast.shape, bcast.strides, false)?;
    record_native(
        "broadcast_to",
        "broadcasting",
        "fnp_ndarray::NdLayout::broadcast_to",
    );
    Ok(Some(view.unbind()))
}

/// Pure-Rust `broadcast_arrays(*args, subok=False)` powered by
/// `fnp_ndarray::broadcast_shapes` + `NdLayout::broadcast_to`.
pub fn native_broadcast_arrays(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    subok: bool,
) -> PyResult<Option<Py<PyAny>>> {
    if args.is_empty() {
        record_native("broadcast_arrays", "broadcasting", "empty");
        return Ok(Some(PyTuple::empty(py).into_any().unbind()));
    }
    if subok {
        for arg in args.iter() {
            if crate::ndarray_subclass_needs_numpy(py, &arg)? {
                return Ok(None);
            }
        }
    }
    let mut containers: Vec<Bound<'_, PyAny>> = Vec::with_capacity(args.len());
    let mut infos: Vec<CheckedBufferInfo<'_>> = Vec::with_capacity(args.len());
    for arg in args.iter() {
        let arr = ensure_ndarray_container(py, &arg)?;
        let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
            return Ok(None);
        };
        containers.push(arr);
        infos.push(info);
    }
    let _keep_alive = &containers;
    let shape_refs: Vec<&[usize]> = infos.iter().map(|i| i.shape.as_slice()).collect();
    let target = broadcast_shapes(&shape_refs).map_err(|err| {
        PyValueError::new_err(format!(
            "shape mismatch: objects cannot be broadcast to a single shape: {err}"
        ))
    })?;

    let mut views: Vec<Bound<'_, PyAny>> = Vec::with_capacity(infos.len());
    for info in &infos {
        let layout = info.to_nd_layout();
        let bcast = layout
            .broadcast_to(target.clone())
            .map_err(|err| PyValueError::new_err(format!("broadcast_arrays failed: {err}")))?;
        // Match NumPy 2.x: `broadcast_arrays` preserves the source view's writeable flag
        // (unlike `broadcast_to`, which always produces a read-only view).
        let view = build_zero_copy_view(
            py,
            info,
            info.data_ptr,
            bcast.shape,
            bcast.strides,
            info.writeable,
        )?;
        views.push(view);
    }
    record_native(
        "broadcast_arrays",
        "broadcasting",
        "fnp_ndarray::broadcast_shapes+broadcast_to",
    );
    Ok(Some(PyTuple::new(py, views)?.into_any().unbind()))
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. SLICING, STRIDE TRICKS, VIEWS & MEMORY ALIASING
// ─────────────────────────────────────────────────────────────────────────────

/// Pure-Rust `sliding_window_view(x, window_shape, axis=None, *, subok=False, writeable=False)`
/// powered by `fnp_ndarray::NdLayout::sliding_window_view*`.
pub fn native_sliding_window_view(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    window_shape: &Bound<'_, PyAny>,
    axis: Option<&Bound<'_, PyAny>>,
    subok: bool,
    writeable: bool,
) -> PyResult<Option<Py<PyAny>>> {
    if subok && crate::ndarray_subclass_needs_numpy(py, x)? {
        return Ok(None);
    }
    let arr = ensure_ndarray_container(py, x)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Ok(None);
    };
    let win = parse_usize_shape(window_shape)?;
    let layout = info.to_nd_layout();

    let windowed = match axis {
        None => layout.sliding_window_view(&win),
        Some(ax_obj) if ax_obj.is_none() => layout.sliding_window_view(&win),
        Some(ax_obj) => {
            let axes: Vec<isize> = if let Ok(single) = ax_obj.extract::<isize>() {
                vec![single]
            } else {
                ax_obj.extract::<Vec<isize>>()?
            };
            // Validate axes explicitly so out-of-bounds raises AxisError.
            for &ax in &axes {
                let _ = normalize_axis_strict(py, ax, info.shape.len())?;
            }
            layout.sliding_window_view_on_axes(&win, &axes)
        }
    }
    .map_err(|err| PyValueError::new_err(format!("sliding_window_view: {err}")))?;

    // Preserve read-only monotonicity: `writeable=True` NEVER upgrades a read-only source!
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        windowed.shape,
        windowed.strides,
        writeable && info.writeable,
    )?;
    record_native(
        "sliding_window_view",
        "slicing",
        "fnp_ndarray::NdLayout::sliding_window_view",
    );
    Ok(Some(view.unbind()))
}

/// Pure-Rust bounds-checked `as_strided(x, shape=None, strides=None, subok=False, writeable=True)`.
///
/// Validates shape non-negativity, rank parity, overflow, root-allocation byte bounds,
/// and read-only monotonicity — rejecting out-of-bounds views with `ValueError` without
/// unsafe lifetime extension or silent copying.
pub fn native_as_strided(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    shape: Option<&Bound<'_, PyAny>>,
    strides: Option<&Bound<'_, PyAny>>,
    subok: bool,
    writeable: bool,
) -> PyResult<Option<Py<PyAny>>> {
    if subok && crate::ndarray_subclass_needs_numpy(py, x)? {
        return Ok(None);
    }
    let arr = ensure_ndarray_container(py, x)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Ok(None);
    };
    let target_shape = match shape {
        Some(s) if !s.is_none() => parse_usize_shape(s)?,
        _ => info.shape.clone(),
    };
    let target_strides = match strides {
        Some(st) if !st.is_none() => parse_shape_tuple(st, true)?,
        _ => info.strides.clone(),
    };
    if target_shape.len() != target_strides.len() {
        return Err(PyValueError::new_err(format!(
            "as_strided: shape length ({}) must match strides length ({})",
            target_shape.len(),
            target_strides.len()
        )));
    }
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        target_shape,
        target_strides,
        writeable && info.writeable,
    )?;
    record_native("as_strided", "slicing", "fnp_ndarray::checked_strided_view");
    Ok(Some(view.unbind()))
}

/// Pure-Rust zero-copy `flip` / `flipud` / `fliplr` computing negated strides and
/// exact start pointer offset in Rust without delegating to NumPy indexing.
pub fn native_flip(
    py: Python<'_>,
    m: &Bound<'_, PyAny>,
    axis: Option<&Bound<'_, PyAny>>,
    op_name: &str,
) -> PyResult<Option<Py<PyAny>>> {
    if crate::ndarray_subclass_needs_numpy(py, m)? {
        return Ok(None);
    }
    let arr = ensure_ndarray_container(py, m)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Ok(None);
    };
    let ndim = info.shape.len();
    let mut flip_mask = vec![false; ndim];

    match op_name {
        "flipud" => {
            if ndim < 1 {
                return Err(PyValueError::new_err("Input must be >= 1-d."));
            }
            flip_mask[0] = true;
        }
        "fliplr" => {
            if ndim < 2 {
                return Err(PyValueError::new_err("Input must be >= 2-d."));
            }
            flip_mask[1] = true;
        }
        _ => match parse_optional_axes(py, axis, ndim)? {
            None => flip_mask.fill(true),
            Some(axes) => {
                for ax in axes {
                    flip_mask[ax] = true;
                }
            }
        },
    }

    let mut new_ptr = info.data_ptr as i128;
    let mut new_strides = info.strides.clone();
    let is_empty = info.shape.contains(&0);

    for (ax, &should_flip) in flip_mask.iter().enumerate() {
        if should_flip {
            let dim = info.shape[ax];
            let stride = info.strides[ax];
            if !is_empty && dim > 1 {
                let delta = (dim as i128 - 1)
                    .checked_mul(stride as i128)
                    .ok_or_else(|| PyValueError::new_err("flip byte offset overflow"))?;
                new_ptr = new_ptr
                    .checked_add(delta)
                    .ok_or_else(|| PyValueError::new_err("flip data pointer overflow"))?;
            }
            new_strides[ax] = stride
                .checked_neg()
                .ok_or_else(|| PyValueError::new_err("flip stride negation overflow"))?;
        }
    }

    let final_ptr = usize::try_from(new_ptr)
        .map_err(|_| PyValueError::new_err("flip produced invalid data pointer"))?;
    let view = build_zero_copy_view(
        py,
        &info,
        final_ptr,
        info.shape.clone(),
        new_strides,
        info.writeable,
    )?;
    record_native(op_name, "slicing", "fnp_ndarray::flip_view");
    Ok(Some(view.unbind()))
}

/// Pure-Rust `may_share_memory` / `shares_memory` powered by `fnp_ndarray::views_overlap`
/// and exact negative-stride-aware byte-bound intervals.
pub fn native_memory_overlap(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    max_work: i64,
    op_name: &str,
) -> PyResult<Option<bool>> {
    let (Some(ia), Some(ib)) = (
        inspect_ndarray_buffer(py, a)?,
        inspect_ndarray_buffer(py, b)?,
    ) else {
        // Non-ndarray inputs (e.g. Python lists) cannot share ndarray buffers.
        record_native(op_name, "slicing", "fnp_ndarray::disjoint_non_ndarray");
        return Ok(Some(false));
    };

    if ia.shape.contains(&0) || ib.shape.contains(&0) {
        record_native(op_name, "slicing", "fnp_ndarray::empty_disjoint");
        return Ok(Some(false));
    }

    let (a_start, a_end) =
        compute_view_byte_span(ia.data_ptr, &ia.shape, &ia.strides, ia.itemsize)?;
    let (b_start, b_end) =
        compute_view_byte_span(ib.data_ptr, &ib.shape, &ib.strides, ib.itemsize)?;

    if a_end <= b_start || b_end <= a_start {
        record_native(op_name, "slicing", "fnp_ndarray::bounds_disjoint");
        return Ok(Some(false));
    }

    // `max_work == 0` is NumPy's `MAY_SHARE_BOUNDS` bounding-box heuristic.
    if max_work == 0 {
        record_native(op_name, "slicing", "fnp_ndarray::bounds_overlap");
        return Ok(Some(true));
    }

    let origin = a_start.min(b_start);
    let a_off = isize::try_from(ia.data_ptr.saturating_sub(origin))
        .map_err(|_| PyValueError::new_err("memory offset overflow"))?;
    let b_off = isize::try_from(ib.data_ptr.saturating_sub(origin))
        .map_err(|_| PyValueError::new_err("memory offset overflow"))?;
    let la = ia.to_nd_layout();
    let lb = ib.to_nd_layout();
    let overlaps = views_overlap(a_off, &la, b_off, &lb)
        .map_err(|err| PyValueError::new_err(format!("{op_name}: {err}")))?;
    record_native(op_name, "slicing", "fnp_ndarray::views_overlap");
    Ok(Some(overlaps))
}

/// Pure-Rust zero-copy `transpose(a, axes=None)`.
#[pyfunction]
#[pyo3(signature = (a, axes=None))]
pub fn strict_transpose(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    axes: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "transpose",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let ndim = info.shape.len();
    let perm: Vec<usize> = match axes {
        None => (0..ndim).rev().collect(),
        Some(ax) if ax.is_none() => (0..ndim).rev().collect(),
        Some(ax) => {
            let raw: Vec<isize> = ax.extract()?;
            if raw.len() != ndim {
                return Err(PyValueError::new_err("axes don't match array"));
            }
            let mut seen = vec![false; ndim];
            let mut out = Vec::with_capacity(ndim);
            for v in raw {
                let norm = normalize_axis_strict(py, v, ndim)?;
                if seen[norm] {
                    return Err(PyValueError::new_err("repeated axis in transpose"));
                }
                seen[norm] = true;
                out.push(norm);
            }
            out
        }
    };
    let new_shape: Vec<usize> = perm.iter().map(|&i| info.shape[i]).collect();
    let new_strides: Vec<isize> = perm.iter().map(|&i| info.strides[i]).collect();
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        new_shape,
        new_strides,
        info.writeable,
    )?;
    record_native("transpose", "slicing", "fnp_ndarray::transpose_view");
    Ok(view.unbind())
}

/// Pure-Rust zero-copy `swapaxes(a, axis1, axis2)`.
#[pyfunction]
#[pyo3(signature = (a, axis1, axis2))]
pub fn strict_swapaxes(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    axis1: isize,
    axis2: isize,
) -> PyResult<Py<PyAny>> {
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "swapaxes",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let ndim = info.shape.len();
    let a1 = normalize_axis_strict(py, axis1, ndim)?;
    let a2 = normalize_axis_strict(py, axis2, ndim)?;
    let mut new_shape = info.shape.clone();
    let mut new_strides = info.strides.clone();
    new_shape.swap(a1, a2);
    new_strides.swap(a1, a2);
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        new_shape,
        new_strides,
        info.writeable,
    )?;
    record_native("swapaxes", "slicing", "fnp_ndarray::swapaxes_view");
    Ok(view.unbind())
}

/// Pure-Rust zero-copy `moveaxis(a, source, destination)`.
#[pyfunction]
#[pyo3(signature = (a, source, destination))]
pub fn strict_moveaxis(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    source: &Bound<'_, PyAny>,
    destination: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "moveaxis",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let ndim = info.shape.len();
    let src = parse_optional_axes(py, Some(source), ndim)?.unwrap_or_default();
    let dst = parse_optional_axes(py, Some(destination), ndim)?.unwrap_or_default();
    if src.len() != dst.len() {
        return Err(PyValueError::new_err(
            "`source` and `destination` arguments must have the same number of elements",
        ));
    }
    let mut order: Vec<usize> = (0..ndim).filter(|ax| !src.contains(ax)).collect();
    let mut pairs: Vec<(usize, usize)> = dst.into_iter().zip(src).collect();
    pairs.sort_by_key(|&(d, _)| d);
    for (d, s) in pairs {
        order.insert(d, s);
    }
    let new_shape: Vec<usize> = order.iter().map(|&i| info.shape[i]).collect();
    let new_strides: Vec<isize> = order.iter().map(|&i| info.strides[i]).collect();
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        new_shape,
        new_strides,
        info.writeable,
    )?;
    record_native("moveaxis", "slicing", "fnp_ndarray::moveaxis_view");
    Ok(view.unbind())
}

/// Pure-Rust zero-copy `rollaxis(a, axis, start=0)`.
#[pyfunction]
#[pyo3(signature = (a, axis, start=0))]
pub fn strict_rollaxis(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    axis: isize,
    start: isize,
) -> PyResult<Py<PyAny>> {
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "rollaxis",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let ndim = info.shape.len();
    let ax = normalize_axis_strict(py, axis, ndim)?;
    let st = if start < 0 {
        let s = start + ndim as isize;
        if s < 0 || s > ndim as isize {
            return Err(numpy_axis_error(py, start, ndim + 1));
        }
        s as usize
    } else if (start as usize) > ndim {
        return Err(numpy_axis_error(py, start, ndim + 1));
    } else {
        start as usize
    };
    let mut axes: Vec<usize> = (0..ndim).collect();
    axes.remove(ax);
    let insert_at = if ax < st { st - 1 } else { st };
    axes.insert(insert_at, ax);
    let new_shape: Vec<usize> = axes.iter().map(|&i| info.shape[i]).collect();
    let new_strides: Vec<isize> = axes.iter().map(|&i| info.strides[i]).collect();
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        new_shape,
        new_strides,
        info.writeable,
    )?;
    record_native("rollaxis", "slicing", "fnp_ndarray::rollaxis_view");
    Ok(view.unbind())
}

/// Pure-Rust zero-copy `squeeze(a, axis=None)`.
#[pyfunction]
#[pyo3(signature = (a, axis=None))]
pub fn strict_squeeze(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    axis: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "squeeze",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let ndim = info.shape.len();
    let mut drop_mask = vec![false; ndim];
    match parse_optional_axes(py, axis, ndim)? {
        None => {
            for (ax, &dim) in info.shape.iter().enumerate() {
                if dim == 1 {
                    drop_mask[ax] = true;
                }
            }
        }
        Some(axes) => {
            for ax in axes {
                if info.shape[ax] != 1 {
                    return Err(PyValueError::new_err(format!(
                        "cannot select an axis to squeeze out which has size not equal to one (axis {ax} has size {})",
                        info.shape[ax]
                    )));
                }
                drop_mask[ax] = true;
            }
        }
    }
    let mut new_shape = Vec::new();
    let mut new_strides = Vec::new();
    for i in 0..ndim {
        if !drop_mask[i] {
            new_shape.push(info.shape[i]);
            new_strides.push(info.strides[i]);
        }
    }
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        new_shape,
        new_strides,
        info.writeable,
    )?;
    record_native("squeeze", "slicing", "fnp_ndarray::squeeze_view");
    Ok(view.unbind())
}

/// Pure-Rust zero-copy `expand_dims(a, axis)`.
#[pyfunction]
#[pyo3(signature = (a, axis))]
pub fn strict_expand_dims(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    axis: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "expand_dims",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let raw_axes: Vec<isize> = if let Ok(single) = axis.extract::<isize>() {
        vec![single]
    } else {
        axis.extract::<Vec<isize>>()?
    };
    let out_ndim = info.shape.len() + raw_axes.len();
    let mut norm_axes = Vec::with_capacity(raw_axes.len());
    for ax in raw_axes {
        let norm = normalize_axis_strict(py, ax, out_ndim)?;
        if norm_axes.contains(&norm) {
            return Err(PyValueError::new_err("repeated axis"));
        }
        norm_axes.push(norm);
    }
    norm_axes.sort_unstable();
    let mut new_shape = info.shape.clone();
    let mut new_strides = info.strides.clone();
    for ax in norm_axes {
        new_shape.insert(ax, 1);
        new_strides.insert(ax, 0);
    }
    let view = build_zero_copy_view(
        py,
        &info,
        info.data_ptr,
        new_shape,
        new_strides,
        info.writeable,
    )?;
    record_native("expand_dims", "slicing", "fnp_ndarray::expand_dims_view");
    Ok(view.unbind())
}

/// Pure-Rust `reshape(a, shape, /, *, order='C', copy=None)` using
/// `fnp_ndarray::NdLayout::reshape_view` for zero-copy views when stride-compatible,
/// and contiguous Rust materialization only when required (respecting `copy=False`).
#[pyfunction]
#[pyo3(signature = (a, shape=None, order="C", *, newshape=None, copy=None))]
pub fn strict_reshape(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    shape: Option<&Bound<'_, PyAny>>,
    order: &str,
    newshape: Option<&Bound<'_, PyAny>>,
    copy: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let target_obj = shape
        .or(newshape)
        .ok_or_else(|| PyTypeError::new_err("reshape() missing required argument: 'shape'"))?;
    let mem_order = match order {
        "C" | "c" => MemoryOrder::C,
        "F" | "f" => MemoryOrder::F,
        other => {
            return Err(strict_refusal_err(
                py,
                "reshape",
                "slicing",
                &format!("order='{other}' is not supported under strict execution profile"),
            ));
        }
    };
    let arr = ensure_ndarray_container(py, a)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(strict_refusal_err(
            py,
            "reshape",
            "slicing",
            "operand is not a supported ndarray buffer",
        ));
    };
    let spec = parse_shape_tuple(target_obj, true)?;
    let total = element_count(&info.shape).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let resolved = fix_unknown_dimension(&spec, total).map_err(|err| {
        PyValueError::new_err(format!(
            "cannot reshape array of size {total} into shape {spec:?}: {err}"
        ))
    })?;

    let layout = info.to_nd_layout();
    if copy != Some(true)
        && let Ok(Some(view_layout)) = layout.reshape_view(&spec, mem_order)
    {
        let view = build_zero_copy_view(
            py,
            &info,
            info.data_ptr,
            view_layout.shape,
            view_layout.strides,
            info.writeable,
        )?;
        record_native("reshape", "slicing", "fnp_ndarray::NdLayout::reshape_view");
        return Ok(view.unbind());
    }

    if copy == Some(false) {
        return Err(PyValueError::new_err(
            "Unable to avoid creating a copy while reshaping.",
        ));
    }
    if mem_order != MemoryOrder::C {
        return Err(strict_refusal_err(
            py,
            "reshape",
            "slicing",
            "non-view Fortran-order reshape copy is not supported under strict execution profile",
        ));
    }
    let ufunc = read_any_as_ufunc_array(py, &arr, "reshape")?;
    let signed: Vec<isize> = resolved.iter().map(|&d| d as isize).collect();
    let reshaped = ufunc.reshape(&signed).map_err(map_ufunc_error)?;
    record_native("reshape", "slicing", "fnp_ufunc::reshape_copy");
    export_ufunc_array(py, &reshaped, false)
}

/// Pure-Rust `take(a, indices, axis=None, out=None, mode='raise')` supporting
/// arbitrary strided inputs (including negative strides and non-contiguous views),
/// `mode='raise'|'wrap'|'clip'`, and overlap-safe `out=` with read-only checks.
pub fn native_take_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    axis: Option<isize>,
    out: Option<&Bound<'_, PyAny>>,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if !matches!(mode, "raise" | "wrap" | "clip") {
        return Err(PyValueError::new_err(format!(
            "clipmode '{mode}' not understood"
        )));
    }
    let src = read_any_as_ufunc_array(py, a, "take(a)")?;
    let idx_arr = read_any_as_ufunc_array(py, indices, "take(indices)")?;
    let scalar_idx = is_scalar_input(py, indices);
    if !idx_arr.dtype().is_integer() && idx_arr.dtype() != DType::Bool {
        return Err(PyTypeError::new_err(format!(
            "Cannot cast array data from dtype('{}') to dtype('int64') according to the rule 'safe'",
            PyDType::canonical_name(idx_arr.dtype())
        )));
    }
    let idx_shape = logical_shape(&idx_arr).to_vec();
    let idx_storage = idx_arr.to_storage().map_err(map_ufunc_error)?;
    let raw_indices: Vec<i64> = (0..idx_storage.len())
        .map(|i| {
            idx_storage
                .get_i128(i)
                .map_err(|err| PyValueError::new_err(err.to_string()))
                .and_then(|v| {
                    i64::try_from(v).map_err(|_| PyIndexError::new_err("index out of i64 range"))
                })
        })
        .collect::<PyResult<Vec<_>>>()?;

    let src_shape = logical_shape(&src).to_vec();
    let (target_axis, axis_len) = match axis {
        None => (None, element_count(&src_shape).unwrap_or(0)),
        Some(ax) => {
            let norm = normalize_axis_strict(py, ax, src_shape.len())?;
            (Some(norm as isize), src_shape[norm])
        }
    };

    let adjusted: Vec<i64> = raw_indices
        .into_iter()
        .map(|idx| {
            if axis_len == 0 {
                return Err(PyIndexError::new_err(
                    "cannot do a non-empty take from an empty axes.",
                ));
            }
            let len_i64 = axis_len as i64;
            match mode {
                "raise" => {
                    let norm = if idx < 0 { idx + len_i64 } else { idx };
                    if norm < 0 || norm >= len_i64 {
                        Err(PyIndexError::new_err(format!(
                            "index {idx} is out of bounds for size {axis_len}"
                        )))
                    } else {
                        Ok(norm)
                    }
                }
                "wrap" => Ok(idx.rem_euclid(len_i64)),
                "clip" => Ok(idx.clamp(0, len_i64 - 1)),
                _ => unreachable!(),
            }
        })
        .collect::<PyResult<Vec<_>>>()?;

    let taken = src
        .take(&adjusted, target_axis)
        .map_err(|err| map_ufunc_err_py(py, err))?;

    // Reshape output to match NumPy's `take` output shape:
    // - axis=None: `idx_shape`
    // - axis=k: `src_shape[..k] + idx_shape + src_shape[k+1..]`
    let out_shape: Vec<usize> = match target_axis {
        None => idx_shape,
        Some(ax) => {
            let ax = ax as usize;
            let mut s = Vec::with_capacity(src_shape.len() - 1 + idx_shape.len());
            s.extend_from_slice(&src_shape[..ax]);
            s.extend_from_slice(&idx_shape);
            s.extend_from_slice(&src_shape[ax + 1..]);
            s
        }
    };
    let final_arr = if logical_shape(&taken) == out_shape.as_slice() {
        taken
    } else {
        let signed: Vec<isize> = out_shape.iter().map(|&d| d as isize).collect();
        taken.reshape(&signed).map_err(map_ufunc_error)?
    };

    record_native("take", "slicing", "fnp_ufunc::take");
    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &final_arr, out_obj, "same_kind", "take");
    }
    export_ufunc_array(py, &final_arr, scalar_idx && out_shape.is_empty())
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. UFUNCS (binary & unary + ufunc.reduce)
// ─────────────────────────────────────────────────────────────────────────────

/// Pure-Rust general binary ufunc executor supporting all 21 `UFuncKind` ops,
/// arbitrary strided/negative-strided/broadcast inputs, NEP 50 scalar + dtype
/// promotion, NaN/inf propagation, `where=`, `dtype=`, `casting=`, and overlap-safe `out=`.
#[allow(clippy::too_many_arguments)]
pub fn native_binary_ufunc_general(
    py: Python<'_>,
    kind: UFuncKind,
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
    r#where: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
    casting: &str,
    order: &str,
) -> PyResult<Py<PyAny>> {
    let op_name = kind.name();
    if !matches!(casting, "no" | "equiv" | "safe" | "same_kind" | "unsafe") {
        return Err(PyValueError::new_err(format!(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe', got '{casting}'"
        )));
    }
    if !matches!(order, "K" | "C" | "A" | "k" | "c" | "a") {
        return Err(strict_refusal_err(
            py,
            op_name,
            "ufunc",
            &format!("order='{order}' is not supported under strict execution profile"),
        ));
    }

    let both_scalars = is_scalar_input(py, x1) && is_scalar_input(py, x2);
    let weak1 = detect_weak_scalar(x1);
    let weak2 = detect_weak_scalar(x2);

    let (lhs, rhs) = match (weak1, weak2) {
        (Some(w1), None) => {
            let r = read_any_as_ufunc_array(py, x2, op_name)?;
            let target = promote_array_with_weak_scalar(r.dtype(), w1)?;
            let l = weak_scalar_to_ufunc_array(w1, target)?;
            let r = if r.dtype() == target {
                r
            } else {
                r.cast_numeric_with_flags(target)
                    .map_err(map_ufunc_error)?
                    .0
            };
            (l, r)
        }
        (None, Some(w2)) => {
            let l = read_any_as_ufunc_array(py, x1, op_name)?;
            let target = promote_array_with_weak_scalar(l.dtype(), w2)?;
            let r = weak_scalar_to_ufunc_array(w2, target)?;
            let l = if l.dtype() == target {
                l
            } else {
                l.cast_numeric_with_flags(target)
                    .map_err(map_ufunc_error)?
                    .0
            };
            (l, r)
        }
        _ => (
            read_any_as_ufunc_array(py, x1, op_name)?,
            read_any_as_ufunc_array(py, x2, op_name)?,
        ),
    };

    // Bitwise ufuncs reject floating/complex operands with TypeError (matching NumPy).
    if matches!(
        kind,
        UFuncKind::BitwiseAnd | UFuncKind::BitwiseOr | UFuncKind::BitwiseXor
    ) && (!lhs.dtype().is_integer() && lhs.dtype() != DType::Bool
        || !rhs.dtype().is_integer() && rhs.dtype() != DType::Bool)
    {
        return Err(PyTypeError::new_err(format!(
            "ufunc '{op_name}' not supported for the input types"
        )));
    }

    let explicit_dtype = resolve_optional_dtype(dtype)?;
    let (lhs, rhs) = if let Some(target_dt) = explicit_dtype {
        if !fnp_dtype::can_cast(lhs.dtype(), target_dt, casting)
            || !fnp_dtype::can_cast(rhs.dtype(), target_dt, casting)
        {
            return Err(PyTypeError::new_err(format!(
                "Cannot cast ufunc '{op_name}' input to dtype('{}') with casting rule '{casting}'",
                PyDType::canonical_name(target_dt)
            )));
        }
        let l = if lhs.dtype() == target_dt {
            lhs
        } else {
            lhs.cast_numeric_with_flags(target_dt)
                .map_err(map_ufunc_error)?
                .0
        };
        let r = if rhs.dtype() == target_dt {
            rhs
        } else {
            rhs.cast_numeric_with_flags(target_dt)
                .map_err(map_ufunc_error)?
                .0
        };
        (l, r)
    } else {
        (lhs, rhs)
    };

    let binop = ufunc_kind_to_binary_op(kind);
    let mut result = lhs
        .elementwise_binary(&rhs, binop)
        .map_err(|err| map_ufunc_err_py(py, err))?;

    // Optional `where=` mask handling.
    if let Some(where_obj) = r#where
        && !where_obj.is_none()
        && !(where_obj.is_exact_instance_of::<PyBool>() && where_obj.is_truthy()?)
    {
        let mask_arr = read_any_as_ufunc_array(py, where_obj, "where")?;
        let mask_bool = if mask_arr.dtype() == DType::Bool {
            mask_arr
        } else {
            mask_arr
                .cast_numeric_with_flags(DType::Bool)
                .map_err(map_ufunc_error)?
                .0
        };
        let bshape = broadcast_shape(logical_shape(&result), logical_shape(&mask_bool))
            .map_err(|err| PyValueError::new_err(format!("where mask broadcast failed: {err}")))?;
        let res_b = if logical_shape(&result) == bshape.as_slice() {
            result
        } else {
            result.broadcast_to(&bshape).map_err(map_ufunc_error)?
        };
        let mask_b = if logical_shape(&mask_bool) == bshape.as_slice() {
            mask_bool
        } else {
            mask_bool.broadcast_to(&bshape).map_err(map_ufunc_error)?
        };
        let mask_storage = mask_b.to_storage().map_err(map_ufunc_error)?;
        let ArrayStorage::Bool(mask_bits) = mask_storage else {
            unreachable!("cast to Bool");
        };
        let mut res_storage = res_b.to_storage().map_err(map_ufunc_error)?;
        let fallback_storage = if let Some(out_obj) = out
            && !out_obj.is_none()
        {
            let existing = read_any_as_ufunc_array(py, out_obj, "out")?;
            let existing_b = if logical_shape(&existing) == bshape.as_slice() {
                existing
            } else {
                existing.broadcast_to(&bshape).map_err(map_ufunc_error)?
            };
            existing_b
                .cast_numeric_with_flags(res_storage.dtype())
                .map_err(map_ufunc_error)?
                .0
                .to_storage()
                .map_err(map_ufunc_error)?
        } else {
            ArrayStorage::zeros(res_storage.dtype(), mask_bits.len())
        };
        for (i, &keep) in mask_bits.iter().enumerate() {
            if !keep {
                copy_storage_slot(&mut res_storage, &fallback_storage, i)?;
            }
        }
        result = UFuncArray::from_storage(bshape, res_storage).map_err(map_ufunc_error)?;
    }

    record_native(op_name, "ufunc", "fnp_ufunc::elementwise_binary");

    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &result, out_obj, casting, op_name);
    }
    export_ufunc_array(
        py,
        &result,
        both_scalars && logical_shape(&result).is_empty(),
    )
}

fn copy_storage_slot(dst: &mut ArrayStorage, src: &ArrayStorage, idx: usize) -> PyResult<()> {
    match (dst, src) {
        (ArrayStorage::Bool(d), ArrayStorage::Bool(s)) => d[idx] = s[idx],
        (ArrayStorage::I8(d), ArrayStorage::I8(s)) => d[idx] = s[idx],
        (ArrayStorage::I16(d), ArrayStorage::I16(s)) => d[idx] = s[idx],
        (ArrayStorage::I32(d), ArrayStorage::I32(s)) => d[idx] = s[idx],
        (ArrayStorage::I64(d), ArrayStorage::I64(s)) => d[idx] = s[idx],
        (ArrayStorage::U8(d), ArrayStorage::U8(s)) => d[idx] = s[idx],
        (ArrayStorage::U16(d), ArrayStorage::U16(s)) => d[idx] = s[idx],
        (ArrayStorage::U32(d), ArrayStorage::U32(s)) => d[idx] = s[idx],
        (ArrayStorage::U64(d), ArrayStorage::U64(s)) => d[idx] = s[idx],
        (ArrayStorage::F16(d), ArrayStorage::F16(s)) => d[idx] = s[idx],
        (ArrayStorage::F32(d), ArrayStorage::F32(s)) => d[idx] = s[idx],
        (ArrayStorage::F64(d), ArrayStorage::F64(s)) => d[idx] = s[idx],
        (ArrayStorage::Complex64(d), ArrayStorage::Complex64(s)) => d[idx] = s[idx],
        (ArrayStorage::Complex128(d), ArrayStorage::Complex128(s)) => d[idx] = s[idx],
        _ => {
            return Err(PyTypeError::new_err(
                "storage dtype mismatch in where merge",
            ));
        }
    }
    Ok(())
}

/// Pure-Rust general unary ufunc executor supporting 40+ unary ufuncs, arbitrary
/// strided/negative-strided/broadcast views, NumPy dtype promotion, NaNs, and `out=`.
pub fn native_unary_ufunc_general(
    py: Python<'_>,
    name: &str,
    op: UnaryOp,
    x: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
    casting: &str,
) -> PyResult<Py<PyAny>> {
    if !matches!(casting, "no" | "equiv" | "safe" | "same_kind" | "unsafe") {
        return Err(PyValueError::new_err(format!(
            "invalid casting rule '{casting}'"
        )));
    }
    let scalar_input = is_scalar_input(py, x);
    let mut input = read_any_as_ufunc_array(py, x, name)?;

    if op == UnaryOp::Negative && input.dtype() == DType::Bool {
        return Err(PyTypeError::new_err(
            "The numpy boolean negative, the `-` operator, is not supported, use the `~` operator or the logical_not function instead.",
        ));
    }
    if op == UnaryOp::Invert && !input.dtype().is_integer() && input.dtype() != DType::Bool {
        return Err(PyTypeError::new_err(format!(
            "ufunc '{name}' not supported for the input types"
        )));
    }
    if let Some(target_dt) = resolve_optional_dtype(dtype)? {
        if !fnp_dtype::can_cast(input.dtype(), target_dt, casting) {
            return Err(PyTypeError::new_err(format!(
                "Cannot cast ufunc '{name}' input from dtype('{}') to dtype('{}') with casting rule '{casting}'",
                PyDType::canonical_name(input.dtype()),
                PyDType::canonical_name(target_dt),
            )));
        }
        if input.dtype() != target_dt {
            input = input
                .cast_numeric_with_flags(target_dt)
                .map_err(map_ufunc_error)?
                .0;
        }
    }

    let result = input
        .try_elementwise_unary(op)
        .map_err(|err| map_ufunc_err_py(py, err))?;
    record_native(name, "ufunc", "fnp_ufunc::elementwise_unary");

    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &result, out_obj, casting, name);
    }
    export_ufunc_array(
        py,
        &result,
        scalar_input && logical_shape(&result).is_empty(),
    )
}

/// Pure-Rust general binary proxy ufunc executor (`arctan2`, `hypot`, `copysign`, `fmod`,
/// `fmax`, `fmin`, `logaddexp`, `logaddexp2`, `nextafter`, `heaviside`, `float_power`, shifts).
pub fn native_binary_proxy_ufunc_general(
    py: Python<'_>,
    name: &str,
    op: BinaryOp,
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
    casting: &str,
) -> PyResult<Py<PyAny>> {
    let both_scalars = is_scalar_input(py, x1) && is_scalar_input(py, x2);
    let lhs = read_any_as_ufunc_array(py, x1, name)?;
    let rhs = read_any_as_ufunc_array(py, x2, name)?;
    let result = lhs
        .elementwise_binary(&rhs, op)
        .map_err(|err| map_ufunc_err_py(py, err))?;
    record_native(name, "ufunc", "fnp_ufunc::elementwise_binary");
    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &result, out_obj, casting, name);
    }
    export_ufunc_array(
        py,
        &result,
        both_scalars && logical_shape(&result).is_empty(),
    )
}

/// Unpacks Python `(*args, **kwargs)` for a strict binary [`UFuncKind`] call and
/// delegates to [`native_binary_ufunc_general`].
pub fn native_binary_ufunc_call(
    py: Python<'_>,
    kind: UFuncKind,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let op_name = kind.name();
    if !(2..=3).contains(&args.len()) {
        return Err(PyTypeError::new_err(format!(
            "{op_name}() takes from 2 to 3 positional arguments but {} were given",
            args.len()
        )));
    }
    let x1 = args.get_item(0)?;
    let x2 = args.get_item(1)?;
    let mut out_obj: Option<Bound<'_, PyAny>> = if args.len() == 3 {
        Some(args.get_item(2)?)
    } else {
        None
    };
    let mut where_obj: Option<Bound<'_, PyAny>> = None;
    let mut dtype_obj: Option<Bound<'_, PyAny>> = None;
    let mut casting = "same_kind".to_owned();
    let mut order = "K".to_owned();

    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            match key {
                "out" => {
                    if out_obj.is_some() {
                        return Err(PyTypeError::new_err(format!(
                            "cannot specify 'out' as both a positional and keyword argument in {op_name}"
                        )));
                    }
                    out_obj = (!v.is_none()).then_some(v);
                }
                "where" => where_obj = Some(v),
                "dtype" => dtype_obj = (!v.is_none()).then_some(v),
                "casting" => casting = v.extract::<String>()?,
                "order" => order = v.extract::<String>()?,
                "subok" => {
                    let _ = v.is_truthy()?;
                }
                "signature" if v.is_none() => {}
                other => {
                    return Err(strict_refusal_err(
                        py,
                        op_name,
                        "ufunc",
                        &format!(
                            "keyword '{other}' is not supported under strict execution profile"
                        ),
                    ));
                }
            }
        }
    }
    native_binary_ufunc_general(
        py,
        kind,
        &x1,
        &x2,
        out_obj.as_ref(),
        where_obj.as_ref(),
        dtype_obj.as_ref(),
        &casting,
        &order,
    )
}

/// Unpacks Python `(*args, **kwargs)` for a strict unary ufunc call and delegates
/// to [`native_unary_ufunc_general`].
pub fn native_unary_ufunc_call(
    py: Python<'_>,
    name: &str,
    op: UnaryOp,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if !(1..=2).contains(&args.len()) {
        return Err(PyTypeError::new_err(format!(
            "{name}() takes from 1 to 2 positional arguments but {} were given",
            args.len()
        )));
    }
    let x = args.get_item(0)?;
    let mut out_obj: Option<Bound<'_, PyAny>> = if args.len() == 2 {
        Some(args.get_item(1)?)
    } else {
        None
    };
    let mut dtype_obj: Option<Bound<'_, PyAny>> = None;
    let mut casting = "same_kind".to_owned();
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            match key {
                "out" => {
                    if out_obj.is_some() {
                        return Err(PyTypeError::new_err(format!(
                            "cannot specify 'out' as both a positional and keyword argument in {name}"
                        )));
                    }
                    out_obj = (!v.is_none()).then_some(v);
                }
                "dtype" => dtype_obj = (!v.is_none()).then_some(v),
                "casting" => casting = v.extract::<String>()?,
                "order" => {
                    let ord = v.extract::<String>()?;
                    if !matches!(ord.as_str(), "K" | "C" | "A") {
                        return Err(strict_refusal_err(
                            py,
                            name,
                            "ufunc",
                            &format!(
                                "order='{ord}' is not supported under strict execution profile"
                            ),
                        ));
                    }
                }
                "subok" => {
                    let _ = v.is_truthy()?;
                }
                "where" if v.is_exact_instance_of::<PyBool>() && v.is_truthy().unwrap_or(false) => {
                }
                "signature" if v.is_none() => {}
                other => {
                    return Err(strict_refusal_err(
                        py,
                        name,
                        "ufunc",
                        &format!(
                            "keyword '{other}' is not supported under strict execution profile"
                        ),
                    ));
                }
            }
        }
    }
    native_unary_ufunc_general(
        py,
        name,
        op,
        &x,
        out_obj.as_ref(),
        dtype_obj.as_ref(),
        &casting,
    )
}

/// Unpacks Python `(*args, **kwargs)` for a strict binary proxy ufunc call and
/// delegates to [`native_binary_proxy_ufunc_general`].
pub fn native_binary_proxy_ufunc_call(
    py: Python<'_>,
    name: &str,
    op: BinaryOp,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if !(2..=3).contains(&args.len()) {
        return Err(PyTypeError::new_err(format!(
            "{name}() takes from 2 to 3 positional arguments but {} were given",
            args.len()
        )));
    }
    let x1 = args.get_item(0)?;
    let x2 = args.get_item(1)?;
    let mut out_obj: Option<Bound<'_, PyAny>> = if args.len() == 3 {
        Some(args.get_item(2)?)
    } else {
        None
    };
    let mut casting = "same_kind".to_owned();
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            match key {
                "out" => {
                    if out_obj.is_some() {
                        return Err(PyTypeError::new_err(format!(
                            "cannot specify 'out' as both a positional and keyword argument in {name}"
                        )));
                    }
                    out_obj = (!v.is_none()).then_some(v);
                }
                "casting" => casting = v.extract::<String>()?,
                "order" => {
                    let ord = v.extract::<String>()?;
                    if !matches!(ord.as_str(), "K" | "C" | "A") {
                        return Err(strict_refusal_err(
                            py,
                            name,
                            "ufunc",
                            &format!(
                                "order='{ord}' is not supported under strict execution profile"
                            ),
                        ));
                    }
                }
                "subok" => {
                    let _ = v.is_truthy()?;
                }
                "where" if v.is_exact_instance_of::<PyBool>() && v.is_truthy().unwrap_or(false) => {
                }
                "dtype" | "signature" if v.is_none() => {}
                other => {
                    return Err(strict_refusal_err(
                        py,
                        name,
                        "ufunc",
                        &format!(
                            "keyword '{other}' is not supported under strict execution profile"
                        ),
                    ));
                }
            }
        }
    }
    native_binary_proxy_ufunc_general(py, name, op, &x1, &x2, out_obj.as_ref(), &casting)
}

/// Pure-Rust `invert` / `bitwise_not` for strict profile surface binding.
#[pyfunction]
#[pyo3(signature = (x, /, out=None, *, dtype=None, casting="same_kind"))]
pub fn strict_invert(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
    casting: &str,
) -> PyResult<Py<PyAny>> {
    native_unary_ufunc_general(py, "invert", UnaryOp::Invert, x, out, dtype, casting)
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. REDUCTIONS
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
pub enum StrictReductionKind {
    Sum,
    Mean,
    Prod,
    Min,
    Max,
    Var,
    Std,
    Argmin,
    Argmax,
    All,
    Any,
    Cumsum,
    Cumprod,
}

impl StrictReductionKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Prod => "prod",
            Self::Min => "min",
            Self::Max => "max",
            Self::Var => "var",
            Self::Std => "std",
            Self::Argmin => "argmin",
            Self::Argmax => "argmax",
            Self::All => "all",
            Self::Any => "any",
            Self::Cumsum => "cumsum",
            Self::Cumprod => "cumprod",
        }
    }
}

fn default_sum_prod_dtype(input: DType) -> DType {
    match input {
        DType::Bool | DType::I8 | DType::I16 | DType::I32 => DType::I64,
        DType::U8 | DType::U16 | DType::U32 => DType::U64,
        other => other,
    }
}

fn default_mean_var_dtype(input: DType) -> DType {
    match input {
        DType::F16 | DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128 => input,
        _ => DType::F64,
    }
}

/// Pure-Rust general reduction executor supporting all core reductions, arbitrary
/// strided/negative-strided/broadcast inputs, single & tuple axes, `keepdims`, `dtype`,
/// `ddof`, NaN propagation, empty-array rules, and overlap-safe `out=` with read-only checks.
#[allow(clippy::too_many_arguments)]
pub fn native_reduction_general(
    py: Python<'_>,
    kind: StrictReductionKind,
    a: &Bound<'_, PyAny>,
    axis: Option<&Bound<'_, PyAny>>,
    dtype: Option<&Bound<'_, PyAny>>,
    out: Option<&Bound<'_, PyAny>>,
    keepdims: bool,
    ddof: usize,
) -> PyResult<Py<PyAny>> {
    let op_name = kind.name();
    let arr = read_any_as_ufunc_array(py, a, op_name)?;
    let shape = logical_shape(&arr).to_vec();
    let ndim = shape.len();
    let explicit_dtype = resolve_optional_dtype(dtype)?;

    let axes_opt = parse_optional_axes(py, axis, ndim)?;
    let axes_isize: Vec<isize> = match &axes_opt {
        Some(v) => v.iter().map(|&ax| ax as isize).collect(),
        None => (0..ndim).map(|ax| ax as isize).collect(),
    };

    let result = match kind {
        StrictReductionKind::Sum => {
            let acc_dt = explicit_dtype.unwrap_or_else(|| default_sum_prod_dtype(arr.dtype()));
            if axes_opt.is_none() && ndim == 0 {
                arr.cast_numeric_with_flags(acc_dt)
                    .map_err(map_ufunc_error)?
                    .0
            } else {
                arr.reduce_sum_axes_with_dtype(&axes_isize, keepdims, acc_dt)
                    .map_err(|err| map_ufunc_err_py(py, err))?
            }
        }
        StrictReductionKind::Prod => {
            let acc_dt = explicit_dtype.unwrap_or_else(|| default_sum_prod_dtype(arr.dtype()));
            if axes_opt.is_none() && ndim == 0 {
                arr.cast_numeric_with_flags(acc_dt)
                    .map_err(map_ufunc_error)?
                    .0
            } else {
                arr.reduce_prod_axes_with_dtype(&axes_isize, keepdims, acc_dt)
                    .map_err(|err| map_ufunc_err_py(py, err))?
            }
        }
        StrictReductionKind::Mean => {
            let acc_dt = explicit_dtype.unwrap_or_else(|| default_mean_var_dtype(arr.dtype()));
            if axes_opt.is_none() && ndim == 0 {
                arr.cast_numeric_with_flags(acc_dt)
                    .map_err(map_ufunc_error)?
                    .0
            } else {
                arr.reduce_mean_axes_with_dtype(&axes_isize, keepdims, acc_dt)
                    .map_err(|err| map_ufunc_err_py(py, err))?
            }
        }
        StrictReductionKind::Var => {
            let acc_dt = explicit_dtype.unwrap_or_else(|| default_mean_var_dtype(arr.dtype()));
            arr.reduce_var_axes_with_dtype(&axes_isize, keepdims, ddof, acc_dt)
                .map_err(|err| map_ufunc_err_py(py, err))?
        }
        StrictReductionKind::Std => {
            let acc_dt = explicit_dtype.unwrap_or_else(|| default_mean_var_dtype(arr.dtype()));
            arr.reduce_std_axes_with_dtype(&axes_isize, keepdims, ddof, acc_dt)
                .map_err(|err| map_ufunc_err_py(py, err))?
        }
        StrictReductionKind::Min => {
            if axes_opt.is_none() && ndim == 0 {
                arr
            } else {
                arr.reduce_min_axes(&axes_isize, keepdims)
                    .map_err(|err| map_ufunc_err_py(py, err))?
            }
        }
        StrictReductionKind::Max => {
            if axes_opt.is_none() && ndim == 0 {
                arr
            } else {
                arr.reduce_max_axes(&axes_isize, keepdims)
                    .map_err(|err| map_ufunc_err_py(py, err))?
            }
        }
        StrictReductionKind::Argmin => {
            let single_ax = match &axes_opt {
                None => None,
                Some(v) if v.len() == 1 => Some(v[0] as isize),
                Some(_) => {
                    return Err(PyTypeError::new_err(
                        "argmin() axis must be None or a single integer",
                    ));
                }
            };
            let mut res = arr
                .reduce_argmin(single_ax)
                .map_err(|err| map_ufunc_err_py(py, err))?;
            if keepdims {
                let mut kshape = shape.clone();
                match single_ax {
                    None => kshape.fill(1),
                    Some(ax) => kshape[ax as usize] = 1,
                }
                let signed: Vec<isize> = kshape.iter().map(|&d| d as isize).collect();
                res = res.reshape(&signed).map_err(map_ufunc_error)?;
            }
            res
        }
        StrictReductionKind::Argmax => {
            let single_ax = match &axes_opt {
                None => None,
                Some(v) if v.len() == 1 => Some(v[0] as isize),
                Some(_) => {
                    return Err(PyTypeError::new_err(
                        "argmax() axis must be None or a single integer",
                    ));
                }
            };
            let mut res = arr
                .reduce_argmax(single_ax)
                .map_err(|err| map_ufunc_err_py(py, err))?;
            if keepdims {
                let mut kshape = shape.clone();
                match single_ax {
                    None => kshape.fill(1),
                    Some(ax) => kshape[ax as usize] = 1,
                }
                let signed: Vec<isize> = kshape.iter().map(|&d| d as isize).collect();
                res = res.reshape(&signed).map_err(map_ufunc_error)?;
            }
            res
        }
        StrictReductionKind::All | StrictReductionKind::Any => {
            let is_all = matches!(kind, StrictReductionKind::All);
            reduce_bool_axes(&arr, axes_opt.as_deref(), keepdims, is_all)?
        }
        StrictReductionKind::Cumsum => {
            let single_ax = match &axes_opt {
                None => None,
                Some(v) if v.len() == 1 => Some(v[0] as isize),
                Some(_) => {
                    return Err(PyTypeError::new_err(
                        "cumsum() axis must be None or a single integer",
                    ));
                }
            };
            let target_dt = explicit_dtype.unwrap_or_else(|| default_sum_prod_dtype(arr.dtype()));
            arr.cumsum_with_dtype(single_ax, target_dt)
                .map_err(|err| map_ufunc_err_py(py, err))?
        }
        StrictReductionKind::Cumprod => {
            let single_ax = match &axes_opt {
                None => None,
                Some(v) if v.len() == 1 => Some(v[0] as isize),
                Some(_) => {
                    return Err(PyTypeError::new_err(
                        "cumprod() axis must be None or a single integer",
                    ));
                }
            };
            let target_dt = explicit_dtype.unwrap_or_else(|| default_sum_prod_dtype(arr.dtype()));
            arr.cumprod_with_dtype(single_ax, target_dt)
                .map_err(|err| map_ufunc_err_py(py, err))?
        }
    };

    record_native(op_name, "reduction", "fnp_ufunc::reduce");

    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &result, out_obj, "unsafe", op_name);
    }
    let scalar_0d = !matches!(
        kind,
        StrictReductionKind::Cumsum | StrictReductionKind::Cumprod
    ) && !keepdims;
    export_ufunc_array(py, &result, scalar_0d)
}

fn reduce_bool_axes(
    arr: &UFuncArray,
    axes: Option<&[usize]>,
    keepdims: bool,
    is_all: bool,
) -> PyResult<UFuncArray> {
    let shape = logical_shape(arr);
    let ndim = shape.len();
    let bool_arr = if arr.dtype() == DType::Bool {
        arr.clone()
    } else {
        arr.cast_numeric_with_flags(DType::Bool)
            .map_err(map_ufunc_error)?
            .0
    };
    let ArrayStorage::Bool(bits) = bool_arr.to_storage().map_err(map_ufunc_error)? else {
        unreachable!("cast to Bool");
    };

    let reduce_mask: Vec<bool> = match axes {
        None => vec![true; ndim],
        Some(ax_list) => {
            let mut m = vec![false; ndim];
            for &ax in ax_list {
                m[ax] = true;
            }
            m
        }
    };

    let mut out_shape = Vec::new();
    for (ax, &dim) in shape.iter().enumerate() {
        if reduce_mask[ax] {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(dim);
        }
    }
    let out_len =
        element_count(&out_shape).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let mut out = vec![is_all; out_len];

    if bits.is_empty() {
        return UFuncArray::from_storage(out_shape, ArrayStorage::Bool(out))
            .map_err(map_ufunc_error);
    }

    let in_strides = contiguous_strides(shape, 1, MemoryOrder::C)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let mut out_axis_strides = vec![0usize; ndim];
    let mut running = 1usize;
    for ax in (0..ndim).rev() {
        if !reduce_mask[ax] {
            out_axis_strides[ax] = running;
            running *= shape[ax];
        }
    }

    for (flat, &val) in bits.iter().enumerate() {
        let mut rem = flat;
        let mut out_idx = 0usize;
        for ax in 0..ndim {
            let stride = in_strides[ax] as usize;
            let coord = rem.checked_div(stride).unwrap_or(0);
            if stride != 0 {
                rem %= stride;
            }
            if !reduce_mask[ax] {
                out_idx += coord * out_axis_strides[ax];
            }
        }
        if is_all {
            out[out_idx] &= val;
        } else {
            out[out_idx] |= val;
        }
    }

    UFuncArray::from_storage(out_shape, ArrayStorage::Bool(out)).map_err(map_ufunc_error)
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. LINEAR ALGEBRA (fnp_ufunc + fnp_linalg)
// ─────────────────────────────────────────────────────────────────────────────

/// Pure-Rust `matmul(x1, x2, out=None)` supporting 1D/2D/batched N-D broadcasting,
/// negative/non-contiguous strides, dtype promotion, NaNs, and overlap-safe `out=`.
pub fn native_matmul_general(
    py: Python<'_>,
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
    casting: &str,
) -> PyResult<Py<PyAny>> {
    let a = read_any_as_ufunc_array(py, x1, "matmul")?;
    let b = read_any_as_ufunc_array(py, x2, "matmul")?;
    if logical_shape(&a).is_empty() || logical_shape(&b).is_empty() {
        return Err(PyValueError::new_err(
            "matmul: Input operand does not have enough dimensions (has 0, gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)",
        ));
    }
    let result = a.matmul(&b).map_err(|err| map_ufunc_err_py(py, err))?;
    record_native("matmul", "linalg", "fnp_ufunc::matmul");
    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &result, out_obj, casting, "matmul");
    }
    export_ufunc_array(py, &result, true)
}

/// Pure-Rust `dot(a, b, out=None)` supporting 0D/1D/2D/N-D contractions, strided
/// inputs, dtype promotion, NaNs, and overlap-safe `out=`.
pub fn native_dot_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let lhs = read_any_as_ufunc_array(py, a, "dot")?;
    let rhs = read_any_as_ufunc_array(py, b, "dot")?;
    let result = lhs.dot(&rhs).map_err(|err| map_ufunc_err_py(py, err))?;
    record_native("dot", "linalg", "fnp_ufunc::dot");
    if let Some(out_obj) = out
        && !out_obj.is_none()
    {
        return write_ufunc_array_to_out(py, &result, out_obj, "no", "dot");
    }
    export_ufunc_array(py, &result, true)
}

/// Pure-Rust `vdot(a, b)` for strict execution profile.
#[pyfunction]
#[pyo3(signature = (a, b))]
pub fn strict_vdot(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let lhs = read_any_as_ufunc_array(py, a, "vdot")?;
    let rhs = read_any_as_ufunc_array(py, b, "vdot")?;
    let flat_l = lhs.ravel();
    let flat_r = rhs.ravel();
    let promoted = fnp_dtype::promote(flat_l.dtype(), flat_r.dtype());
    let l_s = flat_l
        .cast_numeric_with_flags(promoted)
        .map_err(map_ufunc_error)?
        .0
        .to_storage()
        .map_err(map_ufunc_error)?;
    let r_s = flat_r
        .cast_numeric_with_flags(promoted)
        .map_err(map_ufunc_error)?
        .0
        .to_storage()
        .map_err(map_ufunc_error)?;
    if l_s.len() != r_s.len() {
        return Err(PyValueError::new_err(format!(
            "vdot: flattened sizes {} and {} do not match",
            l_s.len(),
            r_s.len()
        )));
    }
    let out_storage = match (&l_s, &r_s) {
        (ArrayStorage::Complex128(x), ArrayStorage::Complex128(y)) => {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (&(ar, ai), &(br, bi)) in x.iter().zip(y.iter()) {
                // conj(a) * b = (ar - i*ai)(br + i*bi)
                re += ar * br + ai * bi;
                im += ar * bi - ai * br;
            }
            ArrayStorage::Complex128(vec![(re, im)])
        }
        (ArrayStorage::Complex64(x), ArrayStorage::Complex64(y)) => {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (&(ar, ai), &(br, bi)) in x.iter().zip(y.iter()) {
                re += ar * br + ai * bi;
                im += ar * bi - ai * br;
            }
            ArrayStorage::Complex64(vec![(re, im)])
        }
        _ => {
            let dot_res = flat_l
                .dot(&flat_r)
                .map_err(|err| map_ufunc_err_py(py, err))?;
            record_native("vdot", "linalg", "fnp_ufunc::vdot");
            return export_ufunc_array(py, &dot_res, true);
        }
    };
    record_native("vdot", "linalg", "fnp_linalg::vdot_complex");
    export_scalar_from_storage(py, &out_storage)
}

fn linalg_float_output_dtype(in_dt: DType) -> DType {
    match in_dt {
        DType::F32 => DType::F32,
        _ => DType::F64,
    }
}

fn ensure_real_f64_linalg(
    py: Python<'_>,
    op: &str,
    arr: &UFuncArray,
) -> PyResult<(UFuncArray, DType)> {
    if arr.dtype().is_complex() {
        return Err(strict_refusal_err(
            py,
            op,
            "linalg",
            "complex dtype is not supported by this strict native linalg kernel",
        ));
    }
    let out_dt = linalg_float_output_dtype(arr.dtype());
    let f64_arr = if arr.dtype() == DType::F64 && !arr.has_integer_sidecar() {
        arr.clone()
    } else {
        arr.cast_numeric_with_flags(DType::F64)
            .map_err(map_ufunc_error)?
            .0
    };
    Ok((f64_arr, out_dt))
}

fn cast_if_needed(arr: UFuncArray, target: DType) -> PyResult<UFuncArray> {
    if arr.dtype() == target {
        Ok(arr)
    } else {
        Ok(arr
            .cast_numeric_with_flags(target)
            .map_err(map_ufunc_error)?
            .0)
    }
}

/// Pure-Rust `linalg.solve(a, b)` for 2-D and batched real matrices.
pub fn native_solve_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.solve")?;
    let b_raw = read_any_as_ufunc_array(py, b, "linalg.solve")?;
    let (a_arr, a_out_dt) = ensure_real_f64_linalg(py, "linalg.solve", &a_raw)?;
    let (b_arr, b_out_dt) = ensure_real_f64_linalg(py, "linalg.solve", &b_raw)?;
    let out_dt = fnp_dtype::promote(a_out_dt, b_out_dt);

    let a_shape = a_arr.shape();
    let b_shape = b_arr.shape();
    if a_shape.len() < 2 {
        return Err(map_linalg_error(
            py,
            format!(
                "{}-dimensional array given. Array must be at least two-dimensional",
                a_shape.len()
            ),
        ));
    }
    let n = a_shape[a_shape.len() - 1];
    if a_shape[a_shape.len() - 2] != n {
        return Err(map_linalg_error(
            py,
            "Last 2 dimensions of the array must be square",
        ));
    }
    let result = if a_shape.len() == 2 && b_shape.len() == 1 {
        if b_shape[0] != n {
            return Err(PyValueError::new_err(format!(
                "solve: Input operand 1 has a mismatch in its core dimension 0 (expected {n}, got {})",
                b_shape[0]
            )));
        }
        let solved = if n == 0 {
            Vec::new()
        } else {
            fnp_linalg::solve_nxn(a_arr.values(), b_arr.values(), n)
                .map_err(|err| map_linalg_error(py, err))?
        };
        UFuncArray::new(vec![n], solved, DType::F64).map_err(map_ufunc_error)?
    } else if a_shape.len() == 2 && b_shape.len() == 2 {
        if b_shape[0] != n {
            return Err(PyValueError::new_err(format!(
                "solve: Input operand 1 has a mismatch in its core dimension 0 (expected {n}, got {})",
                b_shape[0]
            )));
        }
        let m = b_shape[1];
        let solved = if n == 0 || m == 0 {
            vec![0.0; n * m]
        } else {
            fnp_linalg::solve_nxn_multi(a_arr.values(), b_arr.values(), n, m)
                .map_err(|err| map_linalg_error(py, err))?
        };
        UFuncArray::new(vec![n, m], solved, DType::F64).map_err(map_ufunc_error)?
    } else {
        let vector_rhs = b_shape.len() == 1;
        let b_tail = if vector_rhs { 1 } else { 2 };
        if b_shape.len() < b_tail {
            return Err(PyValueError::new_err(
                "solve: b must be at least 1-dimensional",
            ));
        }
        let out_batch = broadcast_shape(
            &a_shape[..a_shape.len() - 2],
            &b_shape[..b_shape.len() - b_tail],
        )
        .map_err(|err| PyValueError::new_err(format!("solve broadcast mismatch: {err}")))?;
        let mut out_shape = out_batch;
        out_shape.push(n);
        if !vector_rhs {
            out_shape.push(b_shape[b_shape.len() - 1]);
        }
        let solved =
            fnp_linalg::batch_solve(a_arr.values(), a_shape, b_arr.values(), b_shape, vector_rhs)
                .map_err(|err| map_linalg_error(py, err))?;
        UFuncArray::new(out_shape, solved, DType::F64).map_err(map_ufunc_error)?
    };

    let result = cast_if_needed(result, out_dt)?;
    record_native("linalg.solve", "linalg", "fnp_linalg::solve");
    export_ufunc_array(py, &result, false)
}

/// Pure-Rust `linalg.inv(a)` for 2-D and batched real matrices.
pub fn native_inv_general(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.inv")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.inv", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() < 2 {
        return Err(map_linalg_error(
            py,
            format!(
                "{}-dimensional array given. Array must be at least two-dimensional",
                shape.len()
            ),
        ));
    }
    let n = shape[shape.len() - 1];
    if shape[shape.len() - 2] != n {
        return Err(map_linalg_error(
            py,
            "Last 2 dimensions of the array must be square",
        ));
    }
    let values = if shape.len() == 2 {
        if n == 0 {
            Vec::new()
        } else {
            fnp_linalg::inv_nxn(a_arr.values(), n).map_err(|err| map_linalg_error(py, err))?
        }
    } else {
        fnp_linalg::batch_inv(a_arr.values(), shape).map_err(|err| map_linalg_error(py, err))?
    };
    let result = UFuncArray::new(shape.to_vec(), values, DType::F64).map_err(map_ufunc_error)?;
    let result = cast_if_needed(result, out_dt)?;
    record_native("linalg.inv", "linalg", "fnp_linalg::inv");
    export_ufunc_array(py, &result, false)
}

/// Exact partial-pivoting LU determinant (stopping only on an exact zero pivot so
/// well-conditioned matrices with disparate row scales never falsely collapse to 0).
fn lu_det_and_slogdet(a: &[f64], n: usize) -> (f64, f64, f64) {
    if n == 0 {
        return (1.0, 1.0, 0.0);
    }
    let mut lu = a.to_vec();
    let mut sign = 1.0f64;
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = i;
            }
        }
        let pivot = lu[pivot_row * n + k];
        if pivot.is_nan() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if pivot == 0.0 {
            return (0.0, 0.0, f64::NEG_INFINITY);
        }
        if pivot_row != k {
            for col in 0..n {
                lu.swap(k * n + col, pivot_row * n + col);
            }
            sign = -sign;
        }
        let piv = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / piv;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
        }
    }
    let mut logabs = 0.0f64;
    let mut det = sign;
    for i in 0..n {
        let d = lu[i * n + i];
        if d.is_nan() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if d < 0.0 {
            sign = -sign;
        }
        logabs += d.abs().ln();
        det *= d;
    }
    (det, sign, logabs)
}

/// Pure-Rust `linalg.det(a)` for 2-D and batched real matrices.
pub fn native_det_general(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.det")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.det", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() < 2 {
        return Err(map_linalg_error(
            py,
            format!(
                "{}-dimensional array given. Array must be at least two-dimensional",
                shape.len()
            ),
        ));
    }
    let n = shape[shape.len() - 1];
    if shape[shape.len() - 2] != n {
        return Err(map_linalg_error(
            py,
            "Last 2 dimensions of the array must be square",
        ));
    }
    let batch_shape = shape[..shape.len() - 2].to_vec();
    let batch: usize = batch_shape.iter().product();
    let mat_size = n * n;
    let mut dets = Vec::with_capacity(batch);
    for lane in 0..batch {
        let slice = if mat_size == 0 {
            &[][..]
        } else {
            &a_arr.values()[lane * mat_size..(lane + 1) * mat_size]
        };
        dets.push(lu_det_and_slogdet(slice, n).0);
    }
    let result = UFuncArray::new(batch_shape, dets, DType::F64).map_err(map_ufunc_error)?;
    let result = cast_if_needed(result, out_dt)?;
    record_native("linalg.det", "linalg", "fnp_linalg::lu_det");
    export_ufunc_array(py, &result, true)
}

/// Pure-Rust `linalg.slogdet(a)` for 2-D and batched real matrices.
pub fn native_slogdet_general(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.slogdet")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.slogdet", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() < 2 {
        return Err(map_linalg_error(
            py,
            format!(
                "{}-dimensional array given. Array must be at least two-dimensional",
                shape.len()
            ),
        ));
    }
    let n = shape[shape.len() - 1];
    if shape[shape.len() - 2] != n {
        return Err(map_linalg_error(
            py,
            "Last 2 dimensions of the array must be square",
        ));
    }
    let batch_shape = shape[..shape.len() - 2].to_vec();
    let batch: usize = batch_shape.iter().product();
    let mat_size = n * n;
    let mut signs = Vec::with_capacity(batch);
    let mut logdets = Vec::with_capacity(batch);
    for lane in 0..batch {
        let slice = if mat_size == 0 {
            &[][..]
        } else {
            &a_arr.values()[lane * mat_size..(lane + 1) * mat_size]
        };
        let (_, s, l) = lu_det_and_slogdet(slice, n);
        signs.push(s);
        logdets.push(l);
    }
    let sign_arr = cast_if_needed(
        UFuncArray::new(batch_shape.clone(), signs, DType::F64).map_err(map_ufunc_error)?,
        out_dt,
    )?;
    let log_arr = cast_if_needed(
        UFuncArray::new(batch_shape, logdets, DType::F64).map_err(map_ufunc_error)?,
        out_dt,
    )?;
    let py_sign = export_ufunc_array(py, &sign_arr, true)?;
    let py_log = export_ufunc_array(py, &log_arr, true)?;
    record_native("linalg.slogdet", "linalg", "fnp_linalg::lu_slogdet");
    Ok(PyTuple::new(py, [py_sign.bind(py), py_log.bind(py)])?
        .into_any()
        .unbind())
}

/// Pure-Rust `linalg.cholesky(a, *, upper=False)` for 2-D and batched SPD matrices.
pub fn native_cholesky_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    upper: bool,
) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.cholesky")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.cholesky", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() < 2 {
        return Err(map_linalg_error(
            py,
            format!(
                "{}-dimensional array given. Array must be at least two-dimensional",
                shape.len()
            ),
        ));
    }
    let n = shape[shape.len() - 1];
    if shape[shape.len() - 2] != n {
        return Err(map_linalg_error(
            py,
            "Last 2 dimensions of the array must be square",
        ));
    }
    let result = if shape.len() == 2 {
        a_arr
            .cholesky_with_upper(upper)
            .map_err(|err| map_linalg_error(py, err))?
    } else {
        let mut vals = fnp_linalg::batch_cholesky(a_arr.values(), shape)
            .map_err(|err| map_linalg_error(py, err))?;
        if upper && n > 0 {
            let mat = n * n;
            for lane in vals.chunks_exact_mut(mat) {
                for r in 0..n {
                    for c in (r + 1)..n {
                        lane[r * n + c] = lane[c * n + r];
                        lane[c * n + r] = 0.0;
                    }
                }
            }
        }
        UFuncArray::new(shape.to_vec(), vals, DType::F64).map_err(map_ufunc_error)?
    };
    let result = cast_if_needed(result, out_dt)?;
    record_native("linalg.cholesky", "linalg", "fnp_linalg::cholesky");
    export_ufunc_array(py, &result, false)
}

/// Pure-Rust `linalg.qr(a, mode='reduced')` for 2-D real matrices.
pub fn native_qr_general(py: Python<'_>, a: &Bound<'_, PyAny>, mode: &str) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.qr")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.qr", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() != 2 {
        return Err(strict_refusal_err(
            py,
            "linalg.qr",
            "linalg",
            "strict native qr supports 2-D real matrices",
        ));
    }
    let (m, n) = (shape[0], shape[1]);
    let k = m.min(n);
    match mode {
        "reduced" => {
            let (q, r) = fnp_linalg::qr_mxn_reduced(a_arr.values(), m, n)
                .map_err(|err| map_linalg_error(py, err))?;
            let q_arr = cast_if_needed(
                UFuncArray::new(vec![m, k], q, DType::F64).map_err(map_ufunc_error)?,
                out_dt,
            )?;
            let r_arr = cast_if_needed(
                UFuncArray::new(vec![k, n], r, DType::F64).map_err(map_ufunc_error)?,
                out_dt,
            )?;
            record_native("linalg.qr", "linalg", "fnp_linalg::qr_mxn_reduced");
            let py_q = export_ufunc_array(py, &q_arr, false)?;
            let py_r = export_ufunc_array(py, &r_arr, false)?;
            Ok(PyTuple::new(py, [py_q.bind(py), py_r.bind(py)])?
                .into_any()
                .unbind())
        }
        "complete" => {
            let (q, r) = fnp_linalg::qr_mxn(a_arr.values(), m, n)
                .map_err(|err| map_linalg_error(py, err))?;
            let q_arr = cast_if_needed(
                UFuncArray::new(vec![m, m], q, DType::F64).map_err(map_ufunc_error)?,
                out_dt,
            )?;
            let r_arr = cast_if_needed(
                UFuncArray::new(vec![m, n], r, DType::F64).map_err(map_ufunc_error)?,
                out_dt,
            )?;
            record_native("linalg.qr", "linalg", "fnp_linalg::qr_mxn");
            let py_q = export_ufunc_array(py, &q_arr, false)?;
            let py_r = export_ufunc_array(py, &r_arr, false)?;
            Ok(PyTuple::new(py, [py_q.bind(py), py_r.bind(py)])?
                .into_any()
                .unbind())
        }
        "r" => {
            let (_, r) = fnp_linalg::qr_mxn_reduced(a_arr.values(), m, n)
                .map_err(|err| map_linalg_error(py, err))?;
            let r_arr = cast_if_needed(
                UFuncArray::new(vec![k, n], r, DType::F64).map_err(map_ufunc_error)?,
                out_dt,
            )?;
            record_native("linalg.qr", "linalg", "fnp_linalg::qr_mxn_reduced");
            export_ufunc_array(py, &r_arr, false)
        }
        other => Err(PyValueError::new_err(format!(
            "Unrecognized mode '{other}'"
        ))),
    }
}

/// Pure-Rust `linalg.svd(a, full_matrices=True, compute_uv=True)` for 2-D real matrices.
pub fn native_svd_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    full_matrices: bool,
    compute_uv: bool,
) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.svd")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.svd", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() != 2 {
        return Err(strict_refusal_err(
            py,
            "linalg.svd",
            "linalg",
            "strict native svd supports 2-D real matrices",
        ));
    }
    if !compute_uv {
        let s = a_arr.svdvals().map_err(|err| map_linalg_error(py, err))?;
        let s = cast_if_needed(s, out_dt)?;
        record_native("linalg.svd", "linalg", "fnp_linalg::svdvals");
        return export_ufunc_array(py, &s, false);
    }
    let (u, s, vh) = a_arr
        .svd_full(full_matrices)
        .map_err(|err| map_linalg_error(py, err))?;
    let u = cast_if_needed(u, out_dt)?;
    let s = cast_if_needed(s, out_dt)?;
    let vh = cast_if_needed(vh, out_dt)?;
    record_native("linalg.svd", "linalg", "fnp_linalg::svd_full");
    let py_u = export_ufunc_array(py, &u, false)?;
    let py_s = export_ufunc_array(py, &s, false)?;
    let py_vh = export_ufunc_array(py, &vh, false)?;
    Ok(
        PyTuple::new(py, [py_u.bind(py), py_s.bind(py), py_vh.bind(py)])?
            .into_any()
            .unbind(),
    )
}

/// Pure-Rust `linalg.svdvals(x)`.
pub fn native_svdvals_general(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let x_raw = read_any_as_ufunc_array(py, x, "linalg.svdvals")?;
    let (x_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.svdvals", &x_raw)?;
    let s = x_arr.svdvals().map_err(|err| map_linalg_error(py, err))?;
    let s = cast_if_needed(s, out_dt)?;
    record_native("linalg.svdvals", "linalg", "fnp_linalg::svdvals");
    export_ufunc_array(py, &s, false)
}

/// Pure-Rust `linalg.eigh(a, UPLO='L')` and `linalg.eigvalsh(a, UPLO='L')`.
pub fn native_eigh_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    uplo: &str,
    vectors: bool,
) -> PyResult<Py<PyAny>> {
    let op_name = if vectors {
        "linalg.eigh"
    } else {
        "linalg.eigvalsh"
    };
    if !matches!(uplo, "L" | "U" | "l" | "u") {
        return Err(PyValueError::new_err("UPLO argument must be 'L' or 'U'"));
    }
    let uplo_norm = if uplo.eq_ignore_ascii_case("U") {
        "U"
    } else {
        "L"
    };
    let a_raw = read_any_as_ufunc_array(py, a, op_name)?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, op_name, &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() < 2 {
        return Err(map_linalg_error(
            py,
            format!(
                "{}-dimensional array given. Array must be at least two-dimensional",
                shape.len()
            ),
        ));
    }
    if shape[shape.len() - 1] != shape[shape.len() - 2] {
        return Err(map_linalg_error(
            py,
            "Last 2 dimensions of the array must be square",
        ));
    }
    if vectors {
        if shape.len() != 2 {
            return Err(strict_refusal_err(
                py,
                op_name,
                "linalg",
                "strict native eigh supports 2-D symmetric real matrices",
            ));
        }
        let (w, v) = a_arr
            .eigh_with_uplo(uplo_norm)
            .map_err(|err| map_linalg_error(py, err))?;
        let w = cast_if_needed(w, out_dt)?;
        let v = cast_if_needed(v, out_dt)?;
        record_native(op_name, "linalg", "fnp_linalg::eigh");
        let py_w = export_ufunc_array(py, &w, false)?;
        let py_v = export_ufunc_array(py, &v, false)?;
        return Ok(PyTuple::new(py, [py_w.bind(py), py_v.bind(py)])?
            .into_any()
            .unbind());
    }

    let w = if shape.len() == 2 {
        a_arr
            .eigvalsh_with_uplo(uplo_norm)
            .map_err(|err| map_linalg_error(py, err))?
    } else {
        let n = shape[shape.len() - 1];
        let mat = n * n;
        let vals = a_arr.values();
        let batch = vals.len() / mat.max(1);
        let mut sym = vec![0.0f64; vals.len()];
        for b in 0..batch {
            let base = b * mat;
            for r in 0..n {
                for c in 0..n {
                    let src = if uplo_norm == "L" {
                        if c <= r {
                            base + r * n + c
                        } else {
                            base + c * n + r
                        }
                    } else if c >= r {
                        base + r * n + c
                    } else {
                        base + c * n + r
                    };
                    sym[base + r * n + c] = vals[src];
                }
            }
        }
        let w_vals =
            fnp_linalg::batch_eigvalsh(&sym, shape).map_err(|err| map_linalg_error(py, err))?;
        let mut out_shape = shape[..shape.len() - 2].to_vec();
        out_shape.push(n);
        UFuncArray::new(out_shape, w_vals, DType::F64).map_err(map_ufunc_error)?
    };
    let w = cast_if_needed(w, out_dt)?;
    record_native(op_name, "linalg", "fnp_linalg::eigvalsh");
    export_ufunc_array(py, &w, false)
}

/// Pure-Rust `linalg.norm(x, ord=None, axis=None, keepdims=False)`.
pub fn native_norm_general(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    ord: Option<&Bound<'_, PyAny>>,
    axis: Option<&Bound<'_, PyAny>>,
    keepdims: bool,
) -> PyResult<Py<PyAny>> {
    let x_raw = read_any_as_ufunc_array(py, x, "linalg.norm")?;
    let (x_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.norm", &x_raw)?;
    let shape = x_arr.shape();
    let ndim = shape.len();

    let axes = parse_optional_axes(py, axis, ndim)?;
    let ord_none = ord.is_none_or(|o| o.is_none());

    // Flat vector / Frobenius norm when axis is None.
    if axes.is_none() {
        let vals = x_arr.values();
        let scalar = if ord_none {
            vals.iter().map(|&v| v * v).sum::<f64>().sqrt()
        } else if let Some(ord_obj) = ord {
            if let Ok(s) = ord_obj.extract::<&str>() {
                if ndim != 2 {
                    return Err(PyValueError::new_err("Invalid norm order for vectors."));
                }
                match s {
                    "fro" => vals.iter().map(|&v| v * v).sum::<f64>().sqrt(),
                    "nuc" => {
                        let sv = x_arr.svdvals().map_err(|err| map_linalg_error(py, err))?;
                        sv.values().iter().sum::<f64>()
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "Invalid norm order '{other}' for matrices"
                        )));
                    }
                }
            } else if let Ok(p) = ord_obj.extract::<f64>() {
                if ndim == 2 {
                    matrix_norm_2d(vals, shape[0], shape[1], p, &x_arr, py)?
                } else {
                    vector_norm_slice(vals, p)
                }
            } else {
                return Err(PyValueError::new_err("Invalid norm order"));
            }
        } else {
            unreachable!()
        };
        let out_shape = if keepdims { vec![1; ndim] } else { Vec::new() };
        let res = cast_if_needed(
            UFuncArray::new(out_shape, vec![scalar], DType::F64).map_err(map_ufunc_error)?,
            out_dt,
        )?;
        record_native("linalg.norm", "linalg", "fnp_linalg::norm");
        return export_ufunc_array(py, &res, !keepdims);
    }

    let axes = axes.unwrap();
    if axes.len() == 1 {
        let ax = axes[0];
        let p = if ord_none {
            2.0
        } else if let Some(ord_obj) = ord {
            ord_obj
                .extract::<f64>()
                .map_err(|_| PyValueError::new_err("Invalid norm order for vectors."))?
        } else {
            2.0
        };
        let outer: usize = shape[..ax].iter().product();
        let axis_len = shape[ax];
        let inner: usize = shape[ax + 1..].iter().product();
        let vals = x_arr.values();
        let mut out_vals = Vec::with_capacity(outer * inner);
        let mut lane = vec![0.0f64; axis_len];
        for o in 0..outer {
            for i in 0..inner {
                for a_idx in 0..axis_len {
                    lane[a_idx] = vals[(o * axis_len + a_idx) * inner + i];
                }
                out_vals.push(vector_norm_slice(&lane, p));
            }
        }
        let mut out_shape = shape.to_vec();
        if keepdims {
            out_shape[ax] = 1;
        } else {
            out_shape.remove(ax);
        }
        let res = cast_if_needed(
            UFuncArray::new(out_shape, out_vals, DType::F64).map_err(map_ufunc_error)?,
            out_dt,
        )?;
        record_native("linalg.norm", "linalg", "fnp_linalg::vector_norm_axis");
        return export_ufunc_array(py, &res, !keepdims);
    }

    Err(strict_refusal_err(
        py,
        "linalg.norm",
        "linalg",
        "multi-axis matrix norm is not supported in this strict kernel",
    ))
}

fn vector_norm_slice(vals: &[f64], p: f64) -> f64 {
    if vals.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    if p == 2.0 {
        vals.iter().map(|&v| v * v).sum::<f64>().sqrt()
    } else if p == 1.0 {
        vals.iter().map(|&v| v.abs()).sum::<f64>()
    } else if p == f64::INFINITY {
        vals.iter().map(|&v| v.abs()).fold(0.0f64, f64::max)
    } else if p == f64::NEG_INFINITY {
        vals.iter().map(|&v| v.abs()).fold(f64::INFINITY, f64::min)
    } else if p == 0.0 {
        vals.iter().filter(|&&v| v != 0.0).count() as f64
    } else {
        vals.iter()
            .map(|&v| v.abs().powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
    }
}

fn matrix_norm_2d(
    vals: &[f64],
    m: usize,
    n: usize,
    p: f64,
    arr: &UFuncArray,
    py: Python<'_>,
) -> PyResult<f64> {
    if vals.iter().any(|v| v.is_nan()) {
        return Ok(f64::NAN);
    }
    if p == 1.0 {
        let mut best = 0.0f64;
        for c in 0..n {
            let s: f64 = (0..m).map(|r| vals[r * n + c].abs()).sum();
            best = best.max(s);
        }
        Ok(best)
    } else if p == -1.0 {
        let mut best = f64::INFINITY;
        for c in 0..n {
            let s: f64 = (0..m).map(|r| vals[r * n + c].abs()).sum();
            best = best.min(s);
        }
        Ok(best)
    } else if p == f64::INFINITY {
        let mut best = 0.0f64;
        for r in 0..m {
            let s: f64 = (0..n).map(|c| vals[r * n + c].abs()).sum();
            best = best.max(s);
        }
        Ok(best)
    } else if p == f64::NEG_INFINITY {
        let mut best = f64::INFINITY;
        for r in 0..m {
            let s: f64 = (0..n).map(|c| vals[r * n + c].abs()).sum();
            best = best.min(s);
        }
        Ok(best)
    } else if p == 2.0 {
        let sv = arr.svdvals().map_err(|err| map_linalg_error(py, err))?;
        Ok(sv.values().first().copied().unwrap_or(0.0))
    } else if p == -2.0 {
        let sv = arr.svdvals().map_err(|err| map_linalg_error(py, err))?;
        Ok(sv.values().last().copied().unwrap_or(0.0))
    } else {
        Err(PyValueError::new_err("Invalid norm order for matrices."))
    }
}

/// Pure-Rust `linalg.pinv(a, rcond=None)` for 2-D real matrices.
pub fn native_pinv_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    rcond: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.pinv")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.pinv", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() != 2 {
        return Err(strict_refusal_err(
            py,
            "linalg.pinv",
            "linalg",
            "strict native pinv supports 2-D real matrices",
        ));
    }
    let (m, n) = (shape[0], shape[1]);
    let default_eps = if out_dt == DType::F32 {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    let rc = rcond.unwrap_or(default_eps * (m.max(n) as f64));
    let vals =
        fnp_linalg::pinv_mxn(a_arr.values(), m, n, rc).map_err(|err| map_linalg_error(py, err))?;
    let res = cast_if_needed(
        UFuncArray::new(vec![n, m], vals, DType::F64).map_err(map_ufunc_error)?,
        out_dt,
    )?;
    record_native("linalg.pinv", "linalg", "fnp_linalg::pinv_mxn");
    export_ufunc_array(py, &res, false)
}

/// Pure-Rust `linalg.matrix_rank(A, tol=None)` for 2-D real matrices.
pub fn native_matrix_rank_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    tol: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.matrix_rank")?;
    let (a_arr, out_dt) = ensure_real_f64_linalg(py, "linalg.matrix_rank", &a_raw)?;
    let shape = a_arr.shape();
    if shape.len() < 2 {
        let nz = a_arr.values().iter().any(|&v| v != 0.0);
        let rank = i64::from(nz);
        record_native("linalg.matrix_rank", "linalg", "fnp_linalg::matrix_rank_1d");
        return export_scalar_from_storage(py, &ArrayStorage::I64(vec![rank]));
    }
    if shape.len() != 2 {
        return Err(strict_refusal_err(
            py,
            "linalg.matrix_rank",
            "linalg",
            "strict native matrix_rank supports up to 2-D real matrices",
        ));
    }
    let sv = a_arr.svdvals().map_err(|err| map_linalg_error(py, err))?;
    let s = sv.values();
    let eps = if out_dt == DType::F32 {
        f64::from(f32::EPSILON)
    } else {
        f64::EPSILON
    };
    let cutoff = tol.unwrap_or_else(|| {
        s.first().copied().unwrap_or(0.0) * (shape[0].max(shape[1]) as f64) * eps
    });
    let rank = s.iter().filter(|&&v| v > cutoff).count() as i64;
    record_native("linalg.matrix_rank", "linalg", "fnp_linalg::matrix_rank");
    export_scalar_from_storage(py, &ArrayStorage::I64(vec![rank]))
}

/// Pure-Rust `linalg.lstsq(a, b, rcond=None)` for 2-D real `a` and 1-D/2-D `b`.
pub fn native_lstsq_general(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    rcond: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let a_raw = read_any_as_ufunc_array(py, a, "linalg.lstsq")?;
    let b_raw = read_any_as_ufunc_array(py, b, "linalg.lstsq")?;
    let (a_arr, a_dt) = ensure_real_f64_linalg(py, "linalg.lstsq", &a_raw)?;
    let (b_arr, b_dt) = ensure_real_f64_linalg(py, "linalg.lstsq", &b_raw)?;
    let out_dt = fnp_dtype::promote(a_dt, b_dt);
    let a_shape = a_arr.shape();
    let b_shape = b_arr.shape();
    if a_shape.len() != 2 || !(1..=2).contains(&b_shape.len()) {
        return Err(map_linalg_error(
            py,
            "lstsq requires 2-D coefficient matrix and 1-D or 2-D right-hand side",
        ));
    }
    let (m, n) = (a_shape[0], a_shape[1]);
    if b_shape[0] != m {
        return Err(map_linalg_error(py, "Incompatible dimensions"));
    }
    let nrhs = if b_shape.len() == 1 { 1 } else { b_shape[1] };
    let (x_vals, residuals, rank, singular) =
        fnp_linalg::lstsq_svd_multi(a_arr.values(), b_arr.values(), m, n, nrhs, rcond)
            .map_err(|err| map_linalg_error(py, err))?;
    let x_shape = if b_shape.len() == 1 {
        vec![n]
    } else {
        vec![n, nrhs]
    };
    let x_arr = cast_if_needed(
        UFuncArray::new(x_shape, x_vals, DType::F64).map_err(map_ufunc_error)?,
        out_dt,
    )?;
    let res_arr = cast_if_needed(
        UFuncArray::new(vec![residuals.len()], residuals, DType::F64).map_err(map_ufunc_error)?,
        out_dt,
    )?;
    let s_arr = cast_if_needed(
        UFuncArray::new(vec![singular.len()], singular, DType::F64).map_err(map_ufunc_error)?,
        out_dt,
    )?;
    let py_x = export_ufunc_array(py, &x_arr, false)?;
    let py_res = export_ufunc_array(py, &res_arr, false)?;
    let py_rank = export_scalar_from_storage(py, &ArrayStorage::I64(vec![rank as i64]))?;
    let py_s = export_ufunc_array(py, &s_arr, false)?;
    record_native("linalg.lstsq", "linalg", "fnp_linalg::lstsq_svd_multi");
    Ok(PyTuple::new(
        py,
        [
            py_x.bind(py),
            py_res.bind(py),
            py_rank.bind(py),
            py_s.bind(py),
        ],
    )?
    .into_any()
    .unbind())
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. STRICT-PROFILE CREATION, DTYPE & INTERCHANGE HELPERS
// ─────────────────────────────────────────────────────────────────────────────

/// Pure-Rust `zeros(shape, dtype=None)` allocating via interchange and zero-filling in Rust.
pub fn native_zeros_strict(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: Option<&str>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if let Some(ord) = order
        && !matches!(ord, "C" | "K" | "A")
    {
        return Err(strict_refusal_err(
            py,
            "zeros",
            "creation",
            &format!("order='{ord}' is not supported under strict execution profile"),
        ));
    }
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            if matches!(key, "device" | "like") && v.is_none() {
                continue;
            }
            return Err(strict_refusal_err(
                py,
                "zeros",
                "creation",
                &format!("keyword '{key}' is not supported under strict execution profile"),
            ));
        }
    }
    let dims = parse_usize_shape(shape)?;
    let dt = resolve_optional_dtype(dtype)?.unwrap_or(DType::F64);
    let count = element_count(&dims).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let storage = ArrayStorage::zeros(dt, count);
    record_native("zeros", "creation", "fnp_dtype::ArrayStorage::zeros");
    export_storage_as_ndarray(py, &dims, storage)
}

/// Pure-Rust `ones(shape, dtype=None)` allocating via interchange and filling in Rust.
pub fn native_ones_strict(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: Option<&str>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if let Some(ord) = order
        && !matches!(ord, "C" | "K" | "A")
    {
        return Err(strict_refusal_err(
            py,
            "ones",
            "creation",
            &format!("order='{ord}' is not supported under strict execution profile"),
        ));
    }
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            if matches!(key, "device" | "like") && v.is_none() {
                continue;
            }
            return Err(strict_refusal_err(
                py,
                "ones",
                "creation",
                &format!("keyword '{key}' is not supported under strict execution profile"),
            ));
        }
    }
    let dims = parse_usize_shape(shape)?;
    let dt = resolve_optional_dtype(dtype)?.unwrap_or(DType::F64);
    let count = element_count(&dims).map_err(|err| PyValueError::new_err(err.to_string()))?;
    let storage = fill_storage_one(dt, count)?;
    record_native("ones", "creation", "fnp_dtype::fill_ones");
    export_storage_as_ndarray(py, &dims, storage)
}

fn fill_storage_one(dt: DType, count: usize) -> PyResult<ArrayStorage> {
    Ok(match dt {
        DType::Bool => ArrayStorage::Bool(vec![true; count]),
        DType::I8 => ArrayStorage::I8(vec![1; count]),
        DType::I16 => ArrayStorage::I16(vec![1; count]),
        DType::I32 => ArrayStorage::I32(vec![1; count]),
        DType::I64 => ArrayStorage::I64(vec![1; count]),
        DType::U8 => ArrayStorage::U8(vec![1; count]),
        DType::U16 => ArrayStorage::U16(vec![1; count]),
        DType::U32 => ArrayStorage::U32(vec![1; count]),
        DType::U64 => ArrayStorage::U64(vec![1; count]),
        DType::F16 => ArrayStorage::F16(vec![fnp_dtype::f16_from_f64(1.0); count]),
        DType::F32 => ArrayStorage::F32(vec![1.0; count]),
        DType::F64 => ArrayStorage::F64(vec![1.0; count]),
        DType::Complex64 => ArrayStorage::Complex64(vec![(1.0, 0.0); count]),
        DType::Complex128 => ArrayStorage::Complex128(vec![(1.0, 0.0); count]),
        other => {
            return Err(PyTypeError::new_err(format!(
                "unsupported dtype {} for ones",
                other.name()
            )));
        }
    })
}

/// Pure-Rust `empty(shape, dtype=None)` using pure container allocation interchange.
pub fn native_empty_strict(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mut shape_obj: Option<Bound<'_, PyAny>> = args.get_item(0).ok();
    let mut dtype_obj: Option<Bound<'_, PyAny>> = args.get_item(1).ok();
    let mut order_obj: Option<Bound<'_, PyAny>> = args.get_item(2).ok();
    if args.len() > 3 {
        return Err(PyTypeError::new_err(format!(
            "empty() takes from 1 to 3 positional arguments but {} were given",
            args.len()
        )));
    }
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            match key {
                "shape" => shape_obj = Some(v),
                "dtype" => dtype_obj = Some(v),
                "order" => order_obj = Some(v),
                "device" | "like" if v.is_none() => {}
                other => {
                    return Err(strict_refusal_err(
                        py,
                        "empty",
                        "creation",
                        &format!(
                            "keyword '{other}' is not supported under strict execution profile"
                        ),
                    ));
                }
            }
        }
    }
    if let Some(ord) = order_obj.as_ref()
        && !ord.is_none()
        && !matches!(ord.extract::<&str>().ok(), Some("C" | "K" | "A"))
    {
        return Err(strict_refusal_err(
            py,
            "empty",
            "creation",
            "non-C order is not supported under strict execution profile",
        ));
    }
    let Some(shape) = shape_obj else {
        return Err(PyTypeError::new_err(
            "empty() missing required argument 'shape'",
        ));
    };
    let dims = parse_usize_shape(&shape)?;
    let dt = resolve_optional_dtype(dtype_obj.as_ref())?.unwrap_or(DType::F64);
    let arr = alloc_empty_container(py, &dims, dt)?;
    record_native("empty", "creation", "interchange::alloc_empty_container");
    Ok(arr.unbind())
}

/// Pure-Rust `empty_like(prototype, dtype=None)` for strict profile surface binding.
#[pyfunction]
#[pyo3(signature = (prototype, dtype=None, order="K", subok=true, shape=None))]
pub fn strict_empty_like(
    py: Python<'_>,
    prototype: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: &str,
    subok: bool,
    shape: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let _ = (order, subok);
    let arr = read_any_as_ufunc_array(py, prototype, "empty_like")?;
    let dims = match shape {
        Some(s) if !s.is_none() => parse_usize_shape(s)?,
        _ => logical_shape(&arr).to_vec(),
    };
    let dt = resolve_optional_dtype(dtype)?.unwrap_or_else(|| arr.dtype());
    let out = alloc_empty_container(py, &dims, dt)?;
    record_native(
        "empty_like",
        "creation",
        "interchange::alloc_empty_container",
    );
    Ok(out.unbind())
}

/// Pure-Rust `promote_types(type1, type2)` powered by `fnp_dtype::promote`.
#[pyfunction]
pub fn strict_promote_types(
    py: Python<'_>,
    type1: &Bound<'_, PyAny>,
    type2: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let d1 = PyDType::resolve_spec(Some(type1))?;
    let d2 = PyDType::resolve_spec(Some(type2))?;
    let out = fnp_dtype::promote(d1, d2);
    record_native("promote_types", "ufunc", "fnp_dtype::promote");
    let name = crate::interchange::numpy_dtype_name(out).ok_or_else(|| {
        PyTypeError::new_err(format!("cannot export promoted dtype {}", out.name()))
    })?;
    Ok(crate::cached_dtype_named(py, name)?.clone().unbind())
}

/// Pure-Rust `can_cast(from_, to, casting='safe')` powered by `fnp_dtype::can_cast`.
#[pyfunction]
#[pyo3(signature = (from_, to, casting="safe"))]
pub fn strict_can_cast(
    from_: &Bound<'_, PyAny>,
    to: &Bound<'_, PyAny>,
    casting: &str,
) -> PyResult<bool> {
    let d1 = PyDType::resolve_spec(Some(from_))?;
    let d2 = PyDType::resolve_spec(Some(to))?;
    if !matches!(casting, "no" | "equiv" | "safe" | "same_kind" | "unsafe") {
        return Err(PyValueError::new_err(format!(
            "casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe', got '{casting}'"
        )));
    }
    record_native("can_cast", "ufunc", "fnp_dtype::can_cast");
    Ok(fnp_dtype::can_cast(d1, d2, casting))
}

/// Pure-Rust `result_type(*arrays_and_dtypes)` powered by `fnp_dtype::promote`.
#[pyfunction]
#[pyo3(signature = (*arrays_and_dtypes))]
pub fn strict_result_type(
    py: Python<'_>,
    arrays_and_dtypes: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    if arrays_and_dtypes.is_empty() {
        return Err(PyValueError::new_err(
            "at least one array or dtype is required",
        ));
    }
    let mut strong: Option<DType> = None;
    let mut weak: Vec<WeakScalar> = Vec::new();
    for item in arrays_and_dtypes.iter() {
        if let Some(ws) = detect_weak_scalar(&item) {
            weak.push(ws);
        } else if let Ok(dt) = PyDType::resolve_spec(Some(&item)) {
            strong = Some(strong.map_or(dt, |cur| fnp_dtype::promote(cur, dt)));
        } else if let Ok(dtype_attr) = item.getattr(intern!(py, "dtype")) {
            let dt = PyDType::resolve_spec(Some(&dtype_attr))?;
            strong = Some(strong.map_or(dt, |cur| fnp_dtype::promote(cur, dt)));
        } else {
            let arr = read_any_as_ufunc_array(py, &item, "result_type")?;
            strong = Some(strong.map_or(arr.dtype(), |cur| fnp_dtype::promote(cur, arr.dtype())));
        }
    }
    let mut resolved = strong.unwrap_or_else(|| {
        let mut dt = DType::Bool;
        for w in &weak {
            let wdt = match w {
                WeakScalar::Bool(_) => DType::Bool,
                WeakScalar::Int(_) => DType::I64,
                WeakScalar::Float(_) => DType::F64,
                WeakScalar::Complex(_, _) => DType::Complex128,
            };
            dt = fnp_dtype::promote(dt, wdt);
        }
        dt
    });
    if strong.is_some() {
        for w in weak {
            resolved = promote_array_with_weak_scalar(resolved, w)?;
        }
    }
    record_native("result_type", "ufunc", "fnp_dtype::promote");
    let name = crate::interchange::numpy_dtype_name(resolved).ok_or_else(|| {
        PyTypeError::new_err(format!("cannot export result dtype {}", resolved.name()))
    })?;
    Ok(crate::cached_dtype_named(py, name)?.clone().unbind())
}

/// Pure-Rust `isscalar(element)` for strict profile surface binding.
#[pyfunction]
pub fn strict_isscalar(py: Python<'_>, element: &Bound<'_, PyAny>) -> PyResult<bool> {
    let result = is_scalar_input(py, element)
        || element.is_instance_of::<PyString>()
        || element.is_instance_of::<pyo3::types::PyBytes>();
    record_native("isscalar", "ufunc", "fnp_python::isscalar");
    Ok(result)
}

/// Pure-Rust `real(val)` / `imag(val)` for strict profile surface binding.
#[pyfunction]
pub fn strict_real(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let arr = read_any_as_ufunc_array(py, val, "real")?;
    let shape = logical_shape(&arr).to_vec();
    let storage = arr.to_storage().map_err(map_ufunc_error)?;
    let out = match storage {
        ArrayStorage::Complex64(v) => ArrayStorage::F32(v.into_iter().map(|(r, _)| r).collect()),
        ArrayStorage::Complex128(v) => ArrayStorage::F64(v.into_iter().map(|(r, _)| r).collect()),
        other => other,
    };
    record_native("real", "ufunc", "fnp_ufunc::real");
    export_storage_as_ndarray(py, &shape, out)
}

#[pyfunction]
pub fn strict_imag(py: Python<'_>, val: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let arr = read_any_as_ufunc_array(py, val, "imag")?;
    let shape = logical_shape(&arr).to_vec();
    let storage = arr.to_storage().map_err(map_ufunc_error)?;
    let out = match storage {
        ArrayStorage::Complex64(v) => ArrayStorage::F32(v.into_iter().map(|(_, i)| i).collect()),
        ArrayStorage::Complex128(v) => ArrayStorage::F64(v.into_iter().map(|(_, i)| i).collect()),
        other => ArrayStorage::zeros(other.dtype(), other.len()),
    };
    record_native("imag", "ufunc", "fnp_ufunc::imag");
    export_storage_as_ndarray(py, &shape, out)
}

/// Pure-interchange metered `array`/`asarray`/`asanyarray`/`ascontiguousarray`/`asfortranarray`.
#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
pub fn interchange_array_ctor(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    record_interchange("array", "array container construction");
    Ok(cached_numpy(py)?
        .getattr(intern!(py, "array"))?
        .call(args, kwargs)?
        .unbind())
}

#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
pub fn interchange_asarray_ctor(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    record_interchange("asarray", "array container view/conversion");
    Ok(cached_numpy(py)?
        .getattr(intern!(py, "asarray"))?
        .call(args, kwargs)?
        .unbind())
}

#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
pub fn interchange_asanyarray_ctor(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    record_interchange("asanyarray", "array container view/conversion");
    Ok(cached_numpy(py)?
        .getattr(intern!(py, "asanyarray"))?
        .call(args, kwargs)?
        .unbind())
}

#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
pub fn interchange_ascontiguousarray_ctor(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    record_interchange("ascontiguousarray", "contiguous container conversion");
    Ok(cached_numpy(py)?
        .getattr(intern!(py, "ascontiguousarray"))?
        .call(args, kwargs)?
        .unbind())
}

#[pyfunction]
#[pyo3(signature = (*args, **kwargs))]
pub fn interchange_asfortranarray_ctor(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    record_interchange("asfortranarray", "fortran-order container conversion");
    Ok(cached_numpy(py)?
        .getattr(intern!(py, "asfortranarray"))?
        .call(args, kwargs)?
        .unbind())
}

/// Pure-Rust `ufunc.reduce` for core associative binary ufuncs under strict profile.
pub fn native_ufunc_reduce_strict(
    py: Python<'_>,
    kind: UFuncKind,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let op_name = format!("{}.reduce", kind.name());
    if args.is_empty() {
        return Err(PyTypeError::new_err(format!(
            "{op_name}() takes at least 1 argument (0 given)"
        )));
    }
    let a = args.get_item(0)?;
    let mut axis_obj: Option<Bound<'_, PyAny>> = if args.len() >= 2 {
        Some(args.get_item(1)?)
    } else {
        None
    };
    let mut dtype_obj: Option<Bound<'_, PyAny>> = if args.len() >= 3 {
        Some(args.get_item(2)?)
    } else {
        None
    };
    let mut out_obj: Option<Bound<'_, PyAny>> = if args.len() >= 4 {
        Some(args.get_item(3)?)
    } else {
        None
    };
    let mut keepdims = false;
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            match key {
                "axis" => axis_obj = Some(v),
                "dtype" => dtype_obj = Some(v),
                "out" => out_obj = Some(v),
                "keepdims" => keepdims = v.is_truthy()?,
                other => {
                    return Err(strict_refusal_err(
                        py,
                        &op_name,
                        "reduction",
                        &format!(
                            "keyword '{other}' is not supported under strict execution profile"
                        ),
                    ));
                }
            }
        }
    }
    // NumPy's `ufunc.reduce` defaults to `axis=0` (unlike `np.sum` which defaults to `axis=None`).
    let default_zero = 0isize.into_pyobject(py)?.into_any();
    let effective_axis = match &axis_obj {
        None => Some(&default_zero),
        Some(v) if v.is_none() => None,
        Some(v) => Some(v),
    };
    let red_kind = match kind {
        UFuncKind::Add => StrictReductionKind::Sum,
        UFuncKind::Multiply => StrictReductionKind::Prod,
        UFuncKind::Maximum => StrictReductionKind::Max,
        UFuncKind::Minimum => StrictReductionKind::Min,
        UFuncKind::LogicalAnd => StrictReductionKind::All,
        UFuncKind::LogicalOr => StrictReductionKind::Any,
        _ => {
            return Err(strict_refusal_err(
                py,
                &op_name,
                "reduction",
                "ufunc.reduce is not natively implemented for this ufunc under strict execution profile",
            ));
        }
    };
    native_reduction_general(
        py,
        red_kind,
        &a,
        effective_axis,
        dtype_obj.as_ref(),
        out_obj.as_ref(),
        keepdims,
        0,
    )
}

/// Pure-Rust `arange(...)` under strict profile (no computational NumPy calls).
pub fn native_arange_strict(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mut start_obj: Option<Bound<'_, PyAny>> = None;
    let mut stop_obj: Option<Bound<'_, PyAny>> = None;
    let mut step_obj: Option<Bound<'_, PyAny>> = None;
    let mut dtype_obj: Option<Bound<'_, PyAny>> = None;

    match args.len() {
        0 => {}
        1 => stop_obj = Some(args.get_item(0)?),
        2 => {
            start_obj = Some(args.get_item(0)?);
            stop_obj = Some(args.get_item(1)?);
        }
        3 => {
            start_obj = Some(args.get_item(0)?);
            stop_obj = Some(args.get_item(1)?);
            step_obj = Some(args.get_item(2)?);
        }
        4 => {
            start_obj = Some(args.get_item(0)?);
            stop_obj = Some(args.get_item(1)?);
            step_obj = Some(args.get_item(2)?);
            dtype_obj = Some(args.get_item(3)?);
        }
        _ => {
            return Err(PyTypeError::new_err(
                "arange() takes from 1 to 4 positional arguments",
            ));
        }
    }
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: &str = k.extract()?;
            match key {
                "start" => start_obj = Some(v),
                "stop" => stop_obj = Some(v),
                "step" => step_obj = Some(v),
                "dtype" => dtype_obj = Some(v),
                "device" | "like" if v.is_none() => {}
                other => {
                    return Err(strict_refusal_err(
                        py,
                        "arange",
                        "creation",
                        &format!(
                            "keyword '{other}' is not supported under strict execution profile"
                        ),
                    ));
                }
            }
        }
    }
    let Some(stop_val) = stop_obj else {
        return Err(PyTypeError::new_err(
            "arange() requires stop to be specified",
        ));
    };
    let explicit_dt = resolve_optional_dtype(dtype_obj.as_ref())?;
    let all_int = start_obj
        .as_ref()
        .is_none_or(|v| v.is_instance_of::<PyInt>() && !v.is_instance_of::<PyBool>())
        && stop_val.is_instance_of::<PyInt>()
        && !stop_val.is_instance_of::<PyBool>()
        && step_obj
            .as_ref()
            .is_none_or(|v| v.is_instance_of::<PyInt>() && !v.is_instance_of::<PyBool>());

    let target_dt = explicit_dt.unwrap_or(if all_int { DType::I64 } else { DType::F64 });
    let arr = if target_dt.is_integer() && all_int {
        let start = start_obj
            .as_ref()
            .map(|v| v.extract::<i64>())
            .transpose()?
            .unwrap_or(0);
        let stop = stop_val.extract::<i64>()?;
        let step = step_obj
            .as_ref()
            .map(|v| v.extract::<i64>())
            .transpose()?
            .unwrap_or(1);
        if step == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "division by zero",
            ));
        }
        let mut vals = Vec::new();
        let mut cur = start;
        if step > 0 {
            while cur < stop {
                vals.push(cur);
                match cur.checked_add(step) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        } else {
            while cur > stop {
                vals.push(cur);
                match cur.checked_add(step) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
        }
        let n = vals.len();
        let base =
            UFuncArray::from_storage(vec![n], ArrayStorage::I64(vals)).map_err(map_ufunc_error)?;
        if target_dt == DType::I64 {
            base
        } else {
            base.cast_numeric_with_flags(target_dt)
                .map_err(map_ufunc_error)?
                .0
        }
    } else {
        let start = start_obj
            .as_ref()
            .map(|v| v.extract::<f64>())
            .transpose()?
            .unwrap_or(0.0);
        let stop = stop_val.extract::<f64>()?;
        let step = step_obj
            .as_ref()
            .map(|v| v.extract::<f64>())
            .transpose()?
            .unwrap_or(1.0);
        if step == 0.0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "division by zero",
            ));
        }
        let raw_len = ((stop - start) / step).ceil();
        if !raw_len.is_finite() {
            return Err(PyValueError::new_err(
                "arange: cannot compute length for non-finite bounds",
            ));
        }
        let n = if raw_len <= 0.0 {
            0usize
        } else {
            raw_len as usize
        };
        let vals: Vec<f64> = (0..n).map(|i| start + (i as f64) * step).collect();
        let base =
            UFuncArray::from_storage(vec![n], ArrayStorage::F64(vals)).map_err(map_ufunc_error)?;
        if target_dt == DType::F64 {
            base
        } else {
            base.cast_numeric_with_flags(target_dt)
                .map_err(map_ufunc_error)?
                .0
        }
    };
    record_native("arange", "creation", "fnp_ufunc::arange");
    export_ufunc_array(py, &arr, false)
}

/// Pure-Rust `linspace(...)` under strict profile.
#[allow(clippy::too_many_arguments)]
pub fn native_linspace_strict(
    py: Python<'_>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    num: isize,
    endpoint: bool,
    retstep: bool,
    dtype: Option<&Bound<'_, PyAny>>,
    axis: isize,
    device: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if device.is_some_and(|d| !d.is_none()) || axis != 0 {
        return Err(strict_refusal_err(
            py,
            "linspace",
            "creation",
            "non-default axis or device is not supported under strict execution profile",
        ));
    }
    if num < 0 {
        return Err(PyValueError::new_err(format!(
            "Number of samples, {num}, must be non-negative."
        )));
    }
    let n = num as usize;
    let s = start.extract::<f64>()?;
    let e = stop.extract::<f64>()?;
    let div = if endpoint {
        if n > 1 { (n - 1) as f64 } else { 0.0 }
    } else {
        n as f64
    };
    let step = if div > 0.0 { (e - s) / div } else { f64::NAN };
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        if endpoint && n > 1 && i == n - 1 {
            vals.push(e);
        } else if div > 0.0 {
            vals.push(s + (i as f64) * step);
        } else {
            vals.push(s);
        }
    }
    let target_dt = resolve_optional_dtype(dtype)?.unwrap_or(DType::F64);
    let base =
        UFuncArray::from_storage(vec![n], ArrayStorage::F64(vals)).map_err(map_ufunc_error)?;
    let final_arr = if target_dt == DType::F64 {
        base
    } else {
        base.cast_numeric_with_flags(target_dt)
            .map_err(map_ufunc_error)?
            .0
    };
    record_native("linspace", "creation", "fnp_ufunc::linspace");
    let out = export_ufunc_array(py, &final_arr, false)?;
    if retstep {
        let step_py = export_scalar_from_storage(py, &ArrayStorage::F64(vec![step]))?;
        return Ok(PyTuple::new(py, [out, step_py])?.into_any().unbind());
    }
    Ok(out)
}

/// Pure-Rust `eye(N, M=None, k=0, dtype=float64)` / `identity(n, dtype=float64)` under strict profile.
pub fn native_eye_strict(
    py: Python<'_>,
    n: isize,
    m: Option<isize>,
    k: isize,
    dtype: Option<&Bound<'_, PyAny>>,
    op_name: &str,
) -> PyResult<Py<PyAny>> {
    if n < 0 {
        return Err(PyValueError::new_err("negative dimensions are not allowed"));
    }
    let rows = n as usize;
    let cols = match m {
        None => rows,
        Some(mv) if mv < 0 => {
            return Err(PyValueError::new_err("negative dimensions are not allowed"));
        }
        Some(mv) => mv as usize,
    };
    let target_dt = resolve_optional_dtype(dtype)?.unwrap_or(DType::F64);
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("eye dimensions overflow"))?;
    let mut vals = vec![0.0f64; total];
    for r in 0..rows {
        let c = r as isize + k;
        if c >= 0 && (c as usize) < cols {
            vals[r * cols + (c as usize)] = 1.0;
        }
    }
    let base = UFuncArray::from_storage(vec![rows, cols], ArrayStorage::F64(vals))
        .map_err(map_ufunc_error)?;
    let final_arr = if target_dt == DType::F64 {
        base
    } else {
        base.cast_numeric_with_flags(target_dt)
            .map_err(map_ufunc_error)?
            .0
    };
    record_native(op_name, "creation", "fnp_ufunc::eye");
    export_ufunc_array(py, &final_arr, false)
}

/// Pure-Rust `full(shape, fill_value, dtype=None)` under strict profile.
pub fn native_full_strict(
    py: Python<'_>,
    shape: &Bound<'_, PyAny>,
    fill_value: &Bound<'_, PyAny>,
    dtype: Option<&Bound<'_, PyAny>>,
    order: Option<&str>,
) -> PyResult<Py<PyAny>> {
    if let Some(ord) = order
        && !matches!(ord, "C" | "K" | "A")
    {
        return Err(strict_refusal_err(
            py,
            "full",
            "creation",
            &format!("order='{ord}' is not supported under strict execution profile"),
        ));
    }
    let dims = parse_usize_shape(shape)?;
    let fill_arr = read_any_as_ufunc_array(py, fill_value, "full")?;
    let target_dt = resolve_optional_dtype(dtype)?.unwrap_or_else(|| fill_arr.dtype());
    let fill_cast = if fill_arr.dtype() == target_dt {
        fill_arr
    } else {
        fill_arr
            .cast_numeric_with_flags(target_dt)
            .map_err(map_ufunc_error)?
            .0
    };
    let broadcasted = fill_cast.broadcast_to(&dims).map_err(|err| {
        PyValueError::new_err(format!("cannot broadcast fill_value to {dims:?}: {err}"))
    })?;
    record_native("full", "creation", "fnp_ufunc::full");
    export_ufunc_array(py, &broadcasted, false)
}

#[cfg(test)]
mod tests {
    use super::{lu_det_and_slogdet, vector_norm_slice};

    #[test]
    fn lu_det_handles_disparate_scales_and_singular_matrices() {
        // Diagonal matrix with 1e10, 1.0, 1e-10 -> exact det = 1.0.
        let a = [1e10, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-10];
        let (det, sign, logabs) = lu_det_and_slogdet(&a, 3);
        assert!((det - 1.0).abs() < 1e-12);
        assert_eq!(sign, 1.0);
        assert!(logabs.abs() < 1e-12);

        // Singular matrix -> det = 0.0, sign = 0.0, logabs = -inf.
        let s = [1.0, 2.0, 2.0, 4.0];
        let (sdet, ssign, slog) = lu_det_and_slogdet(&s, 2);
        assert_eq!(sdet, 0.0);
        assert_eq!(ssign, 0.0);
        assert!(slog.is_infinite() && slog.is_sign_negative());
    }

    #[test]
    fn vector_norm_propagates_nan_and_computes_standard_orders() {
        assert!((vector_norm_slice(&[3.0, 4.0], 2.0) - 5.0).abs() < 1e-12);
        assert!((vector_norm_slice(&[-3.0, 4.0], 1.0) - 7.0).abs() < 1e-12);
        assert_eq!(vector_norm_slice(&[-3.0, 4.0], f64::INFINITY), 4.0);
        assert_eq!(vector_norm_slice(&[-3.0, 4.0], f64::NEG_INFINITY), 3.0);
        assert_eq!(vector_norm_slice(&[0.0, 3.0, 0.0, -1.0], 0.0), 2.0);
        assert!(vector_norm_slice(&[1.0, f64::NAN, 2.0], 2.0).is_nan());
    }
}
