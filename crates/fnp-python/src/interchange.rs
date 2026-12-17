//! Array container & buffer interchange boundary for `fnp_python`.
//!
//! Strictly separates **array interchange** (reading/writing raw buffer bytes,
//! inspecting shape/strides/dtype metadata, allocating uninitialized `ndarray`
//! output containers, boxing Rust-computed scalars, and constructing zero-copy
//! strided views via `__array_interface__` with explicit owner retention) from
//! **computational fallback**.
//!
//! No mathematical or structural algorithm in this module delegates to NumPy;
//! every boundary crossing is metered under `outcome = "interchange"`.

use crate::execution_profile::record_interchange;
use crate::{
    PyDType, PyNdArray, cached_bool_type, cached_dtype_named, cached_float16_type,
    cached_ndarray_type, cached_numpy, cached_numpy_empty, copy_into_fresh_array, map_ufunc_error,
    ndarray_raw,
};
use fnp_dtype::{ArrayStorage, DType, f16};
use fnp_ndarray::{NdLayout, element_count};
use fnp_ufunc::UFuncArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAny, PyDict, PyMemoryView, PyTuple};

/// Cached reference to `numpy.asarray` reserved strictly for container/view
/// interchange (e.g., materializing a zero-copy `ndarray` view from a
/// [`PyStridedViewExport`]'s `__array_interface__`).
fn interchange_asarray(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static INTERCHANGE_ASARRAY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    Ok(INTERCHANGE_ASARRAY
        .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
            Ok(cached_numpy(py)?.getattr(intern!(py, "asarray"))?.unbind())
        })?
        .bind(py))
}

/// Cached reference to `numpy.empty` reserved strictly for allocating uninitialized
/// output containers that Rust kernels immediately populate.
fn interchange_empty_fn(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    cached_numpy_empty(py)
}

/// Ensures interchange handles are primed at module init time before any test
/// monkeypatches computational NumPy attributes.
pub fn prime_interchange_handles(py: Python<'_>) {
    let _ = interchange_asarray(py);
    let _ = interchange_empty_fn(py);
    let _ = cached_ndarray_type(py);
    let _ = cached_bool_type(py);
    let _ = cached_float16_type(py);
    let _ = crate::cached_numpy_generic(py);
    let _ = crate::cached_numpy_linalg_error(py);
    for name in [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    ] {
        let _ = cached_dtype_named(py, name);
    }
}

/// Zero-copy strided view exporter backed by a strong Python reference to the
/// root owning buffer object.
///
/// When wrapped into a `numpy.ndarray` via `__array_interface__`, NumPy sets
/// `view.base = self`, which keeps `self.owner` alive for at least as long as
/// any view (or sub-view) references the backing memory. Deleting the original
/// owner variable and running `gc.collect()` cannot free the buffer while any
/// view survives, and `owner.resize()` is refused by NumPy's refcount check.
#[pyclass(name = "_StridedViewExport", module = "fnp_python")]
pub struct PyStridedViewExport {
    owner: Py<PyAny>,
    alloc_start: usize,
    alloc_end: usize,
    data_ptr: usize,
    shape: Vec<usize>,
    strides: Vec<isize>,
    typestr: String,
    descr: Option<Py<PyAny>>,
    readonly: bool,
}

impl PyStridedViewExport {
    #[must_use]
    pub fn alloc_bounds(&self) -> (usize, usize) {
        (self.alloc_start, self.alloc_end)
    }

    #[must_use]
    pub fn owner_ref(&self, py: Python<'_>) -> Py<PyAny> {
        self.owner.clone_ref(py)
    }
}

#[pymethods]
impl PyStridedViewExport {
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item(intern!(py, "version"), 3)?;
        dict.set_item(intern!(py, "shape"), PyTuple::new(py, &self.shape)?)?;
        dict.set_item(intern!(py, "strides"), PyTuple::new(py, &self.strides)?)?;
        dict.set_item(intern!(py, "typestr"), self.typestr.as_str())?;
        dict.set_item(intern!(py, "data"), (self.data_ptr, self.readonly))?;
        if let Some(descr) = &self.descr {
            dict.set_item(intern!(py, "descr"), descr.bind(py))?;
        }
        Ok(dict)
    }
}

/// Verified metadata and live root-allocation bounds for an existing `numpy.ndarray`.
pub struct CheckedBufferInfo<'py> {
    pub root_owner: Bound<'py, PyAny>,
    pub alloc_start: usize,
    pub alloc_end: usize,
    pub data_ptr: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub itemsize: usize,
    pub typestr: String,
    pub descr: Option<Py<PyAny>>,
    pub writeable: bool,
    pub parsed_dtype: Option<DType>,
    pub native_endian: bool,
}

impl CheckedBufferInfo<'_> {
    /// Builds the corresponding `fnp_ndarray::NdLayout` for stride-calculus operations.
    #[must_use]
    pub fn to_nd_layout(&self) -> NdLayout {
        NdLayout {
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            item_size: self.itemsize,
            writeable: self.writeable,
            has_internal_overlap: false,
        }
    }
}

/// Computes the inclusive-start, exclusive-end byte span `[start, end)` accessed
/// by `(data_ptr, shape, strides, itemsize)` using overflow-checked `i128` math.
///
/// For empty arrays (`shape` contains `0`), returns `(data_ptr, data_ptr)`.
pub fn compute_view_byte_span(
    data_ptr: usize,
    shape: &[usize],
    strides: &[isize],
    itemsize: usize,
) -> PyResult<(usize, usize)> {
    if shape.len() != strides.len() {
        return Err(PyValueError::new_err(format!(
            "shape length ({}) does not match strides length ({})",
            shape.len(),
            strides.len()
        )));
    }
    if itemsize == 0 {
        return Err(PyValueError::new_err("invalid zero itemsize"));
    }
    let count = element_count(shape)
        .map_err(|err| PyValueError::new_err(format!("invalid array shape {shape:?}: {err}")))?;
    if count == 0 {
        return Ok((data_ptr, data_ptr));
    }
    if data_ptr == 0 {
        return Err(PyValueError::new_err(
            "non-empty buffer has null data pointer",
        ));
    }
    let mut min_delta: i128 = 0;
    let mut max_delta: i128 = 0;
    for (&dim, &stride) in shape.iter().zip(strides.iter()) {
        if dim > 1 {
            let span = (dim as i128 - 1)
                .checked_mul(stride as i128)
                .ok_or_else(|| PyValueError::new_err("stride byte offset overflow"))?;
            if span < 0 {
                min_delta = min_delta
                    .checked_add(span)
                    .ok_or_else(|| PyValueError::new_err("stride byte offset overflow"))?;
            } else {
                max_delta = max_delta
                    .checked_add(span)
                    .ok_or_else(|| PyValueError::new_err("stride byte offset overflow"))?;
            }
        }
    }
    let start_i128 = (data_ptr as i128)
        .checked_add(min_delta)
        .ok_or_else(|| PyValueError::new_err("view start address overflow"))?;
    let end_i128 = (data_ptr as i128)
        .checked_add(max_delta)
        .and_then(|v| v.checked_add(itemsize as i128))
        .ok_or_else(|| PyValueError::new_err("view end address overflow"))?;
    if start_i128 < 0 || end_i128 < start_i128 {
        return Err(PyValueError::new_err(
            "strided view produces invalid negative or inverted address range",
        ));
    }
    let start = usize::try_from(start_i128)
        .map_err(|_| PyValueError::new_err("view start address out of usize range"))?;
    let end = usize::try_from(end_i128)
        .map_err(|_| PyValueError::new_err("view end address out of usize range"))?;
    Ok((start, end))
}

/// Validates that every byte accessed by `(data_ptr, shape, strides, itemsize)`
/// falls strictly within the owning allocation `[alloc_start, alloc_end]`.
pub fn validate_strided_view_bounds(
    data_ptr: usize,
    shape: &[usize],
    strides: &[isize],
    itemsize: usize,
    alloc_start: usize,
    alloc_end: usize,
) -> PyResult<(usize, usize)> {
    let (view_start, view_end) = compute_view_byte_span(data_ptr, shape, strides, itemsize)?;
    if shape.contains(&0) {
        return Ok((view_start, view_end));
    }
    if view_start < alloc_start || view_end > alloc_end {
        return Err(PyValueError::new_err(format!(
            "strided view bounds [{view_start:#x}, {view_end:#x}) exceed owning buffer \
             [{alloc_start:#x}, {alloc_end:#x})"
        )));
    }
    Ok((view_start, view_end))
}

/// Parses a NumPy `dtype.str` (e.g. `'<f8'`, `'>f4'`, `'|b1'`, `'<c16'`) into
/// `(Option<DType>, native_endian)`.
pub fn parse_typestr(typestr: &str) -> (Option<DType>, bool) {
    let bytes = typestr.as_bytes();
    let Some((&endian, rest)) = bytes.split_first() else {
        return (None, false);
    };
    let native_endian = match endian {
        b'|' | b'=' => true,
        b'<' => cfg!(target_endian = "little"),
        b'>' => cfg!(target_endian = "big"),
        _ => false,
    };
    let dtype = match rest {
        b"b1" => Some(DType::Bool),
        b"i1" => Some(DType::I8),
        b"i2" => Some(DType::I16),
        b"i4" => Some(DType::I32),
        b"i8" => Some(DType::I64),
        b"u1" => Some(DType::U8),
        b"u2" => Some(DType::U16),
        b"u4" => Some(DType::U32),
        b"u8" => Some(DType::U64),
        b"f2" => Some(DType::F16),
        b"f4" => Some(DType::F32),
        b"f8" => Some(DType::F64),
        b"c8" => Some(DType::Complex64),
        b"c16" => Some(DType::Complex128),
        _ => None,
    };
    (dtype, native_endian)
}

/// Returns the NumPy `dtype` name string corresponding to a core [`DType`].
#[must_use]
pub const fn numpy_dtype_name(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::Bool => Some("bool"),
        DType::I8 => Some("int8"),
        DType::I16 => Some("int16"),
        DType::I32 => Some("int32"),
        DType::I64 => Some("int64"),
        DType::U8 => Some("uint8"),
        DType::U16 => Some("uint16"),
        DType::U32 => Some("uint32"),
        DType::U64 => Some("uint64"),
        DType::F16 => Some("float16"),
        DType::F32 => Some("float32"),
        DType::F64 => Some("float64"),
        DType::Complex64 => Some("complex64"),
        DType::Complex128 => Some("complex128"),
        _ => None,
    }
}

/// Resolves the true root owner object and live byte allocation `[alloc_start, alloc_end]`
/// by walking `obj.base` through intermediate views (including `PyStridedViewExport`).
fn resolve_root_owner_and_bounds<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyAny>,
    self_span: (usize, usize),
) -> PyResult<(Bound<'py, PyAny>, usize, usize)> {
    let ndarray_ty = cached_ndarray_type(py)?;
    let mut current = arr.clone();
    let mut best_start = self_span.0;
    let mut best_end = self_span.1;

    for _ in 0..64 {
        if let Ok(export_ref) = current.cast::<PyStridedViewExport>() {
            let borrowed = export_ref.borrow();
            let (s, e) = borrowed.alloc_bounds();
            let owner = borrowed.owner_ref(py).into_bound(py);
            return Ok((owner, s, e));
        }
        let Ok(base) = current.getattr(intern!(py, "base")) else {
            break;
        };
        if base.is_none() {
            // `current` owns its own allocation.
            if current.is_exact_instance(ndarray_ty)
                && let Some(raw) = ndarray_raw(py, &current)
                && let Ok(itemsize) = current
                    .getattr(intern!(py, "dtype"))
                    .and_then(|d| d.getattr(intern!(py, "itemsize")))
                    .and_then(|s| s.extract::<usize>())
            {
                let shape: Option<Vec<usize>> =
                    raw.shape.iter().map(|&d| usize::try_from(d).ok()).collect();
                if let Some(shape) = shape
                    && let Ok((s, e)) =
                        compute_view_byte_span(raw.data as usize, &shape, raw.strides, itemsize)
                {
                    best_start = s;
                    best_end = e;
                }
            }
            return Ok((current, best_start, best_end));
        }
        if let Ok(export_ref) = base.cast::<PyStridedViewExport>() {
            let borrowed = export_ref.borrow();
            let (s, e) = borrowed.alloc_bounds();
            let owner = borrowed.owner_ref(py).into_bound(py);
            return Ok((owner, s, e));
        }
        if base.is_exact_instance(ndarray_ty) {
            current = base;
            continue;
        }
        // Check if `base` is a PEP 3118 exporter (bytes, bytearray, memoryview, PyNdArray, mmap).
        if let Ok(mv) = PyMemoryView::from(&base)
            && let Ok(nbytes) = mv
                .getattr(intern!(py, "nbytes"))
                .and_then(|v| v.extract::<usize>())
            && let Ok(buf) = pyo3::buffer::PyBuffer::<u8>::get(&base)
        {
            let ptr = buf.buf_ptr() as usize;
            if let Some(end) = ptr.checked_add(nbytes) {
                return Ok((base, ptr, end));
            }
        }
        // Unknown base object: retain `base` (keeping it alive) with conservative self bounds.
        return Ok((base, best_start, best_end));
    }

    Ok((current, best_start, best_end))
}

/// Inspects an exact `numpy.ndarray`, returning its raw pointer, shape, strides,
/// dtype metadata, writeable flag, root owning object, and verified allocation bounds.
pub fn inspect_ndarray_buffer<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Option<CheckedBufferInfo<'py>>> {
    let Some(raw) = ndarray_raw(py, obj) else {
        return Ok(None);
    };
    let shape: Vec<usize> = raw
        .shape
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| PyValueError::new_err(format!("negative array dimension {d}")))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let strides: Vec<isize> = raw.strides.to_vec();
    let dtype_obj = obj.getattr(intern!(py, "dtype"))?;
    let itemsize: usize = dtype_obj.getattr(intern!(py, "itemsize"))?.extract()?;
    let typestr: String = dtype_obj.getattr(intern!(py, "str"))?.extract()?;
    let (parsed_dtype, native_endian) = parse_typestr(&typestr);

    let descr = if !dtype_obj.getattr(intern!(py, "names"))?.is_none() {
        let iface = obj.getattr(intern!(py, "__array_interface__"))?;
        iface
            .get_item(intern!(py, "descr"))
            .ok()
            .map(|v| v.unbind())
    } else {
        None
    };

    let data_ptr = raw.data as usize;
    let self_span = compute_view_byte_span(data_ptr, &shape, &strides, itemsize)?;
    let (root_owner, alloc_start, alloc_end) = resolve_root_owner_and_bounds(py, obj, self_span)?;

    Ok(Some(CheckedBufferInfo {
        root_owner,
        alloc_start,
        alloc_end,
        data_ptr,
        shape,
        strides,
        itemsize,
        typestr,
        descr,
        writeable: raw.writeable,
        parsed_dtype,
        native_endian,
    }))
}

/// Constructs a zero-copy `numpy.ndarray` view over `info`'s backing memory with
/// Rust-validated `(new_data_ptr, new_shape, new_strides)` and read-only monotonicity.
///
/// Never upgrades a read-only source to writeable. Always validates that every byte
/// reachable by `(new_data_ptr, new_shape, new_strides, info.itemsize)` lies inside
/// `[info.alloc_start, info.alloc_end]`.
pub fn build_zero_copy_view<'py>(
    py: Python<'py>,
    info: &CheckedBufferInfo<'py>,
    new_data_ptr: usize,
    new_shape: Vec<usize>,
    new_strides: Vec<isize>,
    requested_writeable: bool,
) -> PyResult<Bound<'py, PyAny>> {
    validate_strided_view_bounds(
        new_data_ptr,
        &new_shape,
        &new_strides,
        info.itemsize,
        info.alloc_start,
        info.alloc_end,
    )?;
    let effective_writeable = requested_writeable && info.writeable;
    let export = Py::new(
        py,
        PyStridedViewExport {
            owner: info.root_owner.clone().unbind(),
            alloc_start: info.alloc_start,
            alloc_end: info.alloc_end,
            data_ptr: new_data_ptr,
            shape: new_shape,
            strides: new_strides,
            typestr: info.typestr.clone(),
            descr: info.descr.as_ref().map(|d| d.clone_ref(py)),
            readonly: !effective_writeable,
        },
    )?;
    record_interchange(
        "view_export",
        "zero-copy strided view via __array_interface__",
    );
    interchange_asarray(py)?.call1((export,))
}

/// Converts any Python array-like input into an exact `numpy.ndarray` via pure
/// container interchange (for view operations like `broadcast_to` or `flip` called
/// on Python lists or scalars).
pub fn ensure_ndarray_container<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let ndarray_ty = cached_ndarray_type(py)?;
    if obj.is_exact_instance(ndarray_ty) {
        return Ok(obj.clone());
    }
    record_interchange("array_import", "container coercion via asarray");
    interchange_asarray(py)?.call1((obj,))
}

/// Allocates an uninitialized C-contiguous `numpy.ndarray` container of `(shape, dtype)`.
pub fn alloc_empty_container<'py>(
    py: Python<'py>,
    shape: &[usize],
    dtype: DType,
) -> PyResult<Bound<'py, PyAny>> {
    let dtype_name = numpy_dtype_name(dtype).ok_or_else(|| {
        PyTypeError::new_err(format!("unsupported interchange dtype {}", dtype.name()))
    })?;
    let dtype_obj = cached_dtype_named(py, dtype_name)?;
    record_interchange("buffer_alloc", dtype_name);
    let empty_fn = interchange_empty_fn(py)?;
    if let [only] = shape {
        empty_fn.call1((*only, dtype_obj))
    } else {
        empty_fn.call1((PyTuple::new(py, shape)?, dtype_obj))
    }
}

/// Visits every logical C-order index of `shape` and invokes `visit(byte_ptr)` with
/// the validated raw byte address inside `[alloc_start, alloc_end]`.
fn visit_strided_addresses(
    data_ptr: usize,
    shape: &[usize],
    strides: &[isize],
    itemsize: usize,
    alloc_start: usize,
    alloc_end: usize,
    mut visit: impl FnMut(*const u8),
) -> PyResult<()> {
    validate_strided_view_bounds(data_ptr, shape, strides, itemsize, alloc_start, alloc_end)?;
    let total = element_count(shape).map_err(|err| PyValueError::new_err(err.to_string()))?;
    if total == 0 {
        return Ok(());
    }
    if shape.is_empty() {
        visit(data_ptr as *const u8);
        return Ok(());
    }

    let ndim = shape.len();
    let mut coords = vec![0usize; ndim];
    let mut byte_offset: isize = 0;

    for _ in 0..total {
        let addr = (data_ptr as isize)
            .checked_add(byte_offset)
            .ok_or_else(|| PyValueError::new_err("strided element address overflow"))?
            as usize;
        debug_assert!(addr >= alloc_start && addr + itemsize <= alloc_end);
        visit(addr as *const u8);

        for axis in (0..ndim).rev() {
            coords[axis] += 1;
            byte_offset += strides[axis];
            if coords[axis] < shape[axis] {
                break;
            }
            byte_offset -= (shape[axis] as isize) * strides[axis];
            coords[axis] = 0;
        }
    }
    Ok(())
}

/// Reads an exact `numpy.ndarray` of ANY strided layout (including negative strides,
/// non-contiguous views, 0-stride broadcast views, 0-d arrays, empty arrays, read-only
/// arrays, and byte-swapped dtypes) directly into a Rust [`UFuncArray`] with ZERO
/// computational NumPy calls.
pub fn read_ndarray_strided(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    context: &str,
) -> PyResult<Option<UFuncArray>> {
    let Some(info) = inspect_ndarray_buffer(py, obj)? else {
        return Ok(None);
    };
    let Some(dtype) = info.parsed_dtype else {
        return Ok(None);
    };
    let count = element_count(&info.shape)
        .map_err(|err| PyValueError::new_err(format!("{context}: {err}")))?;
    record_interchange("array_import", "strided ndarray buffer read");

    macro_rules! read_prim {
        ($ty:ty, $variant:ident, $size:literal) => {{
            let mut out = Vec::with_capacity(count);
            visit_strided_addresses(
                info.data_ptr,
                &info.shape,
                &info.strides,
                $size,
                info.alloc_start,
                info.alloc_end,
                |ptr| {
                    let mut raw = [0u8; $size];
                    // SAFETY: `visit_strided_addresses` validated that `[ptr, ptr + $size)` lies
                    // strictly inside `[info.alloc_start, info.alloc_end]` of the live borrowed
                    // `ndarray` while the GIL is held; `raw` is a distinct stack buffer.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, raw.as_mut_ptr(), $size);
                    }
                    if !info.native_endian {
                        raw.reverse();
                    }
                    out.push(<$ty>::from_ne_bytes(raw));
                },
            )?;
            ArrayStorage::$variant(out)
        }};
    }

    let storage = match dtype {
        DType::Bool => {
            let mut out = Vec::with_capacity(count);
            visit_strided_addresses(
                info.data_ptr,
                &info.shape,
                &info.strides,
                1,
                info.alloc_start,
                info.alloc_end,
                |ptr| {
                    // SAFETY: `ptr` is verified within the live borrowed buffer under the GIL.
                    let byte = unsafe { *ptr };
                    out.push(byte != 0);
                },
            )?;
            ArrayStorage::Bool(out)
        }
        DType::I8 => read_prim!(i8, I8, 1),
        DType::I16 => read_prim!(i16, I16, 2),
        DType::I32 => read_prim!(i32, I32, 4),
        DType::I64 => read_prim!(i64, I64, 8),
        DType::U8 => read_prim!(u8, U8, 1),
        DType::U16 => read_prim!(u16, U16, 2),
        DType::U32 => read_prim!(u32, U32, 4),
        DType::U64 => read_prim!(u64, U64, 8),
        DType::F16 => {
            let mut out = Vec::with_capacity(count);
            visit_strided_addresses(
                info.data_ptr,
                &info.shape,
                &info.strides,
                2,
                info.alloc_start,
                info.alloc_end,
                |ptr| {
                    let mut raw = [0u8; 2];
                    // SAFETY: `[ptr, ptr + 2)` is verified within the live borrowed buffer under the GIL.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, raw.as_mut_ptr(), 2);
                    }
                    if !info.native_endian {
                        raw.reverse();
                    }
                    out.push(f16::from_bits(u16::from_ne_bytes(raw)));
                },
            )?;
            ArrayStorage::F16(out)
        }
        DType::F32 => read_prim!(f32, F32, 4),
        DType::F64 => read_prim!(f64, F64, 8),
        DType::Complex64 => {
            let mut out = Vec::with_capacity(count);
            visit_strided_addresses(
                info.data_ptr,
                &info.shape,
                &info.strides,
                8,
                info.alloc_start,
                info.alloc_end,
                |ptr| {
                    let mut re = [0u8; 4];
                    let mut im = [0u8; 4];
                    // SAFETY: `[ptr, ptr + 8)` is verified within the live borrowed buffer under the GIL.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, re.as_mut_ptr(), 4);
                        std::ptr::copy_nonoverlapping(ptr.add(4), im.as_mut_ptr(), 4);
                    }
                    if !info.native_endian {
                        re.reverse();
                        im.reverse();
                    }
                    out.push((f32::from_ne_bytes(re), f32::from_ne_bytes(im)));
                },
            )?;
            ArrayStorage::Complex64(out)
        }
        DType::Complex128 => {
            let mut out = Vec::with_capacity(count);
            visit_strided_addresses(
                info.data_ptr,
                &info.shape,
                &info.strides,
                16,
                info.alloc_start,
                info.alloc_end,
                |ptr| {
                    let mut re = [0u8; 8];
                    let mut im = [0u8; 8];
                    // SAFETY: `[ptr, ptr + 16)` is verified within the live borrowed buffer under the GIL.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, re.as_mut_ptr(), 8);
                        std::ptr::copy_nonoverlapping(ptr.add(8), im.as_mut_ptr(), 8);
                    }
                    if !info.native_endian {
                        re.reverse();
                        im.reverse();
                    }
                    out.push((f64::from_ne_bytes(re), f64::from_ne_bytes(im)));
                },
            )?;
            ArrayStorage::Complex128(out)
        }
        _ => return Ok(None),
    };

    UFuncArray::from_storage(info.shape, storage)
        .map(Some)
        .map_err(map_ufunc_error)
}

/// Reads any supported array-like input (`numpy.ndarray`, `PyNdArray`, Python scalar,
/// NumPy scalar, or nested Python list/tuple) into a Rust [`UFuncArray`] without
/// calling computational NumPy routines.
pub fn read_any_as_ufunc_array(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    context: &str,
) -> PyResult<UFuncArray> {
    if let Ok(py_arr) = obj.extract::<PyNdArray>() {
        record_interchange("array_import", "PyNdArray import");
        return Ok(py_arr.into_inner_ufunc_array());
    }
    if let Some(arr) = read_ndarray_strided(py, obj, context)? {
        return Ok(arr);
    }
    record_interchange("array_import", "python sequence/scalar import");
    PyNdArray::coerce_any_to_ufunc_array_pub(py, obj, None, None)
}

/// Returns the logical shape of a [`UFuncArray`] (stripping the trailing 2-element
/// component axis that `UFuncArray` uses internally for complex storage).
#[must_use]
pub fn logical_shape(array: &UFuncArray) -> &[usize] {
    let shape = array.shape();
    if array.dtype().is_complex() && !shape.is_empty() {
        &shape[..shape.len() - 1]
    } else {
        shape
    }
}

/// Boxes element 0 of a 0-d [`UFuncArray`] into its exact NumPy scalar object.
pub fn export_scalar_from_storage(py: Python<'_>, storage: &ArrayStorage) -> PyResult<Py<PyAny>> {
    let numpy = cached_numpy(py)?;
    record_interchange("scalar_export", storage.dtype().name());
    let scalar = match storage {
        ArrayStorage::Bool(v) => numpy.getattr(intern!(py, "bool_"))?.call1((v[0],))?,
        ArrayStorage::I8(v) => numpy.getattr(intern!(py, "int8"))?.call1((v[0],))?,
        ArrayStorage::I16(v) => numpy.getattr(intern!(py, "int16"))?.call1((v[0],))?,
        ArrayStorage::I32(v) => numpy.getattr(intern!(py, "int32"))?.call1((v[0],))?,
        ArrayStorage::I64(v) => numpy.getattr(intern!(py, "int64"))?.call1((v[0],))?,
        ArrayStorage::U8(v) => numpy.getattr(intern!(py, "uint8"))?.call1((v[0],))?,
        ArrayStorage::U16(v) => numpy.getattr(intern!(py, "uint16"))?.call1((v[0],))?,
        ArrayStorage::U32(v) => numpy.getattr(intern!(py, "uint32"))?.call1((v[0],))?,
        ArrayStorage::U64(v) => numpy.getattr(intern!(py, "uint64"))?.call1((v[0],))?,
        ArrayStorage::F16(v) => numpy
            .getattr(intern!(py, "float16"))?
            .call1((v[0].to_f32(),))?,
        ArrayStorage::F32(v) => numpy.getattr(intern!(py, "float32"))?.call1((v[0],))?,
        ArrayStorage::F64(v) => numpy.getattr(intern!(py, "float64"))?.call1((v[0],))?,
        ArrayStorage::Complex64(v) => numpy.getattr(intern!(py, "complex64"))?.call1((
            pyo3::types::PyComplex::from_doubles(py, f64::from(v[0].0), f64::from(v[0].1)),
        ))?,
        ArrayStorage::Complex128(v) => numpy
            .getattr(intern!(py, "complex128"))?
            .call1((pyo3::types::PyComplex::from_doubles(py, v[0].0, v[0].1),))?,
        other => {
            return Err(PyTypeError::new_err(format!(
                "cannot export scalar of dtype {}",
                other.dtype().name()
            )));
        }
    };
    Ok(scalar.unbind())
}

/// Exports a Rust-computed [`UFuncArray`] into a freshly allocated `numpy.ndarray`
/// (or a NumPy scalar when `scalar_if_0d` is true and the logical shape is `()`).
pub fn export_ufunc_array(
    py: Python<'_>,
    array: &UFuncArray,
    scalar_if_0d: bool,
) -> PyResult<Py<PyAny>> {
    let shape = logical_shape(array);
    let storage = array.to_storage().map_err(map_ufunc_error)?;
    if scalar_if_0d && shape.is_empty() && storage.len() == 1 {
        return export_scalar_from_storage(py, &storage);
    }
    export_storage_as_ndarray(py, shape, storage)
}

/// Copies a Rust [`ArrayStorage`] into a freshly allocated `numpy.ndarray` container.
pub fn export_storage_as_ndarray(
    py: Python<'_>,
    shape: &[usize],
    storage: ArrayStorage,
) -> PyResult<Py<PyAny>> {
    record_interchange("array_export", storage.dtype().name());
    let flat_len = storage.len();
    macro_rules! copy_typed {
        ($values:expr, $dtype:expr) => {{
            if shape.is_empty() {
                let mut flat = alloc_empty_container(py, &[flat_len], $dtype)?;
                copy_into_fresh_array(py, &mut flat, &[flat_len], &$values)?;
                return Ok(flat
                    .call_method1(intern!(py, "reshape"), (PyTuple::empty(py),))?
                    .unbind());
            }
            let mut arr = alloc_empty_container(py, shape, $dtype)?;
            copy_into_fresh_array(py, &mut arr, shape, &$values)?;
            Ok(arr.unbind())
        }};
    }

    match storage {
        ArrayStorage::I8(v) => copy_typed!(v, DType::I8),
        ArrayStorage::I16(v) => copy_typed!(v, DType::I16),
        ArrayStorage::I32(v) => copy_typed!(v, DType::I32),
        ArrayStorage::I64(v) => copy_typed!(v, DType::I64),
        ArrayStorage::U8(v) => copy_typed!(v, DType::U8),
        ArrayStorage::U16(v) => copy_typed!(v, DType::U16),
        ArrayStorage::U32(v) => copy_typed!(v, DType::U32),
        ArrayStorage::U64(v) => copy_typed!(v, DType::U64),
        ArrayStorage::F32(v) => copy_typed!(v, DType::F32),
        ArrayStorage::F64(v) => copy_typed!(v, DType::F64),
        ArrayStorage::Bool(v) => {
            let bytes: Vec<u8> = v.into_iter().map(u8::from).collect();
            let u8_arr = if shape.is_empty() {
                let mut flat = alloc_empty_container(py, &[flat_len], DType::U8)?;
                copy_into_fresh_array(py, &mut flat, &[flat_len], &bytes)?;
                flat.call_method1(intern!(py, "reshape"), (PyTuple::empty(py),))?
            } else {
                let mut arr = alloc_empty_container(py, shape, DType::U8)?;
                copy_into_fresh_array(py, &mut arr, shape, &bytes)?;
                arr
            };
            let bool_ty = cached_bool_type(py)?;
            Ok(u8_arr
                .call_method1(intern!(py, "view"), (bool_ty,))?
                .unbind())
        }
        ArrayStorage::F16(v) => {
            let bits: Vec<u16> = v.into_iter().map(f16::to_bits).collect();
            let u16_arr = if shape.is_empty() {
                let mut flat = alloc_empty_container(py, &[flat_len], DType::U16)?;
                copy_into_fresh_array(py, &mut flat, &[flat_len], &bits)?;
                flat.call_method1(intern!(py, "reshape"), (PyTuple::empty(py),))?
            } else {
                let mut arr = alloc_empty_container(py, shape, DType::U16)?;
                copy_into_fresh_array(py, &mut arr, shape, &bits)?;
                arr
            };
            let f16_ty = cached_float16_type(py)?;
            Ok(u16_arr
                .call_method1(intern!(py, "view"), (f16_ty,))?
                .unbind())
        }
        ArrayStorage::Complex64(v) => {
            let mut raw = Vec::with_capacity(v.len() * 8);
            for (re, im) in v {
                raw.extend_from_slice(&re.to_ne_bytes());
                raw.extend_from_slice(&im.to_ne_bytes());
            }
            write_raw_bytes_into_new_container(py, shape, DType::Complex64, &raw)
        }
        ArrayStorage::Complex128(v) => {
            let mut raw = Vec::with_capacity(v.len() * 16);
            for (re, im) in v {
                raw.extend_from_slice(&re.to_ne_bytes());
                raw.extend_from_slice(&im.to_ne_bytes());
            }
            write_raw_bytes_into_new_container(py, shape, DType::Complex128, &raw)
        }
        other => Err(PyTypeError::new_err(format!(
            "cannot export dtype {} to NumPy container",
            other.dtype().name()
        ))),
    }
}

fn write_raw_bytes_into_new_container(
    py: Python<'_>,
    shape: &[usize],
    dtype: DType,
    raw: &[u8],
) -> PyResult<Py<PyAny>> {
    let arr = alloc_empty_container(py, shape, dtype)?;
    let Some(info) = inspect_ndarray_buffer(py, &arr)? else {
        return Err(PyValueError::new_err(
            "allocated container inspection failed",
        ));
    };
    if !raw.is_empty() {
        validate_strided_view_bounds(
            info.data_ptr,
            &info.shape,
            &info.strides,
            info.itemsize,
            info.alloc_start,
            info.alloc_end,
        )?;
        if raw.len() != info.alloc_end.saturating_sub(info.alloc_start) {
            return Err(PyValueError::new_err("container byte size mismatch"));
        }
        // SAFETY: `arr` is a freshly allocated, uniquely owned C-contiguous `ndarray`
        // whose verified byte span equals `raw.len()`, and `raw` is a distinct Rust slice.
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), info.data_ptr as *mut u8, raw.len());
        }
    }
    Ok(arr.unbind())
}

/// Validates and writes a Rust-computed [`UFuncArray`] into a caller-supplied `out=`
/// `ndarray`, enforcing read-only rejection, casting rules, shape compatibility, and
/// overlap-safe strided writes (including negative strides and shifted overlapping views).
pub fn write_ufunc_array_to_out(
    py: Python<'_>,
    result: &UFuncArray,
    out_obj: &Bound<'_, PyAny>,
    casting: &str,
    op_name: &str,
) -> PyResult<Py<PyAny>> {
    let target = match out_obj.cast::<PyTuple>() {
        Ok(tuple) if tuple.len() == 1 => tuple.get_item(0)?,
        Ok(_) => {
            return Err(PyValueError::new_err(format!(
                "{op_name}: The 'out' tuple must have exactly one entry per ufunc output"
            )));
        }
        Err(_) => out_obj.clone(),
    };

    let Some(info) = inspect_ndarray_buffer(py, &target)? else {
        return Err(PyTypeError::new_err(format!(
            "{op_name}: return arrays must be of ArrayType"
        )));
    };
    if !info.writeable {
        return Err(PyValueError::new_err("output array is read-only"));
    }
    let Some(out_dtype) = info.parsed_dtype else {
        return Err(PyTypeError::new_err(format!(
            "{op_name}: unsupported output dtype '{}'",
            info.typestr
        )));
    };
    if !fnp_dtype::can_cast(result.dtype(), out_dtype, casting) {
        return Err(PyTypeError::new_err(format!(
            "Cannot cast ufunc '{op_name}' output from dtype('{}') to dtype('{}') with casting rule '{casting}'",
            PyDType::canonical_name(result.dtype()),
            PyDType::canonical_name(out_dtype),
        )));
    }

    let res_shape = logical_shape(result);
    if res_shape != info.shape.as_slice() {
        // Check NumPy's `out=` broadcast rule: result can broadcast into `out.shape`
        // only when `info.shape.len() >= res_shape.len()` and every trailing axis matches
        // or is 1 in `res_shape`.
        let can_bcast = info.shape.len() >= res_shape.len()
            && res_shape
                .iter()
                .rev()
                .zip(info.shape.iter().rev())
                .all(|(&r, &o)| r == o || r == 1);
        if !can_bcast {
            return Err(PyValueError::new_err(format!(
                "non-broadcastable output operand with shape {:?} doesn't match the broadcast shape {:?}",
                info.shape, res_shape
            )));
        }
    }

    let broadcasted = if res_shape == info.shape.as_slice() {
        result.clone()
    } else {
        result.broadcast_to(&info.shape).map_err(map_ufunc_error)?
    };
    let converted = if broadcasted.dtype() == out_dtype {
        broadcasted
    } else {
        let (casted, _flags) = broadcasted
            .cast_numeric_with_flags(out_dtype)
            .map_err(map_ufunc_error)?;
        casted
    };
    let storage = converted.to_storage().map_err(map_ufunc_error)?;
    let bytes = storage_to_packed_bytes(&storage, info.native_endian)?;
    let itemsize = info.itemsize;

    record_interchange("out_write", "strided staged write into caller out buffer");

    // Because `bytes` is already completely computed and owned in Rust memory,
    // writing element-by-element to validated raw addresses handles arbitrary
    // overlap between `out` and input operands (e.g. `out=a[1:]` with `x1=a[:-1]`,
    // `out=a[::-1]`, or self-overlapping writeable strided views) without creating
    // aliased Rust `&mut` slices or corrupting unread input lanes.
    let mut elem_index = 0usize;
    visit_strided_addresses(
        info.data_ptr,
        &info.shape,
        &info.strides,
        itemsize,
        info.alloc_start,
        info.alloc_end,
        |ptr| {
            let src = &bytes[elem_index * itemsize..(elem_index + 1) * itemsize];
            // SAFETY: `info.writeable` was verified true, `visit_strided_addresses`
            // verified `[ptr, ptr + itemsize)` lies inside `[info.alloc_start, info.alloc_end]`,
            // `src` is a distinct Rust `Vec<u8>`, and the GIL is held.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.cast_mut(), itemsize);
            }
            elem_index += 1;
        },
    )?;

    Ok(target.unbind())
}

fn storage_to_packed_bytes(storage: &ArrayStorage, native_endian: bool) -> PyResult<Vec<u8>> {
    macro_rules! pack_prim {
        ($slice:expr, $size:literal) => {{
            let mut out = Vec::with_capacity($slice.len() * $size);
            for &v in $slice {
                let mut raw = v.to_ne_bytes();
                if !native_endian {
                    raw.reverse();
                }
                out.extend_from_slice(&raw);
            }
            Ok(out)
        }};
    }
    match storage {
        ArrayStorage::Bool(v) => Ok(v.iter().map(|&b| u8::from(b)).collect()),
        ArrayStorage::I8(v) => pack_prim!(v, 1),
        ArrayStorage::I16(v) => pack_prim!(v, 2),
        ArrayStorage::I32(v) => pack_prim!(v, 4),
        ArrayStorage::I64(v) => pack_prim!(v, 8),
        ArrayStorage::U8(v) => Ok(v.clone()),
        ArrayStorage::U16(v) => pack_prim!(v, 2),
        ArrayStorage::U32(v) => pack_prim!(v, 4),
        ArrayStorage::U64(v) => pack_prim!(v, 8),
        ArrayStorage::F16(v) => {
            let mut out = Vec::with_capacity(v.len() * 2);
            for &val in v {
                let mut raw = val.to_bits().to_ne_bytes();
                if !native_endian {
                    raw.reverse();
                }
                out.extend_from_slice(&raw);
            }
            Ok(out)
        }
        ArrayStorage::F32(v) => pack_prim!(v, 4),
        ArrayStorage::F64(v) => pack_prim!(v, 8),
        ArrayStorage::Complex64(v) => {
            let mut out = Vec::with_capacity(v.len() * 8);
            for &(re, im) in v {
                let mut rb = re.to_ne_bytes();
                let mut ib = im.to_ne_bytes();
                if !native_endian {
                    rb.reverse();
                    ib.reverse();
                }
                out.extend_from_slice(&rb);
                out.extend_from_slice(&ib);
            }
            Ok(out)
        }
        ArrayStorage::Complex128(v) => {
            let mut out = Vec::with_capacity(v.len() * 16);
            for &(re, im) in v {
                let mut rb = re.to_ne_bytes();
                let mut ib = im.to_ne_bytes();
                if !native_endian {
                    rb.reverse();
                    ib.reverse();
                }
                out.extend_from_slice(&rb);
                out.extend_from_slice(&ib);
            }
            Ok(out)
        }
        other => Err(PyTypeError::new_err(format!(
            "unsupported output storage dtype {}",
            other.dtype().name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_view_byte_span, parse_typestr, validate_strided_view_bounds};
    use fnp_dtype::DType;

    #[test]
    fn negative_stride_bounds_check_accepts_valid_and_rejects_oob() {
        // 8 float64 elements at [0x1000, 0x1040).
        let alloc_start = 0x1000usize;
        let alloc_end = 0x1040usize;
        // Reversed view starts at element 7 (0x1038) with stride -8.
        let rev_ptr = alloc_start + 7 * 8;
        let (s, e) = validate_strided_view_bounds(rev_ptr, &[8], &[-8], 8, alloc_start, alloc_end)
            .expect("valid reversed view must pass bounds check");
        assert_eq!((s, e), (alloc_start, alloc_end));

        // Asking for 9 elements steps to 0x0ff8 -> out of bounds!
        assert!(
            validate_strided_view_bounds(rev_ptr, &[9], &[-8], 8, alloc_start, alloc_end).is_err()
        );
        // Asking for forward overrun -> out of bounds!
        assert!(
            validate_strided_view_bounds(alloc_start, &[9], &[8], 8, alloc_start, alloc_end)
                .is_err()
        );
    }

    #[test]
    fn empty_and_zero_stride_views_compute_exact_bounds() {
        let alloc_start = 0x2000usize;
        let alloc_end = 0x2018usize; // 3 f64s
        let (s, e) =
            validate_strided_view_bounds(alloc_start, &[4, 3], &[0, 8], 8, alloc_start, alloc_end)
                .expect("broadcast zero-stride view must pass");
        assert_eq!((s, e), (alloc_start, alloc_end));

        let (es, ee) =
            compute_view_byte_span(alloc_start, &[0, 3], &[24, 8], 8).expect("empty view valid");
        assert_eq!((es, ee), (alloc_start, alloc_start));
    }

    #[test]
    fn parse_typestr_recognizes_core_dtypes() {
        assert_eq!(parse_typestr("<f8").0, Some(DType::F64));
        assert_eq!(parse_typestr("<f4").0, Some(DType::F32));
        assert_eq!(parse_typestr("<f2").0, Some(DType::F16));
        assert_eq!(parse_typestr("<i8").0, Some(DType::I64));
        assert_eq!(parse_typestr("|b1").0, Some(DType::Bool));
        assert_eq!(parse_typestr("<c16").0, Some(DType::Complex128));
    }
}
