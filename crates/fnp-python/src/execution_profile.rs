//! Execution profile control and structured execution telemetry for `fnp_python`.
//!
//! Separates:
//! - **Native execution** (`outcome = "native"`): numerical or structural computation
//!   executed in Rust (`fnp-*` / native `fnp-python` kernels).
//! - **Computational delegation** (`outcome = "delegated"`): numerical or structural
//!   computation delegated to installed NumPy (allowed and metered in `"compat"` mode;
//!   forbidden in `"strict"` mode).
//! - **Array interchange** (`outcome = "interchange"`): container/buffer boundary work
//!   only (reading buffer metadata/strides/bytes, allocating an uninitialized `ndarray`
//!   container for Rust-computed output, wrapping a Rust-computed zero-copy strided view
//!   via `__array_interface__`, or boxing a Rust-computed scalar). Interchange never
//!   performs mathematical computation.
//! - **Explicit refusal** (`outcome = "unsupported"`): operations or argument/dtype
//!   combinations refused under `"strict"` mode with [`UnsupportedOperationError`].

use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyModule, PyTuple};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pyo3::create_exception!(
    fnp_python,
    UnsupportedOperationError,
    PyNotImplementedError,
    "Raised under the strict execution profile when an operation has no independent native implementation."
);

/// Active execution profile controlling whether computational NumPy fallback is allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExecutionProfile {
    /// Observable compatibility mode: native Rust kernels run where eligible;
    /// computational fallback to installed NumPy is allowed and explicitly metered.
    Compat = 0,
    /// Strict independent execution profile: disables performance-based NumPy delegation
    /// shortcuts, executes native Rust kernels across the supported subset, separates
    /// container interchange from computation, and explicitly refuses unavailable
    /// operations with [`UnsupportedOperationError`].
    Strict = 1,
}

impl ExecutionProfile {
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "compat" => Some(Self::Compat),
            "strict" => Some(Self::Strict),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compat => "compat",
            Self::Strict => "strict",
        }
    }
}

/// Classification of every metered execution or interchange event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionOutcome {
    Native,
    Delegated,
    Interchange,
    Unsupported,
}

impl ExecutionOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Delegated => "delegated",
            Self::Interchange => "interchange",
            Self::Unsupported => "unsupported",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OutcomeCounts {
    pub native: u64,
    pub delegated: u64,
    pub interchange: u64,
    pub unsupported: u64,
}

impl OutcomeCounts {
    fn bump(&mut self, outcome: ExecutionOutcome) {
        match outcome {
            ExecutionOutcome::Native => self.native += 1,
            ExecutionOutcome::Delegated => self.delegated += 1,
            ExecutionOutcome::Interchange => self.interchange += 1,
            ExecutionOutcome::Unsupported => self.unsupported += 1,
        }
    }

    fn to_py_dict<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item(intern!(py, "native"), self.native)?;
        dict.set_item(intern!(py, "delegated"), self.delegated)?;
        dict.set_item(intern!(py, "interchange"), self.interchange)?;
        dict.set_item(intern!(py, "unsupported"), self.unsupported)?;
        Ok(dict)
    }
}

#[derive(Debug, Clone)]
struct OperationCounts {
    category: &'static str,
    counts: OutcomeCounts,
}

#[derive(Debug, Clone)]
struct ExecutionTraceEvent {
    operation: String,
    category: &'static str,
    outcome: ExecutionOutcome,
    profile: ExecutionProfile,
    detail: String,
}

/// Maximum number of individual trace events retained in memory; cumulative counts
/// (`counts`, `by_category`, `by_operation`) are never evicted.
const TRACE_EVENT_CAPACITY: usize = 8192;

#[derive(Debug, Default)]
struct ExecutionTraceState {
    events: Vec<ExecutionTraceEvent>,
    by_category: BTreeMap<&'static str, OutcomeCounts>,
    by_operation: BTreeMap<String, OperationCounts>,
    dropped_events: u64,
}

impl ExecutionTraceState {
    fn record(
        &mut self,
        operation: &str,
        category: &'static str,
        outcome: ExecutionOutcome,
        profile: ExecutionProfile,
        detail: &str,
    ) {
        self.by_category.entry(category).or_default().bump(outcome);
        self.by_operation
            .entry(operation.to_owned())
            .or_insert_with(|| OperationCounts {
                category,
                counts: OutcomeCounts::default(),
            })
            .counts
            .bump(outcome);

        if self.events.len() >= TRACE_EVENT_CAPACITY {
            let evict = (TRACE_EVENT_CAPACITY / 2).max(1);
            self.events.drain(..evict);
            self.dropped_events += evict as u64;
        }
        self.events.push(ExecutionTraceEvent {
            operation: operation.to_owned(),
            category,
            outcome,
            profile,
            detail: detail.to_owned(),
        });
    }

    fn clear(&mut self) {
        self.events.clear();
        self.by_category.clear();
        self.by_operation.clear();
        self.dropped_events = 0;
    }
}

static EXECUTION_PROFILE: AtomicU8 = AtomicU8::new(ExecutionProfile::Compat as u8);
static TRACE_REEXPORT_DEPTH: AtomicUsize = AtomicUsize::new(0);
static NATIVE_COUNT: AtomicU64 = AtomicU64::new(0);
static DELEGATED_COUNT: AtomicU64 = AtomicU64::new(0);
static INTERCHANGE_COUNT: AtomicU64 = AtomicU64::new(0);
static UNSUPPORTED_COUNT: AtomicU64 = AtomicU64::new(0);
static TRACE_STATE: Mutex<Option<ExecutionTraceState>> = Mutex::new(None);

/// Metadata for a direct NumPy re-export attribute on `fnp_python` (or an alias package)
/// so strict mode can bind native/refusal callables and `trace_execution` can meter
/// compatibility delegation without breaking default-mode identity checks.
pub struct ReexportBinding {
    pub name: String,
    pub category: &'static str,
    pub original: Py<PyAny>,
    pub strict_replacement: Option<Py<PyAny>>,
    pub is_interchange: bool,
}

struct ModuleSurfaceRegistry {
    module_name: String,
    extension_module: Py<PyModule>,
    reexports: Vec<ReexportBinding>,
}

static SURFACE_REGISTRY: Mutex<Option<ModuleSurfaceRegistry>> = Mutex::new(None);

/// Returns the currently active [`ExecutionProfile`].
#[must_use]
#[inline]
pub fn current_execution_profile() -> ExecutionProfile {
    match EXECUTION_PROFILE.load(Ordering::Acquire) {
        1 => ExecutionProfile::Strict,
        _ => ExecutionProfile::Compat,
    }
}

/// Returns `true` when the strict independent execution profile is active.
#[must_use]
#[inline]
pub fn is_strict_profile() -> bool {
    current_execution_profile() == ExecutionProfile::Strict
}

/// Returns `true` when at least one `trace_execution(...)` session is active.
#[must_use]
#[inline]
pub fn is_trace_active() -> bool {
    TRACE_REEXPORT_DEPTH.load(Ordering::Acquire) > 0
}

/// Records a trace event and updates fast atomic counters + structured summary maps.
pub fn record_event(
    operation: &str,
    category: &'static str,
    outcome: ExecutionOutcome,
    detail: &str,
) {
    match outcome {
        ExecutionOutcome::Native => {
            NATIVE_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        ExecutionOutcome::Delegated => {
            DELEGATED_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        ExecutionOutcome::Interchange => {
            INTERCHANGE_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        ExecutionOutcome::Unsupported => {
            UNSUPPORTED_COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }
    let profile = current_execution_profile();
    if let Ok(mut guard) = TRACE_STATE.lock() {
        let state = guard.get_or_insert_with(ExecutionTraceState::default);
        state.record(operation, category, outcome, profile, detail);
    }
}

#[inline]
pub fn record_native(operation: &str, category: &'static str, detail: &str) {
    record_event(operation, category, ExecutionOutcome::Native, detail);
}

#[inline]
pub fn record_delegated(operation: &str, category: &'static str, detail: &str) {
    record_event(operation, category, ExecutionOutcome::Delegated, detail);
}

#[inline]
pub fn record_interchange(operation: &str, detail: &str) {
    record_event(
        operation,
        "interchange",
        ExecutionOutcome::Interchange,
        detail,
    );
}

#[inline]
pub fn record_unsupported(operation: &str, category: &'static str, detail: &str) {
    record_event(operation, category, ExecutionOutcome::Unsupported, detail);
}

/// Builds an [`UnsupportedOperationError`] with structured metadata and records an
/// `unsupported` telemetry event.
pub fn strict_refusal_err(
    py: Python<'_>,
    operation: &str,
    category: &'static str,
    reason: &str,
) -> PyErr {
    record_unsupported(operation, category, reason);
    let message = format!(
        "{operation} [{category}]: {reason} (refused under strict execution profile; \
         switch to 'compat' profile for observable NumPy delegation)"
    );
    let exc_type = py.get_type::<UnsupportedOperationError>();
    match exc_type.call1((message.as_str(),)) {
        Ok(instance) => {
            let _ = instance.setattr(intern!(py, "operation"), operation);
            let _ = instance.setattr(intern!(py, "category"), category);
            let _ = instance.setattr(intern!(py, "reason"), reason);
            let _ = instance.setattr(intern!(py, "profile"), ExecutionProfile::Strict.as_str());
            PyErr::from_value(instance)
        }
        Err(_) => UnsupportedOperationError::new_err(message),
    }
}

/// Gate placed before any computational NumPy delegation:
/// - In `"strict"` profile: records `unsupported` and returns `Err(UnsupportedOperationError)`.
/// - In `"compat"` profile: records `delegated` and returns `Ok(())`.
#[inline]
pub fn guard_delegation(
    py: Python<'_>,
    operation: &str,
    category: &'static str,
    reason: &str,
) -> PyResult<()> {
    if is_strict_profile() {
        return Err(strict_refusal_err(py, operation, category, reason));
    }
    record_delegated(operation, category, reason);
    Ok(())
}

/// Executes `f` and records a `native` trace event if `f` returned `Ok` without
/// recording any `native`, `delegated`, or `unsupported` event of its own.
///
/// This guarantees multi-branch native wrappers accurately count native execution
/// without double-counting delegated or already-metered inner calls.
#[inline]
pub fn run_metered_native_scope<T>(
    operation: &str,
    category: &'static str,
    detail: &str,
    f: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    let nat_before = NATIVE_COUNT.load(Ordering::Relaxed);
    let del_before = DELEGATED_COUNT.load(Ordering::Relaxed);
    let unsup_before = UNSUPPORTED_COUNT.load(Ordering::Relaxed);
    let res = f()?;
    if NATIVE_COUNT.load(Ordering::Relaxed) == nat_before
        && DELEGATED_COUNT.load(Ordering::Relaxed) == del_before
        && UNSUPPORTED_COUNT.load(Ordering::Relaxed) == unsup_before
    {
        record_native(operation, category, detail);
    }
    Ok(res)
}

/// Classifies an operation name into a stable high-level category for telemetry reporting.
#[must_use]
pub fn infer_category(op: &str) -> &'static str {
    let base = op.strip_prefix("numpy.").unwrap_or(op);
    if base.starts_with("linalg.")
        || matches!(
            base,
            "matmul"
                | "dot"
                | "vdot"
                | "inner"
                | "outer"
                | "kron"
                | "tensordot"
                | "einsum"
                | "einsum_path"
                | "trace"
                | "vecdot"
                | "matvec"
                | "vecmat"
                | "solve"
                | "inv"
                | "det"
                | "slogdet"
                | "cholesky"
                | "qr"
                | "svd"
                | "svdvals"
                | "eig"
                | "eigh"
                | "eigvals"
                | "eigvalsh"
                | "norm"
                | "cond"
                | "matrix_rank"
                | "matrix_power"
                | "pinv"
                | "lstsq"
                | "tensorsolve"
                | "tensorinv"
                | "solve_triangular"
                | "multi_dot"
                | "cross"
                | "linalg_eig"
                | "linalg_matrix_norm"
                | "linalg_vecdot"
        )
    {
        return "linalg";
    }
    if matches!(
        base,
        "broadcast_to" | "broadcast_arrays" | "broadcast_shapes"
    ) {
        return "broadcasting";
    }
    if matches!(
        base,
        "as_strided"
            | "sliding_window_view"
            | "lib.stride_tricks.as_strided"
            | "lib.stride_tricks.sliding_window_view"
            | "take"
            | "take_along_axis"
            | "put"
            | "put_along_axis"
            | "putmask"
            | "place"
            | "compress"
            | "extract"
            | "select"
            | "choose"
            | "flip"
            | "flipud"
            | "fliplr"
            | "roll"
            | "rot90"
            | "reshape"
            | "transpose"
            | "matrix_transpose"
            | "permute_dims"
            | "swapaxes"
            | "moveaxis"
            | "rollaxis"
            | "squeeze"
            | "expand_dims"
            | "ravel"
            | "shares_memory"
            | "may_share_memory"
            | "diagonal"
            | "diag"
            | "diagflat"
            | "tril"
            | "triu"
            | "split"
            | "array_split"
            | "hsplit"
            | "vsplit"
            | "dsplit"
            | "unstack"
            | "concatenate"
            | "concat"
            | "stack"
            | "vstack"
            | "hstack"
            | "dstack"
            | "column_stack"
            | "row_stack"
            | "atleast_1d"
            | "atleast_2d"
            | "atleast_3d"
            | "tile"
            | "repeat"
            | "resize"
            | "append"
            | "insert"
            | "delete"
            | "pad"
            | "where"
            | "nonzero"
            | "flatnonzero"
            | "argwhere"
            | "count_nonzero"
            | "copyto"
            | "copy"
    ) {
        return "slicing";
    }
    if matches!(
        base,
        "sum"
            | "nansum"
            | "prod"
            | "nanprod"
            | "mean"
            | "nanmean"
            | "std"
            | "nanstd"
            | "var"
            | "nanvar"
            | "min"
            | "amin"
            | "nanmin"
            | "max"
            | "amax"
            | "nanmax"
            | "argmin"
            | "nanargmin"
            | "argmax"
            | "nanargmax"
            | "all"
            | "any"
            | "cumsum"
            | "cumulative_sum"
            | "nancumsum"
            | "cumprod"
            | "cumulative_prod"
            | "nancumprod"
            | "ptp"
            | "median"
            | "nanmedian"
            | "percentile"
            | "nanpercentile"
            | "quantile"
            | "nanquantile"
            | "average"
            | "cov"
            | "corrcoef"
            | "histogram"
            | "histogram2d"
            | "histogramdd"
            | "histogram_bin_edges"
            | "bincount"
            | "digitize"
            | "trapezoid"
            | "trapz"
    ) {
        return "reduction";
    }
    if matches!(
        base,
        "add"
            | "subtract"
            | "multiply"
            | "divide"
            | "true_divide"
            | "floor_divide"
            | "power"
            | "pow"
            | "float_power"
            | "remainder"
            | "mod"
            | "fmod"
            | "divmod"
            | "maximum"
            | "minimum"
            | "fmax"
            | "fmin"
            | "equal"
            | "not_equal"
            | "greater"
            | "greater_equal"
            | "less"
            | "less_equal"
            | "bitwise_and"
            | "bitwise_or"
            | "bitwise_xor"
            | "bitwise_not"
            | "bitwise_invert"
            | "invert"
            | "left_shift"
            | "right_shift"
            | "bitwise_left_shift"
            | "bitwise_right_shift"
            | "bitwise_count"
            | "logical_and"
            | "logical_or"
            | "logical_xor"
            | "logical_not"
            | "sin"
            | "cos"
            | "tan"
            | "arcsin"
            | "asin"
            | "arccos"
            | "acos"
            | "arctan"
            | "atan"
            | "arctan2"
            | "atan2"
            | "sinh"
            | "cosh"
            | "tanh"
            | "arcsinh"
            | "asinh"
            | "arccosh"
            | "acosh"
            | "arctanh"
            | "atanh"
            | "exp"
            | "exp2"
            | "expm1"
            | "log"
            | "log2"
            | "log10"
            | "log1p"
            | "logaddexp"
            | "logaddexp2"
            | "sqrt"
            | "cbrt"
            | "square"
            | "abs"
            | "absolute"
            | "fabs"
            | "negative"
            | "positive"
            | "reciprocal"
            | "sign"
            | "floor"
            | "ceil"
            | "trunc"
            | "rint"
            | "round"
            | "around"
            | "fix"
            | "isnan"
            | "isinf"
            | "isfinite"
            | "isposinf"
            | "isneginf"
            | "signbit"
            | "isnat"
            | "hypot"
            | "copysign"
            | "nextafter"
            | "ldexp"
            | "frexp"
            | "modf"
            | "heaviside"
            | "spacing"
            | "degrees"
            | "radians"
            | "deg2rad"
            | "rad2deg"
            | "sinc"
            | "gcd"
            | "lcm"
            | "clip"
            | "nan_to_num"
            | "conjugate"
            | "conj"
            | "angle"
            | "real"
            | "imag"
            | "isclose"
            | "allclose"
            | "array_equal"
            | "array_equiv"
            | "allequal"
    ) {
        return "ufunc";
    }
    if matches!(
        base,
        "zeros"
            | "ones"
            | "empty"
            | "full"
            | "zeros_like"
            | "ones_like"
            | "empty_like"
            | "full_like"
            | "arange"
            | "linspace"
            | "logspace"
            | "geomspace"
            | "eye"
            | "identity"
            | "tri"
            | "indices"
            | "meshgrid"
            | "vander"
            | "frombuffer"
            | "fromstring"
            | "fromiter"
            | "fromfunction"
            | "from_dlpack"
    ) {
        return "creation";
    }
    if matches!(
        base,
        "array" | "asarray" | "asanyarray" | "ascontiguousarray" | "asfortranarray"
    ) {
        return "interchange";
    }
    if base.starts_with("fft.")
        || matches!(
            base,
            "fft"
                | "ifft"
                | "fft2"
                | "ifft2"
                | "fftn"
                | "ifftn"
                | "rfft"
                | "irfft"
                | "rfft2"
                | "irfft2"
                | "rfftn"
                | "irfftn"
                | "hfft"
                | "ihfft"
                | "fftshift"
                | "ifftshift"
                | "fftfreq"
                | "rfftfreq"
        )
    {
        return "fft";
    }
    if base.starts_with("random.") {
        return "random";
    }
    if matches!(
        base,
        "load"
            | "save"
            | "savez"
            | "savez_compressed"
            | "loadtxt"
            | "savetxt"
            | "genfromtxt"
            | "fromfile"
            | "tofile"
            | "fromregex"
    ) {
        return "io";
    }
    if base.starts_with("polynomial.") || base.starts_with("poly") {
        return "polynomial";
    }
    if base.starts_with("strings.") || base.starts_with("char.") {
        return "strings";
    }
    "other"
}

/// Callable bound onto direct NumPy re-exports while `"strict"` profile is active when no
/// native Rust implementation covers that name.
#[pyclass(
    name = "_StrictRefusalCallable",
    module = "fnp_python",
    skip_from_py_object
)]
pub struct PyStrictRefusalCallable {
    name: String,
    category: &'static str,
    reason: String,
}

impl PyStrictRefusalCallable {
    #[must_use]
    pub fn new(name: impl Into<String>, category: &'static str, reason: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            category,
            reason: reason.into(),
        }
    }
}

#[pymethods]
impl PyStrictRefusalCallable {
    #[pyo3(signature = (*_args, **_kwargs))]
    fn __call__(
        &self,
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        Err(strict_refusal_err(
            py,
            &self.name,
            self.category,
            &self.reason,
        ))
    }

    #[getter]
    fn __name__(&self) -> &str {
        &self.name
    }

    #[getter]
    fn __qualname__(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!("<strict-refused function '{}'>", self.name)
    }
}

/// Callable bound onto direct NumPy re-exports during `trace_execution("compat")` so
/// re-exported NumPy functions are metered as `delegated` without breaking default-mode
/// `is np.<name>` identity checks outside traced sessions.
#[pyclass(
    name = "_MeteredDelegateCallable",
    module = "fnp_python",
    skip_from_py_object
)]
pub struct PyMeteredDelegateCallable {
    name: String,
    category: &'static str,
    target: Py<PyAny>,
}

impl PyMeteredDelegateCallable {
    #[must_use]
    pub fn new(name: impl Into<String>, category: &'static str, target: Py<PyAny>) -> Self {
        Self {
            name: name.into(),
            category,
            target,
        }
    }
}

#[pymethods]
impl PyMeteredDelegateCallable {
    #[pyo3(signature = (*args, **kwargs))]
    fn __call__(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        guard_delegation(
            py,
            &self.name,
            self.category,
            "direct NumPy re-export delegated in compat mode",
        )?;
        Ok(self.target.bind(py).call(args, kwargs)?.unbind())
    }

    fn __getattr__(&self, py: Python<'_>, attr: &str) -> PyResult<Py<PyAny>> {
        Ok(self.target.bind(py).getattr(attr)?.unbind())
    }

    #[getter]
    fn __name__(&self) -> &str {
        &self.name
    }

    #[getter]
    fn __qualname__(&self) -> &str {
        &self.name
    }

    #[getter]
    fn __doc__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(self
            .target
            .bind(py)
            .getattr(intern!(py, "__doc__"))?
            .unbind())
    }

    fn __repr__(&self) -> String {
        format!("<metered-delegate function '{}'>", self.name)
    }
}

/// Registers the initialized `fnp_python` module and its direct NumPy re-exports so
/// switching profiles or entering `trace_execution` updates both the extension module and
/// any wheel-installed wrapper package in `sys.modules`.
pub fn register_surface_reexports(
    module: &Bound<'_, PyModule>,
    reexports: Vec<ReexportBinding>,
) -> PyResult<()> {
    let py = module.py();
    let module_name: String = module.getattr(intern!(py, "__name__"))?.extract()?;
    if let Ok(mut guard) = SURFACE_REGISTRY.lock() {
        *guard = Some(ModuleSurfaceRegistry {
            module_name,
            extension_module: module.clone().unbind(),
            reexports,
        });
    }
    Ok(())
}

/// Synchronizes registered re-export attributes on the extension module (and on the
/// top-level wheel package in `sys.modules["fnp_python"]` when present) to match the
/// active profile and trace-reexport nesting depth.
pub fn sync_registered_surface(py: Python<'_>) -> PyResult<()> {
    let profile = current_execution_profile();
    let trace_reexports = TRACE_REEXPORT_DEPTH.load(Ordering::Acquire) > 0;
    let Ok(guard) = SURFACE_REGISTRY.lock() else {
        return Ok(());
    };
    let Some(registry) = guard.as_ref() else {
        return Ok(());
    };

    // Collect target module objects to update: the extension module itself plus the
    // package wrapper (`fnp_python`) when loaded from a maturin wheel.
    let mut targets: Vec<Bound<'_, PyAny>> =
        vec![registry.extension_module.bind(py).clone().into_any()];
    if let Ok(sys_modules) = py
        .import("sys")
        .and_then(|s| s.getattr(intern!(py, "modules")))
    {
        if let Ok(top_pkg) = sys_modules.get_item("fnp_python")
            && !top_pkg.is(registry.extension_module.bind(py))
        {
            targets.push(top_pkg);
        }
        if registry.module_name != "fnp_python"
            && let Ok(named) = sys_modules.get_item(registry.module_name.as_str())
            && !named.is(registry.extension_module.bind(py))
            && !targets.iter().any(|existing| existing.is(&named))
        {
            targets.push(named);
        }
    }

    for entry in &registry.reexports {
        let value: Py<PyAny> = match (profile, trace_reexports) {
            (ExecutionProfile::Strict, _) => {
                if let Some(native_fn) = &entry.strict_replacement {
                    native_fn.clone_ref(py)
                } else {
                    Py::new(
                        py,
                        PyStrictRefusalCallable {
                            name: entry.name.clone(),
                            category: entry.category,
                            reason: "operation is a direct NumPy re-export with no independent native kernel".to_owned(),
                        },
                    )?
                    .into_any()
                }
            }
            (ExecutionProfile::Compat, true) => {
                if entry.is_interchange
                    && let Some(interchange_fn) = &entry.strict_replacement
                {
                    interchange_fn.clone_ref(py)
                } else {
                    Py::new(
                        py,
                        PyMeteredDelegateCallable {
                            name: entry.name.clone(),
                            category: entry.category,
                            target: entry.original.clone_ref(py),
                        },
                    )?
                    .into_any()
                }
            }
            (ExecutionProfile::Compat, false) => entry.original.clone_ref(py),
        };
        for target in &targets {
            let _ = target.setattr(entry.name.as_str(), value.bind(py));
        }
    }
    Ok(())
}

/// Applies `FNP_EXECUTION_PROFILE` at module initialization (fail-closed on unknown values).
pub fn init_execution_profile_from_env(py: Python<'_>) -> PyResult<()> {
    if let Ok(raw) = std::env::var("FNP_EXECUTION_PROFILE")
        && !raw.trim().is_empty()
    {
        set_execution_profile(py, raw.trim()).map_err(|err| {
            PyValueError::new_err(format!("FNP_EXECUTION_PROFILE: {}", err.value(py)))
        })?;
    }
    Ok(())
}

/// Returns the active execution profile name (`"compat"` or `"strict"`).
#[pyfunction]
#[must_use]
pub fn get_execution_profile() -> &'static str {
    current_execution_profile().as_str()
}

/// Sets the active execution profile (`"compat"` or `"strict"`).
#[pyfunction]
pub fn set_execution_profile(py: Python<'_>, profile: &str) -> PyResult<()> {
    let parsed = ExecutionProfile::from_wire(profile).ok_or_else(|| {
        PyValueError::new_err(format!(
            "invalid execution profile '{profile}', expected 'compat' or 'strict'"
        ))
    })?;
    EXECUTION_PROFILE.store(parsed as u8, Ordering::SeqCst);
    sync_registered_surface(py)
}

/// Clears all execution telemetry counters and recorded trace events.
#[pyfunction]
pub fn reset_execution_trace() {
    NATIVE_COUNT.store(0, Ordering::SeqCst);
    DELEGATED_COUNT.store(0, Ordering::SeqCst);
    INTERCHANGE_COUNT.store(0, Ordering::SeqCst);
    UNSUPPORTED_COUNT.store(0, Ordering::SeqCst);
    if let Ok(mut guard) = TRACE_STATE.lock()
        && let Some(state) = guard.as_mut()
    {
        state.clear();
    }
}

#[derive(Debug, Clone)]
struct FrozenTraceSnapshot {
    profile: ExecutionProfile,
    counts: OutcomeCounts,
    by_category: BTreeMap<&'static str, OutcomeCounts>,
    by_operation: BTreeMap<String, OperationCounts>,
    events: Vec<ExecutionTraceEvent>,
    dropped_events: u64,
}

fn capture_trace_snapshot() -> FrozenTraceSnapshot {
    let profile = current_execution_profile();
    let counts = OutcomeCounts {
        native: NATIVE_COUNT.load(Ordering::Relaxed),
        delegated: DELEGATED_COUNT.load(Ordering::Relaxed),
        interchange: INTERCHANGE_COUNT.load(Ordering::Relaxed),
        unsupported: UNSUPPORTED_COUNT.load(Ordering::Relaxed),
    };
    let mut by_category = BTreeMap::new();
    let mut by_operation = BTreeMap::new();
    let mut events = Vec::new();
    let mut dropped_events = 0u64;
    if let Ok(guard) = TRACE_STATE.lock()
        && let Some(state) = guard.as_ref()
    {
        by_category = state.by_category.clone();
        by_operation = state.by_operation.clone();
        events = state.events.clone();
        dropped_events = state.dropped_events;
    }
    FrozenTraceSnapshot {
        profile,
        counts,
        by_category,
        by_operation,
        events,
        dropped_events,
    }
}

impl FrozenTraceSnapshot {
    fn into_py_dict(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let root = PyDict::new(py);
        root.set_item(intern!(py, "profile"), self.profile.as_str())?;
        root.set_item(intern!(py, "counts"), self.counts.to_py_dict(py)?)?;

        let by_category = PyDict::new(py);
        for (cat, cat_counts) in self.by_category {
            by_category.set_item(cat, cat_counts.to_py_dict(py)?)?;
        }
        let by_operation = PyDict::new(py);
        for (op_name, op_summary) in self.by_operation {
            let entry = op_summary.counts.to_py_dict(py)?;
            entry.set_item(intern!(py, "category"), op_summary.category)?;
            by_operation.set_item(op_name.as_str(), entry)?;
        }
        let events = PyList::empty(py);
        for ev in self.events {
            let item = PyDict::new(py);
            item.set_item(intern!(py, "operation"), ev.operation.as_str())?;
            item.set_item(intern!(py, "category"), ev.category)?;
            item.set_item(intern!(py, "outcome"), ev.outcome.as_str())?;
            item.set_item(intern!(py, "profile"), ev.profile.as_str())?;
            item.set_item(intern!(py, "detail"), ev.detail.as_str())?;
            events.append(item)?;
        }

        root.set_item(intern!(py, "by_category"), by_category)?;
        root.set_item(intern!(py, "by_operation"), by_operation)?;
        root.set_item(intern!(py, "events"), events)?;
        root.set_item(intern!(py, "dropped_events"), self.dropped_events)?;
        Ok(root.into_any().unbind())
    }
}

/// Returns a structured execution telemetry snapshot reporting `native`, `delegated`,
/// `interchange`, and `unsupported` counts separately, broken down by category and
/// operation, along with the bounded recent event log.
#[pyfunction]
pub fn get_execution_trace(py: Python<'_>) -> PyResult<Py<PyAny>> {
    capture_trace_snapshot().into_py_dict(py)
}

/// Context manager returned by `fnp_python.execution_profile(profile)`.
#[pyclass(name = "_ExecutionProfileContext", module = "fnp_python")]
pub struct PyExecutionProfileContext {
    target: ExecutionProfile,
    previous: Option<ExecutionProfile>,
}

#[pymethods]
impl PyExecutionProfileContext {
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<&'static str> {
        let prev = current_execution_profile();
        self.previous = Some(prev);
        EXECUTION_PROFILE.store(self.target as u8, Ordering::SeqCst);
        sync_registered_surface(py)?;
        Ok(self.target.as_str())
    }

    #[pyo3(signature = (_exc_type=None, _exc_value=None, _traceback=None))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(prev) = self.previous.take() {
            EXECUTION_PROFILE.store(prev as u8, Ordering::SeqCst);
            sync_registered_surface(py)?;
        }
        Ok(false)
    }
}

/// Returns a context manager that temporarily activates `"compat"` or `"strict"`.
#[pyfunction]
pub fn execution_profile(profile: &str) -> PyResult<PyExecutionProfileContext> {
    let target = ExecutionProfile::from_wire(profile).ok_or_else(|| {
        PyValueError::new_err(format!(
            "invalid execution profile '{profile}', expected 'compat' or 'strict'"
        ))
    })?;
    Ok(PyExecutionProfileContext {
        target,
        previous: None,
    })
}

/// Live (while inside the context) and exit-frozen (after `__exit__`) handle yielded
/// by `with fnp_python.trace_execution(...):`.
#[pyclass(name = "ExecutionTraceSession", module = "fnp_python")]
pub struct PyExecutionTraceSession {
    frozen: Arc<Mutex<Option<FrozenTraceSnapshot>>>,
}

impl PyExecutionTraceSession {
    fn current_snapshot(&self) -> FrozenTraceSnapshot {
        if let Ok(guard) = self.frozen.lock()
            && let Some(snap) = guard.as_ref()
        {
            return snap.clone();
        }
        capture_trace_snapshot()
    }
}

#[pymethods]
impl PyExecutionTraceSession {
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.current_snapshot().into_py_dict(py)
    }

    fn reset(&self) {
        if let Ok(mut guard) = self.frozen.lock() {
            *guard = None;
        }
        reset_execution_trace();
    }

    #[getter]
    fn profile(&self) -> &'static str {
        self.current_snapshot().profile.as_str()
    }

    #[getter]
    fn counts(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let trace = self.snapshot(py)?;
        Ok(trace.bind(py).get_item(intern!(py, "counts"))?.unbind())
    }

    #[getter]
    fn by_category(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let trace = self.snapshot(py)?;
        Ok(trace
            .bind(py)
            .get_item(intern!(py, "by_category"))?
            .unbind())
    }

    #[getter]
    fn by_operation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let trace = self.snapshot(py)?;
        Ok(trace
            .bind(py)
            .get_item(intern!(py, "by_operation"))?
            .unbind())
    }

    #[getter]
    fn events(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let trace = self.snapshot(py)?;
        Ok(trace.bind(py).get_item(intern!(py, "events"))?.unbind())
    }
}

/// Context manager returned by `fnp_python.trace_execution(profile=None, *, reset=True)`.
#[pyclass(name = "_ExecutionTraceContext", module = "fnp_python")]
pub struct PyExecutionTraceContext {
    target_profile: Option<ExecutionProfile>,
    reset: bool,
    previous_profile: Option<ExecutionProfile>,
    session_frozen: Option<Arc<Mutex<Option<FrozenTraceSnapshot>>>>,
    entered: bool,
}

#[pymethods]
impl PyExecutionTraceContext {
    fn __enter__(&mut self, py: Python<'_>) -> PyResult<PyExecutionTraceSession> {
        let prev = current_execution_profile();
        self.previous_profile = Some(prev);
        if let Some(target) = self.target_profile {
            EXECUTION_PROFILE.store(target as u8, Ordering::SeqCst);
        }
        TRACE_REEXPORT_DEPTH.fetch_add(1, Ordering::SeqCst);
        self.entered = true;
        if let Err(err) = sync_registered_surface(py) {
            TRACE_REEXPORT_DEPTH.fetch_sub(1, Ordering::SeqCst);
            self.entered = false;
            EXECUTION_PROFILE.store(prev as u8, Ordering::SeqCst);
            return Err(err);
        }
        if self.reset {
            reset_execution_trace();
        }
        let frozen = Arc::new(Mutex::new(None));
        self.session_frozen = Some(Arc::clone(&frozen));
        Ok(PyExecutionTraceSession { frozen })
    }

    #[pyo3(signature = (_exc_type=None, _exc_value=None, _traceback=None))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if self.entered {
            self.entered = false;
            if let Some(frozen) = self.session_frozen.take()
                && let Ok(mut guard) = frozen.lock()
            {
                *guard = Some(capture_trace_snapshot());
            }
            TRACE_REEXPORT_DEPTH.fetch_sub(1, Ordering::SeqCst);
            if let Some(prev) = self.previous_profile.take() {
                EXECUTION_PROFILE.store(prev as u8, Ordering::SeqCst);
            }
            sync_registered_surface(py)?;
        }
        Ok(false)
    }
}

/// Context manager that meters all calls (including direct NumPy re-exports in `"compat"`
/// mode) and optionally activates a target execution profile and resets counters.
#[pyfunction]
#[pyo3(signature = (profile=None, *, reset=true))]
pub fn trace_execution(profile: Option<&str>, reset: bool) -> PyResult<PyExecutionTraceContext> {
    let target_profile = match profile {
        Some(raw) => Some(ExecutionProfile::from_wire(raw).ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid execution profile '{raw}', expected 'compat' or 'strict'"
            ))
        })?),
        None => None,
    };
    Ok(PyExecutionTraceContext {
        target_profile,
        reset,
        previous_profile: None,
        session_frozen: None,
        entered: false,
    })
}

/// Returns the documented strict-profile supported operation manifest grouped by category.
#[pyfunction]
pub fn supported_strict_operations(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let manifest = PyDict::new(py);
    let groups: &[(&str, &[&str])] = &[
        (
            "ufunc",
            &[
                "abs",
                "absolute",
                "add",
                "arccos",
                "arccosh",
                "arcsin",
                "arcsinh",
                "arctan",
                "arctanh",
                "bitwise_and",
                "bitwise_invert",
                "bitwise_not",
                "bitwise_or",
                "bitwise_xor",
                "cbrt",
                "ceil",
                "cos",
                "cosh",
                "deg2rad",
                "degrees",
                "divide",
                "equal",
                "exp",
                "exp2",
                "expm1",
                "fabs",
                "floor",
                "floor_divide",
                "greater",
                "greater_equal",
                "invert",
                "isfinite",
                "isinf",
                "isnan",
                "isneginf",
                "isposinf",
                "less",
                "less_equal",
                "log",
                "log10",
                "log1p",
                "log2",
                "logical_and",
                "logical_not",
                "logical_or",
                "logical_xor",
                "maximum",
                "minimum",
                "mod",
                "multiply",
                "negative",
                "not_equal",
                "positive",
                "pow",
                "power",
                "rad2deg",
                "radians",
                "reciprocal",
                "remainder",
                "rint",
                "sign",
                "signbit",
                "sin",
                "sinh",
                "sqrt",
                "square",
                "subtract",
                "tan",
                "tanh",
                "true_divide",
                "trunc",
            ],
        ),
        (
            "reduction",
            &[
                "all", "amax", "amin", "any", "argmax", "argmin", "cumprod", "cumsum", "max",
                "mean", "min", "prod", "std", "sum", "var",
            ],
        ),
        (
            "broadcasting",
            &["broadcast_arrays", "broadcast_shapes", "broadcast_to"],
        ),
        (
            "slicing",
            &[
                "as_strided",
                "expand_dims",
                "flip",
                "fliplr",
                "flipud",
                "may_share_memory",
                "moveaxis",
                "reshape",
                "rollaxis",
                "shares_memory",
                "sliding_window_view",
                "squeeze",
                "swapaxes",
                "take",
                "transpose",
            ],
        ),
        (
            "linalg",
            &[
                "dot",
                "linalg.cholesky",
                "linalg.det",
                "linalg.eigh",
                "linalg.eigvalsh",
                "linalg.inv",
                "linalg.lstsq",
                "linalg.matrix_rank",
                "linalg.norm",
                "linalg.pinv",
                "linalg.qr",
                "linalg.slogdet",
                "linalg.solve",
                "linalg.svd",
                "linalg.svdvals",
                "matmul",
            ],
        ),
        (
            "creation",
            &[
                "arange", "empty", "eye", "full", "identity", "linspace", "ones", "zeros",
            ],
        ),
        (
            "interchange",
            &[
                "array",
                "asanyarray",
                "asarray",
                "ascontiguousarray",
                "asfortranarray",
            ],
        ),
    ];
    for &(category, ops) in groups {
        manifest.set_item(category, PyList::new(py, ops)?)?;
    }
    Ok(manifest.into_any().unbind())
}

#[cfg(test)]
mod tests {
    use super::{
        ExecutionOutcome, ExecutionProfile, ExecutionTraceState, TRACE_EVENT_CAPACITY,
        infer_category,
    };

    #[test]
    fn execution_profile_wire_parsing_is_fail_closed() {
        assert_eq!(
            ExecutionProfile::from_wire("compat"),
            Some(ExecutionProfile::Compat)
        );
        assert_eq!(
            ExecutionProfile::from_wire("strict"),
            Some(ExecutionProfile::Strict)
        );
        assert_eq!(ExecutionProfile::from_wire("STRICT"), None);
        assert_eq!(ExecutionProfile::from_wire("hardened"), None);
        assert_eq!(ExecutionProfile::from_wire(""), None);
    }

    #[test]
    fn trace_state_tracks_four_outcomes_and_bounds_event_retention() {
        let mut state = ExecutionTraceState::default();
        for i in 0..(TRACE_EVENT_CAPACITY + 50) {
            let outcome = match i % 4 {
                0 => ExecutionOutcome::Native,
                1 => ExecutionOutcome::Delegated,
                2 => ExecutionOutcome::Interchange,
                _ => ExecutionOutcome::Unsupported,
            };
            state.record("add", "ufunc", outcome, ExecutionProfile::Compat, "test");
        }
        assert!(state.events.len() <= TRACE_EVENT_CAPACITY);
        assert!(state.dropped_events > 0);
        let ufunc = state
            .by_category
            .get("ufunc")
            .expect("ufunc category present");
        assert_eq!(
            ufunc.native + ufunc.delegated + ufunc.interchange + ufunc.unsupported,
            (TRACE_EVENT_CAPACITY + 50) as u64
        );
    }

    #[test]
    fn category_inference_covers_all_five_audit_domains() {
        assert_eq!(infer_category("add"), "ufunc");
        assert_eq!(infer_category("sin"), "ufunc");
        assert_eq!(infer_category("sum"), "reduction");
        assert_eq!(infer_category("mean"), "reduction");
        assert_eq!(infer_category("broadcast_to"), "broadcasting");
        assert_eq!(infer_category("broadcast_shapes"), "broadcasting");
        assert_eq!(infer_category("as_strided"), "slicing");
        assert_eq!(infer_category("sliding_window_view"), "slicing");
        assert_eq!(infer_category("shares_memory"), "slicing");
        assert_eq!(infer_category("matmul"), "linalg");
        assert_eq!(infer_category("linalg.solve"), "linalg");
        assert_eq!(infer_category("asarray"), "interchange");
    }
}
