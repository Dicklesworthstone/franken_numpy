//! Conformance matrix: random family.
//!
//! Verifies that fnp_python.random produces identical seeded samples
//! to numpy.random. fnp's Generator/BitGenerator classes are native Rust
//! (fnp-random), not wrappers of numpy's, so a divergence here is an RNG
//! correctness bug.
//!
//! This family doesn't fit the table-driven `run_case` pattern (the
//! object-method-on-RandomState shape doesn't match the module-level
//! function call surface), so we drive identity + parity assertions
//! directly with `numpy.allclose`.

mod common;

use common::with_fnp_and_numpy;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use std::sync::atomic::{AtomicUsize, Ordering};

static MUST_PASS: AtomicUsize = AtomicUsize::new(0);
static MUST_TOTAL: AtomicUsize = AtomicUsize::new(0);
static SHOULD_PASS: AtomicUsize = AtomicUsize::new(0);
static SHOULD_TOTAL: AtomicUsize = AtomicUsize::new(0);

fn assert_close<'py>(
    py: Python<'py>,
    id: &str,
    must: bool,
    ours: &pyo3::Bound<'py, PyAny>,
    theirs: &pyo3::Bound<'py, PyAny>,
) -> PyResult<()> {
    let np_allclose = py.import("numpy")?.getattr("allclose")?;
    let kw = PyDict::new(py);
    kw.set_item("equal_nan", true)?;
    let close: bool = np_allclose
        .call((ours, theirs), Some(&kw))?
        .extract::<bool>()
        .unwrap_or(false);
    let level = if must { "MUST" } else { "SHOULD" };
    let total = if must { &MUST_TOTAL } else { &SHOULD_TOTAL };
    let pass = if must { &MUST_PASS } else { &SHOULD_PASS };
    total.fetch_add(1, Ordering::Relaxed);
    if close {
        pass.fetch_add(1, Ordering::Relaxed);
        eprintln!("{{\"id\":\"{id}\",\"level\":\"{level}\",\"verdict\":\"PASS\"}}");
        Ok(())
    } else {
        eprintln!(
            "{{\"id\":\"{id}\",\"level\":\"{level}\",\"verdict\":\"FAIL\",\"detail\":\"drift\"}}"
        );
        if must {
            panic!("MUST clause {id} failed: drift between fnp_python and numpy");
        }
        Ok(())
    }
}

/// Mark an existence-only check (MAY tier). fnp_python.random
/// implements wrappers, not re-exports, so identity comparison is
/// incorrect — we only verify each name resolves to a callable on
/// both sides.
fn assert_callable_present<'py>(
    id: &str,
    ours: &pyo3::Bound<'py, PyAny>,
    theirs: &pyo3::Bound<'py, PyAny>,
) {
    SHOULD_TOTAL.fetch_add(1, Ordering::Relaxed);
    let ours_callable = ours.is_callable();
    let theirs_callable = theirs.is_callable();
    if ours_callable && theirs_callable {
        SHOULD_PASS.fetch_add(1, Ordering::Relaxed);
        eprintln!("{{\"id\":\"{id}\",\"level\":\"SHOULD\",\"verdict\":\"PASS\"}}");
    } else {
        eprintln!(
            "{{\"id\":\"{id}\",\"level\":\"SHOULD\",\"verdict\":\"FAIL\",\"detail\":\"callable presence mismatch (ours={ours_callable},theirs={theirs_callable})\"}}"
        );
    }
}

#[test]
fn conformance_random_matrix() {
    with_fnp_and_numpy(|py, module, numpy| {
        let our_random = module.getattr("random")?;
        let np_random = numpy.getattr("random")?;

        // ─── callable presence (SHOULD) ────────────────────────────────
        // fnp_python.random ships wrappers (not direct re-exports), so
        // we don't compare object identity. We do require that every
        // name resolves to a callable on both sides — wrappers must
        // present the same surface.
        for name in [
            "random",
            "rand",
            "randn",
            "randint",
            "uniform",
            "normal",
            "choice",
            "permutation",
            "shuffle",
            "default_rng",
            "Generator",
            "RandomState",
            "BitGenerator",
            "PCG64",
            "MT19937",
        ] {
            if let (Ok(o), Ok(t)) = (our_random.getattr(name), np_random.getattr(name)) {
                assert_callable_present(&format!("random-callable-{name}"), &o, &t);
            }
        }

        // ─── seeded RandomState methods (MUST: bit-for-bit) ────────────
        let make_rs_pair =
            |seed: u64| -> PyResult<(pyo3::Bound<'_, PyAny>, pyo3::Bound<'_, PyAny>)> {
                let our_state = our_random.call_method1("RandomState", (seed,))?;
                let their_state = np_random.call_method1("RandomState", (seed,))?;
                Ok((our_state, their_state))
            };

        let (o, t) = make_rs_pair(12345)?;
        let ours = o.call_method1("uniform", (0.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("uniform", (0.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-uniform-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(12345)?;
        let ours = o.call_method1("normal", (0.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("normal", (0.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-normal-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(7)?;
        let ours = o.call_method1("randint", (0_i64, 100_i64, 6_i64))?;
        let theirs = t.call_method1("randint", (0_i64, 100_i64, 6_i64))?;
        assert_close(py, "random-rs-randint-6", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(7)?;
        let ours = o.call_method1("poisson", (2.5_f64, 4_i64))?;
        let theirs = t.call_method1("poisson", (2.5_f64, 4_i64))?;
        assert_close(py, "random-rs-poisson-4", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(7)?;
        let ours = o.call_method1("binomial", (10_i64, 0.5_f64, 6_i64))?;
        let theirs = t.call_method1("binomial", (10_i64, 0.5_f64, 6_i64))?;
        assert_close(py, "random-rs-binomial-6", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(7)?;
        let arr = py
            .import("numpy")?
            .getattr("array")?
            .call1((vec![10_i64, 20, 30, 40, 50],))?;
        let ours = o.call_method1("choice", (arr.clone(), 3_i64))?;
        let theirs = t.call_method1("choice", (arr.clone(), 3_i64))?;
        assert_close(py, "random-rs-choice-3", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(99)?;
        let ours = o.call_method1("standard_normal", (8_i64,))?;
        let theirs = t.call_method1("standard_normal", (8_i64,))?;
        assert_close(py, "random-rs-standard_normal-8", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(99)?;
        let ours = o.call_method1("exponential", (1.5_f64, 5_i64))?;
        let theirs = t.call_method1("exponential", (1.5_f64, 5_i64))?;
        assert_close(py, "random-rs-exponential-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(99)?;
        let ours = o.call_method1("gamma", (2.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("gamma", (2.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-gamma-5", true, &ours, &theirs)?;

        // ─── additional RandomState distributions (MUST) ────────────────
        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("beta", (2.0_f64, 5.0_f64, 6_i64))?;
        let theirs = t.call_method1("beta", (2.0_f64, 5.0_f64, 6_i64))?;
        assert_close(py, "random-rs-beta-6", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("chisquare", (3.0_f64, 5_i64))?;
        let theirs = t.call_method1("chisquare", (3.0_f64, 5_i64))?;
        assert_close(py, "random-rs-chisquare-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("f", (5.0_f64, 10.0_f64, 4_i64))?;
        let theirs = t.call_method1("f", (5.0_f64, 10.0_f64, 4_i64))?;
        assert_close(py, "random-rs-f-4", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("geometric", (0.3_f64, 6_i64))?;
        let theirs = t.call_method1("geometric", (0.3_f64, 6_i64))?;
        assert_close(py, "random-rs-geometric-6", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("laplace", (0.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("laplace", (0.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-laplace-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("logistic", (0.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("logistic", (0.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-logistic-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("lognormal", (0.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("lognormal", (0.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-lognormal-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("negative_binomial", (5_i64, 0.5_f64, 6_i64))?;
        let theirs = t.call_method1("negative_binomial", (5_i64, 0.5_f64, 6_i64))?;
        assert_close(py, "random-rs-negative_binomial-6", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("pareto", (2.0_f64, 5_i64))?;
        let theirs = t.call_method1("pareto", (2.0_f64, 5_i64))?;
        assert_close(py, "random-rs-pareto-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("power", (2.0_f64, 5_i64))?;
        let theirs = t.call_method1("power", (2.0_f64, 5_i64))?;
        assert_close(py, "random-rs-power-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("rayleigh", (1.0_f64, 5_i64))?;
        let theirs = t.call_method1("rayleigh", (1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-rayleigh-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("standard_cauchy", (5_i64,))?;
        let theirs = t.call_method1("standard_cauchy", (5_i64,))?;
        assert_close(py, "random-rs-standard_cauchy-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("standard_exponential", (5_i64,))?;
        let theirs = t.call_method1("standard_exponential", (5_i64,))?;
        assert_close(py, "random-rs-standard_exponential-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("standard_gamma", (2.0_f64, 5_i64))?;
        let theirs = t.call_method1("standard_gamma", (2.0_f64, 5_i64))?;
        assert_close(py, "random-rs-standard_gamma-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("standard_t", (5.0_f64, 5_i64))?;
        let theirs = t.call_method1("standard_t", (5.0_f64, 5_i64))?;
        assert_close(py, "random-rs-standard_t-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("triangular", (0.0_f64, 0.5_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("triangular", (0.0_f64, 0.5_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-triangular-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("vonmises", (0.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("vonmises", (0.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-vonmises-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("wald", (1.0_f64, 1.0_f64, 5_i64))?;
        let theirs = t.call_method1("wald", (1.0_f64, 1.0_f64, 5_i64))?;
        assert_close(py, "random-rs-wald-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("weibull", (2.0_f64, 5_i64))?;
        let theirs = t.call_method1("weibull", (2.0_f64, 5_i64))?;
        assert_close(py, "random-rs-weibull-5", true, &ours, &theirs)?;

        let (o, t) = make_rs_pair(42)?;
        let ours = o.call_method1("zipf", (2.0_f64, 5_i64))?;
        let theirs = t.call_method1("zipf", (2.0_f64, 5_i64))?;
        assert_close(py, "random-rs-zipf-5", true, &ours, &theirs)?;

        // ─── Generator API (modern, SHOULD) ─────────────────────────────
        if let (Ok(our_rng_fn), Ok(their_rng_fn)) = (
            our_random.getattr("default_rng"),
            np_random.getattr("default_rng"),
        ) {
            let our_rng = our_rng_fn.call1((424242_u64,))?;
            let their_rng = their_rng_fn.call1((424242_u64,))?;

            let ours = our_rng.call_method1("standard_normal", (5_i64,))?;
            let theirs = their_rng.call_method1("standard_normal", (5_i64,))?;
            assert_close(
                py,
                "random-default_rng-standard_normal-5",
                false,
                &ours,
                &theirs,
            )?;

            let our_rng = our_rng_fn.call1((424242_u64,))?;
            let their_rng = their_rng_fn.call1((424242_u64,))?;
            let ours = our_rng.call_method1("integers", (0_i64, 100_i64, 6_i64))?;
            let theirs = their_rng.call_method1("integers", (0_i64, 100_i64, 6_i64))?;
            assert_close(py, "random-default_rng-integers-6", false, &ours, &theirs)?;
        }

        // ─── seeded module-level free functions (SHOULD) ────────────────
        // After fnp_random.seed(N), the next free-function call sample
        // must equal numpy.random's after numpy.random.seed(N). Both
        // resolve to the same object so this is essentially a regression
        // guard for the re-export wiring.
        let _ = our_random.call_method1("seed", (314_u64,))?;
        let our_sample = our_random.call_method1("random", (4_i64,))?;
        let _ = np_random.call_method1("seed", (314_u64,))?;
        let their_sample = np_random.call_method1("random", (4_i64,))?;
        assert_close(
            py,
            "random-module-seed-then-random",
            false,
            &our_sample,
            &their_sample,
        )?;

        Ok(())
    });

    let must_pass = MUST_PASS.load(Ordering::Relaxed);
    let must_total = MUST_TOTAL.load(Ordering::Relaxed);
    let should_pass = SHOULD_PASS.load(Ordering::Relaxed);
    let should_total = SHOULD_TOTAL.load(Ordering::Relaxed);
    eprintln!("\n=== fnp-python conformance matrix: random ===");
    let pct = |p: usize, total: usize| -> String {
        if total == 0 {
            "n/a".into()
        } else {
            format!("{:.1}%", (p as f64 / total as f64) * 100.0)
        }
    };
    eprintln!(
        "| random | MUST {must_pass}/{must_total} ({}) | SHOULD {should_pass}/{should_total} ({}) |",
        pct(must_pass, must_total),
        pct(should_pass, should_total),
    );
}

#[test]
fn multinomial_rejects_empty_pvals() {
    with_fnp_and_numpy(|_py, module, numpy| {
        let our_rng = module.getattr("random")?.call_method0("default_rng")?;
        let np_rng = numpy.getattr("random")?.call_method0("default_rng")?;
        let pvals: Vec<f64> = vec![];
        let our_err = our_rng
            .call_method1("multinomial", (10_u64, pvals.clone()))
            .is_err();
        let np_err = np_rng.call_method1("multinomial", (10_u64, pvals)).is_err();
        assert!(our_err && np_err, "Both should reject empty pvals");
        Ok(())
    });
}

#[test]
fn multinomial_rejects_nan_pvals() {
    with_fnp_and_numpy(|_py, module, numpy| {
        let our_rng = module.getattr("random")?.call_method0("default_rng")?;
        let np_rng = numpy.getattr("random")?.call_method0("default_rng")?;
        let pvals = vec![f64::NAN, 0.5];
        let our_err = our_rng
            .call_method1("multinomial", (10_u64, pvals.clone()))
            .is_err();
        let np_err = np_rng.call_method1("multinomial", (10_u64, pvals)).is_err();
        assert!(our_err && np_err, "Both should reject NaN pvals");
        Ok(())
    });
}

#[test]
fn multinomial_rejects_negative_pvals() {
    with_fnp_and_numpy(|_py, module, numpy| {
        let our_rng = module.getattr("random")?.call_method0("default_rng")?;
        let np_rng = numpy.getattr("random")?.call_method0("default_rng")?;
        let pvals = vec![-0.1, 0.5];
        let our_err = our_rng
            .call_method1("multinomial", (10_u64, pvals.clone()))
            .is_err();
        let np_err = np_rng.call_method1("multinomial", (10_u64, pvals)).is_err();
        assert!(our_err && np_err, "Both should reject negative pvals");
        Ok(())
    });
}

#[test]
fn multinomial_rejects_pval_greater_than_one() {
    with_fnp_and_numpy(|_py, module, numpy| {
        let our_rng = module.getattr("random")?.call_method0("default_rng")?;
        let np_rng = numpy.getattr("random")?.call_method0("default_rng")?;
        let pvals = vec![1.5, 0.3];
        let our_err = our_rng
            .call_method1("multinomial", (10_u64, pvals.clone()))
            .is_err();
        let np_err = np_rng.call_method1("multinomial", (10_u64, pvals)).is_err();
        assert!(our_err && np_err, "Both should reject pval > 1");
        Ok(())
    });
}

#[test]
fn multinomial_rejects_sum_pvals_minus_last_gt_one() {
    with_fnp_and_numpy(|_py, module, numpy| {
        let our_rng = module.getattr("random")?.call_method0("default_rng")?;
        let np_rng = numpy.getattr("random")?.call_method0("default_rng")?;
        // sum([:-1]) = 0.7 + 0.5 = 1.2 > 1.0
        let pvals = vec![0.7, 0.5, 0.1];
        let our_err = our_rng
            .call_method1("multinomial", (10_u64, pvals.clone()))
            .is_err();
        let np_err = np_rng.call_method1("multinomial", (10_u64, pvals)).is_err();
        assert!(our_err && np_err, "Both should reject sum(pvals[:-1]) > 1");
        Ok(())
    });
}

#[test]
fn default_rng_accepts_diverse_seed_types() {
    with_fnp_and_numpy(|py, module, numpy| {
        let our_random = module.getattr("random")?;
        let np_random = numpy.getattr("random")?;

        // 1. None seed
        let rng1 = our_random.call_method1("default_rng", (py.None(),))?;
        let _ = rng1.call_method0("random")?;

        // 2. Integer seed
        let rng2 = our_random.call_method1("default_rng", (12345_u64,))?;
        let val2 = rng2.call_method0("random")?.extract::<f64>()?;
        let np_rng2 = np_random.call_method1("default_rng", (12345_u64,))?;
        let np_val2 = np_rng2.call_method0("random")?.extract::<f64>()?;
        assert_eq!(
            val2.to_bits(),
            np_val2.to_bits(),
            "Integer seed must match numpy exactly"
        );

        // 3. fnp PCG64 BitGenerator object
        let pcg_cls = our_random.getattr("PCG64")?;
        let pcg_obj = pcg_cls.call1((12345_u64,))?;
        let rng3 = our_random.call_method1("default_rng", (&pcg_obj,))?;
        let val3 = rng3.call_method0("random")?.extract::<f64>()?;
        assert_eq!(
            val3.to_bits(),
            np_val2.to_bits(),
            "PCG64 BitGenerator seed must match"
        );

        // 4. NumPy upstream BitGenerator object
        let np_pcg_cls = np_random.getattr("PCG64")?;
        let np_pcg_obj = np_pcg_cls.call1((12345_u64,))?;
        let rng4 = our_random.call_method1("default_rng", (&np_pcg_obj,))?;
        let val4 = rng4.call_method0("random")?.extract::<f64>()?;
        assert_eq!(
            val4.to_bits(),
            np_val2.to_bits(),
            "NumPy PCG64 BitGenerator seed must match"
        );

        // 5. SeedSequence object
        let ss_cls = our_random.getattr("SeedSequence")?;
        let ss_obj = ss_cls.call1((12345_u64,))?;
        let rng5 = our_random.call_method1("default_rng", (&ss_obj,))?;
        let val5 = rng5.call_method0("random")?.extract::<f64>()?;
        assert_eq!(
            val5.to_bits(),
            np_val2.to_bits(),
            "SeedSequence seed must match"
        );

        // 6. Sequence of integers
        let seq = vec![123_u32, 456_u32, 789_u32];
        let rng6 = our_random.call_method1("default_rng", (seq.clone(),))?;
        let np_rng6 = np_random.call_method1("default_rng", (seq,))?;
        let val6 = rng6.call_method0("random")?.extract::<f64>()?;
        let np_val6 = np_rng6.call_method0("random")?.extract::<f64>()?;
        assert_eq!(
            val6.to_bits(),
            np_val6.to_bits(),
            "Sequence seed must match numpy"
        );

        // 7. Existing Generator (idempotent / returns generator)
        let rng7 = our_random.call_method1("default_rng", (&rng2,))?;
        let is_same = rng7.is(&rng2);
        assert!(
            is_same,
            "default_rng(generator) should preserve generator identity"
        );

        Ok(())
    });
}

/// NumPy's `next_uint32` buffers the high half of a 64-bit output in the BIT GENERATOR
/// (`has_uint32` / `uinteger`); only a state set, jump or advance clears it, and MT19937
/// draws 32 bits natively. fnp used to drop the half-word on every float/64-bit draw and on
/// MT19937 split a 64-bit word, so any interleaving of 32-bit bounded integers with another
/// draw diverged from NumPy (e.g. PCG64(123): int32 x3, random(2), int32 x5 gave
/// [333, 175, ...] instead of [53, 333, ...]) and `bit_generator.state` always reported
/// has_uint32=0 (deadlock-audit-rc0923-epic-71qy3.25). Single-call-from-fresh-seed checks
/// cannot see this; the sequence below interleaves every draw family on all five bit
/// generators and compares every output AND the full state dict against NumPy.
#[test]
fn interleaved_draws_keep_numpy_uint32_buffer_and_state_on_all_bit_generators() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
def norm(st):
    def f(v):
        if isinstance(v, dict): return {k: f(x) for k, x in v.items()}
        if isinstance(v, np.ndarray): return v.tolist()
        return v
    return f(st)
seq = [
 ("integers", (0, 100, 3), {"dtype": np.int32}), ("random", (2,), {}),
 ("integers", (0, 1000, 5), {"dtype": np.int32}), ("standard_normal", (3,), {}),
 ("integers", (0, 50000, 3), {"dtype": np.uint16}), ("normal", (1.0, 2.0, 2), {}),
 ("integers", (-100, 100, 5), {"dtype": np.int8}), ("exponential", (1.5, 2), {}),
 ("integers", (0, 255, 7), {"dtype": np.uint8}), ("random", (3,), {"dtype": np.float32}),
 ("uniform", (0.0, 5.0, 3), {}), ("bytes", (5,), {}), ("integers", (0, 7, 1), {"dtype": np.int32}),
 ("STATE_ROUNDTRIP", (), {}), ("integers", (0, 9, 3), {"dtype": np.int32}),
 ("gamma", (2.0, 1.0, 3), {}), ("integers", (0, 10**12, 2), {}), ("standard_exponential", (2,), {}),
 ("permutation", (7,), {}), ("integers", (0, 3, 3), {"dtype": np.uint32}), ("choice", (10, 3), {}),
 ("random", (5,), {"dtype": np.float32}), ("bytes", (3,), {}),
 ("random", (1 << 17,), {"dtype": np.float32}), ("bytes", ((1 << 18) + 4,), {}),
 ("integers", (0, 2**31, 2), {"dtype": np.int64}), ("integers", (0, 9, 1), {"dtype": np.int32}),
]
bad = []
for kind in ["PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"]:
    f = fnp.random.Generator(getattr(fnp.random, kind)(123))
    n = np.random.Generator(getattr(np.random, kind)(123))
    for i, (m, a, kw) in enumerate(seq):
        if m == "STATE_ROUNDTRIP":
            f.bit_generator.state = f.bit_generator.state
            n.bit_generator.state = n.bit_generator.state
        else:
            g = getattr(f, m)(*a, **kw); w = getattr(n, m)(*a, **kw)
            ga, wa = np.asarray(g), np.asarray(w)
            if type(g) is not type(w) or ga.dtype != wa.dtype or ga.tobytes() != wa.tobytes():
                bad.append(f"{kind} step{i} {m} draws differ"); break
        if norm(f.bit_generator.state) != norm(n.bit_generator.state):
            bad.append(f"{kind} step{i} {m} state differs"); break
result = (len(seq), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (steps, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(steps, 27, "sequence length drifted");
        assert!(
            bad.is_empty(),
            "RNG stream/state diverged from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// Every Generator distribution, the legacy RandomState ones and the module-level
/// `random.<dist>` functions (bound methods of the global RandomState) used to declare
/// `f64`/`i64`/`u64` parameters, so ANY array-valued parameter raised
/// `TypeError: only 0-dimensional arrays can be converted to Python scalars`
/// (deadlock-audit-rc0923-epic-71qy3.6). Array-valued calls now run NumPy's own sampler on
/// this generator's exact state, so they must match NumPy bit-for-bit, leave the stream
/// where NumPy leaves it (checked by drawing again afterwards), and raise what NumPy raises.
#[test]
fn array_valued_distribution_parameters_match_numpy_stream() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
A = np.array([0.5, 1.0, 2.5]); B = np.array([[1.0], [3.0]])
P = np.array([0.2, 0.5, 0.7]); N = np.array([5, 10, 20])
gen_cases = {
 "normal": dict(loc=A, scale=B), "uniform": dict(low=A, high=B+5), "exponential": dict(scale=A),
 "gamma": dict(shape=A, scale=B), "beta": dict(a=A, b=B), "chisquare": dict(df=A+1),
 "f": dict(dfnum=A+1, dfden=B+1), "noncentral_chisquare": dict(df=A+1, nonc=B),
 "noncentral_f": dict(dfnum=A+1, dfden=B+1, nonc=A), "standard_gamma": dict(shape=A),
 "standard_t": dict(df=A+1), "vonmises": dict(mu=A, kappa=B), "pareto": dict(a=A),
 "weibull": dict(a=A), "power": dict(a=A), "laplace": dict(loc=A, scale=B), "gumbel": dict(loc=A, scale=B),
 "logistic": dict(loc=A, scale=B), "lognormal": dict(mean=A, sigma=B), "rayleigh": dict(scale=A),
 "wald": dict(mean=A, scale=B), "triangular": dict(left=A-1, mode=A, right=B+3),
 "binomial": dict(n=N, p=P), "negative_binomial": dict(n=N, p=P), "poisson": dict(lam=A),
 "zipf": dict(a=A+1.5), "geometric": dict(p=P), "hypergeometric": dict(ngood=N, nbad=N+1, nsample=N//2+1),
 "logseries": dict(p=P), "integers": dict(low=np.array([0, 5, 10]), high=np.array([[20], [40]])),
}
bad = []
def same(a, b):
    return type(a) is type(b) and np.shape(a) == np.shape(b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()
for name, kw in gen_cases.items():
    f = fnp.random.default_rng(7); n = np.random.default_rng(7)
    if not (same(getattr(f, name)(**kw), getattr(n, name)(**kw)) and same(f.random(3), n.random(3))):
        bad.append(f"Generator.{name}")
# edge cases that must behave exactly like NumPy (value or exception type)
edge = [
 ("normal loc=None", lambda r: r.normal(loc=None)), ("binomial n=-1", lambda r: r.binomial(-1, 0.5)),
 ("normal 1-elem array", lambda r: r.normal(loc=np.array([1.0]))), ("normal list loc", lambda r: r.normal(loc=[0, 1], size=(3, 2))),
 ("normal bad broadcast", lambda r: r.normal(loc=[0, 1], size=3)), ("integers bool", lambda r: r.integers(0, 2, 5, dtype=bool)),
 ("integers high=None", lambda r: r.integers(5, size=4)), ("binomial float n", lambda r: r.binomial(5.0, 0.5)),
]
for label, fn in edge:
    try: w = fn(np.random.default_rng(3)); we = None
    except Exception as e: w, we = None, type(e).__name__
    try: g = fn(fnp.random.default_rng(3)); ge = None
    except Exception as e: g, ge = None, type(e).__name__
    if we != ge or (we is None and not same(g, w)):
        bad.append(f"edge {label}: numpy={we} fnp={ge}")
rs_cases = [("normal", dict(loc=A, scale=B)), ("uniform", dict(low=A, high=B+5)), ("gamma", dict(shape=A, scale=B)),
            ("exponential", dict(scale=A)), ("triangular", dict(left=A-1, mode=A, right=B+3)),
            ("randint", dict(low=np.array([0, 5, 10]), high=np.array([[20], [40]]))), ("randint", dict(low=0, high=2, size=5, dtype=bool))]
for name, kw in rs_cases:
    f = fnp.random.RandomState(9); n = np.random.RandomState(9)
    # a scalar normal first leaves the legacy Gaussian cache populated; it must survive the delegated call
    ok = same(f.normal(), n.normal()) and same(getattr(f, name)(**kw), getattr(n, name)(**kw)) and same(f.normal(size=3), n.normal(size=3))
    if not ok:
        bad.append(f"RandomState.{name}")
np.random.seed(4); w = np.random.normal(loc=A, scale=B); fnp.random.seed(4); g = fnp.random.normal(loc=A, scale=B)
if not same(g, w):
    bad.append("module-level random.normal")
result = (len(gen_cases), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (count, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(count, 30, "distribution table drifted");
        assert!(
            bad.is_empty(),
            "array-valued parameters diverge from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// NumPy's signatures are `standard_normal(size=None, dtype=np.float64, out=None)` and
/// `standard_exponential(size=None, dtype=np.float64, method='zig', out=None)`. fnp declared
/// neither `dtype`, so the ordinary `rng.standard_normal(n, np.float32)` bound the dtype to
/// `out` and raised TypeError (found by running numpy's own test suite against fnp). Every
/// case must match NumPy's value bit-for-bit (or its exception type) and leave the stream
/// where NumPy leaves it. NumPy treats ANY method other than 'zig' as 'inv' for float64, so
/// "bogus" is a value case, not an error case.
#[test]
fn standard_normal_and_exponential_take_numpy_dtype_and_method_arguments() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
def same(a, b):
    return (type(a) is type(b) and np.shape(a) == np.shape(b)
            and np.asarray(a).dtype == np.asarray(b).dtype
            and np.asarray(a).tobytes() == np.asarray(b).tobytes())
cases = [
 ("normal f32 positional", lambda r: r.standard_normal(5, np.float32)),
 ("normal f32 keyword str", lambda r: r.standard_normal(size=4, dtype="float32")),
 ("normal f64 positional", lambda r: r.standard_normal(3, np.float64)),
 ("normal f32 out", lambda r: r.standard_normal(dtype=np.float32, out=np.empty(3, np.float32))),
 ("normal f32 scalar", lambda r: r.standard_normal(None, np.float32)),
 ("normal int dtype", lambda r: r.standard_normal(3, np.int32)),
 ("exp f32 positional", lambda r: r.standard_exponential(4, np.float32)),
 ("exp f32 inv", lambda r: r.standard_exponential(4, np.float32, "inv")),
 ("exp f64 inv positional", lambda r: r.standard_exponential(3, np.float64, "inv")),
 ("exp inv keyword", lambda r: r.standard_exponential(3, method="inv")),
 ("exp unknown method", lambda r: r.standard_exponential(3, np.float64, "bogus")),
 ("exp f32 out", lambda r: r.standard_exponential(dtype=np.float32, out=np.empty((2, 2), np.float32))),
]
bad = []
for label, fn in cases:
    f = fnp.random.default_rng(11); n = np.random.default_rng(11)
    try: w = fn(n); we = None
    except Exception as e: w, we = None, type(e).__name__
    try: g = fn(f); ge = None
    except Exception as e: g, ge = None, type(e).__name__
    if we != ge or (we is None and not same(g, w)) or not same(f.random(3), n.random(3)):
        bad.append(f"{label}: numpy={we} fnp={ge}")
result = (len(cases), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (count, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(count, 12, "case table drifted");
        assert!(
            bad.is_empty(),
            "standard_normal/standard_exponential dtype/method diverge from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// `jumped` is NumPy's parallel-streams recipe, so it must land exactly where NumPy lands.
/// fnp used a small per-kind stride: MT19937 did not move at all (a jumped generator REPLAYED
/// its parent's stream), and PCG64/PCG64DXSM/Philox jumped to states NumPy never produces.
/// `random_raw` on MT19937 spliced two 32-bit draws into each u64 where NumPy returns one
/// draw per element. Compares full state dicts and the raw stream after jumping, from fresh
/// and mid-stream states; SFC64 has no `jumped` in NumPy and must raise AttributeError.
#[test]
fn jumped_and_random_raw_match_numpy_for_every_bit_generator() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
def same_state(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    return np.array_equal(np.asarray(a), np.asarray(b))
bad = []
for kind in ("MT19937", "PCG64", "PCG64DXSM", "Philox"):
    for seed, warmup, jumps in ((1, 0, 1), (7, 3, 1), (12345, 5, 2), (99, 1, 3)):
        f, n = getattr(fnp.random, kind)(seed), getattr(np.random, kind)(seed)
        if not np.array_equal(f.random_raw(warmup + 1), n.random_raw(warmup + 1)):
            bad.append(f"{kind}({seed}).random_raw({warmup + 1})")
        fj, nj = f.jumped(jumps), n.jumped(jumps)
        if not same_state(fj.state, nj.state):
            bad.append(f"{kind}({seed}) after {warmup + 1} draws .jumped({jumps}).state")
        if not np.array_equal(fj.random_raw(5), nj.random_raw(5)):
            bad.append(f"{kind}({seed}).jumped({jumps}).random_raw(5)")
        if same_state(fj.state, f.state):
            bad.append(f"{kind}({seed}).jumped({jumps}) did not move")
    g, h = fnp.random.Generator(getattr(fnp.random, kind)(3).jumped()), np.random.Generator(getattr(np.random, kind)(3).jumped())
    if not np.array_equal(g.random(4), h.random(4)):
        bad.append(f"Generator({kind}(3).jumped()).random")
try:
    fnp.random.SFC64(1).jumped()
    bad.append("SFC64.jumped did not raise")
except AttributeError:
    pass
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "jumped/random_raw diverge from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// RNG objects must survive `pickle` and `copy.deepcopy` mid-stream (multiprocessing,
/// joblib and checkpointing all pickle generators). The classes reported module `builtins`,
/// so `pickle.dumps` failed for Generator, every bit generator and SeedSequence, and
/// RandomState had no reduce at all. Each object is advanced first so the hidden state
/// matters - a Generator with a buffered uint32, a RandomState with a cached Gaussian, a
/// SeedSequence that has spawned - and each clone must continue the ORIGINAL's stream.
#[test]
fn rng_objects_pickle_and_deepcopy_mid_stream() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
import copy, pickle, sys
# pickle finds a class through its module: a real install imports `fnp_python`, but this
# harness builds the module in-process, so register it the way an import would.
sys.modules[fnp.__name__] = fnp
bad = []
def check(label, obj, draw):
    try:
        snap = pickle.dumps(obj)
        deep = copy.deepcopy(obj)
    except Exception as exc:
        bad.append(f"{label}: {type(exc).__name__}: {exc}")
        return
    expected = draw(obj)
    for how, clone in (("pickle", pickle.loads(snap)), ("deepcopy", deep)):
        if type(clone) is not type(obj):
            bad.append(f"{label} {how}: type {type(clone).__name__}")
        elif not np.array_equal(draw(clone), expected):
            bad.append(f"{label} {how}: stream differs")
for kind in ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"):
    bg = getattr(fnp.random, kind)(11)
    bg.random_raw(3)
    check(kind, bg, lambda b: b.random_raw(4))
    g = fnp.random.Generator(getattr(fnp.random, kind)(5))
    g.integers(0, 10, size=3, dtype=np.int32)
    check(f"Generator({kind})", g, lambda r: np.concatenate([r.integers(0, 10, size=3, dtype=np.int32), r.random(3)]))
rs = fnp.random.RandomState(9)
rs.normal()
check("RandomState", rs, lambda r: r.normal(size=3))
ss = fnp.random.SeedSequence(5)
ss.spawn(2)
check("SeedSequence", ss, lambda s: np.concatenate([s.generate_state(4), [len(s.spawn(1)[0].spawn_key)]]))
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "RNG pickle/deepcopy round trips diverge: {bad:?}"
        );
        Ok(())
    });
}

/// numpy's Generator.multinomial broadcasts an ARRAY `n` against `pvals`, accepts N-D
/// `pvals`, and answers a negative `n` with `ValueError("n < 0")`. fnp declared `n: u64`
/// (TypeError / OverflowError) and flattened `pvals`. Values must match numpy bit-for-bit,
/// errors by type and message, and the stream must continue where numpy's does.
#[test]
fn multinomial_array_n_nd_pvals_and_negative_n_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
bad = []
cases = [
    ("array n", lambda r: r.multinomial([3, 4], [0.2, 0.8])),
    ("array n + size", lambda r: r.multinomial(np.array([5, 10]), [0.3, 0.7], size=(3, 2))),
    ("2-D pvals", lambda r: r.multinomial(5, [[0.2, 0.8], [0.5, 0.5]])),
    ("negative n", lambda r: r.multinomial(-1, [0.2, 0.8])),
    ("scalar n", lambda r: r.multinomial(7, [0.1, 0.2, 0.7], size=4)),
]
for label, fn in cases:
    f, n = fnp.random.default_rng(21), np.random.default_rng(21)
    try: w = fn(n); we = None
    except Exception as e: w, we = None, (type(e).__name__, str(e))
    try: g = fn(f); ge = None
    except Exception as e: g, ge = None, (type(e).__name__, str(e))
    if we != ge or (we is None and (g.dtype != w.dtype or g.shape != w.shape or not np.array_equal(g, w))):
        bad.append(f"{label}: numpy={we or w.shape} fnp={ge or g.shape}")
    elif not np.array_equal(f.random(3), n.random(3)):
        bad.append(f"{label}: stream diverged after the call")
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "multinomial broadcast/error surface diverges from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// numpy's Generator.dirichlet requires a 1-D `alpha` with no negative entry and switches to
/// a beta-variate stick-breaking sampler when `alpha.max() < 0.1`; negative_binomial rejects
/// `n <= 0`, `p` outside (0, 1] and a Poisson-overflowing `(1-p)/p * (n + 10 sqrt(n))`.
/// fnp flattened a 2-D `alpha` into a wrongly shaped result, drew different small-alpha and
/// NaN-alpha values, and returned a value for `negative_binomial(2**62, 0.1)` (numpy's own
/// test_dirichlet_bad_alpha / test_dirichlet_small_alpha /
/// test_negative_binomial_invalid_p_n_combination). Values bit-for-bit, errors by type and
/// message, stream continuity after each call.
#[test]
fn dirichlet_and_negative_binomial_validation_and_small_alpha_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
bad = []
cases = [
    ("dirichlet 2-D", lambda r: r.dirichlet([[5, 1]])),
    ("dirichlet 2-D array", lambda r: r.dirichlet(np.array([[5, 1], [1, 5]]))),
    ("dirichlet negative", lambda r: r.dirichlet(np.array([5.4e-01, -1.0e-16]))),
    ("dirichlet NaN", lambda r: r.dirichlet([1.0, np.nan])),
    ("dirichlet small alpha", lambda r: r.dirichlet([0.05, 0.02, 0.01], size=3)),
    ("dirichlet mixed alpha", lambda r: r.dirichlet([0.05, 0.5], size=2)),
    ("dirichlet plain", lambda r: r.dirichlet([1.0, 2.0, 3.0], size=2)),
    ("negative_binomial overflow", lambda r: r.negative_binomial(2**62, 0.1)),
    ("negative_binomial n <= 0", lambda r: r.negative_binomial(0, 0.5)),
    ("negative_binomial p NaN", lambda r: r.negative_binomial(5, np.nan)),
    ("negative_binomial plain", lambda r: r.negative_binomial(5, 0.3, size=4)),
]
for label, fn in cases:
    f, n = fnp.random.default_rng(5), np.random.default_rng(5)
    try: w = fn(n); we = None
    except Exception as e: w, we = None, (type(e).__name__, str(e))
    try: g = fn(f); ge = None
    except Exception as e: g, ge = None, (type(e).__name__, str(e))
    if we != ge or (we is None and (np.shape(g) != np.shape(w) or np.asarray(g).tobytes() != np.asarray(w).tobytes())):
        bad.append(f"{label}: numpy={we or np.shape(w)} fnp={ge or np.shape(g)}")
    elif not np.array_equal(f.random(3), n.random(3)):
        bad.append(f"{label}: stream diverged after the call")
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "dirichlet/negative_binomial diverge from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// numpy's legacy RandomState takes an int in [0, 2**32) (`init_genrand`) or a 1-d integer
/// array/sequence (`init_by_array`), and raises ValueError/TypeError with its own messages for
/// negative, oversized, empty, 2-d and float seeds. fnp's constructor was `seed: u64`, so
/// `RandomState([1, 2, 3])` or `RandomState(range(4))` was a TypeError and `RandomState(-1)` an
/// OverflowError (numpy's own TestSeed). Both the constructor and `seed()` must match numpy's
/// stream bit-for-bit, and its exception type and message.
#[test]
fn random_state_accepts_numpys_seed_forms() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
bad = []
seeds = [
    ("int", 12345), ("array", np.array([1, 2, 3])), ("list", [1, 2, 3, 4]), ("range", range(4)),
    ("uint32 array", np.arange(10, dtype=np.uint32)), ("0-d array", np.array(7)),
    ("MT19937", "mt"), ("None", None),
    ("negative", -1), ("too large", 2**32), ("2-d", [[1, 2], [3, 4]]), ("empty", []),
    ("float", 1.5), ("negative in array", [1, -2]),
]
def make(mod, seed, via):
    if isinstance(seed, str):
        seed = mod.random.MT19937(99)
    if via == "ctor":
        return mod.random.RandomState(seed)
    rs = mod.random.RandomState(0)
    rs.seed(seed)
    return rs
for label, seed in seeds:
    for via in ("ctor", "seed()"):
        if label == "MT19937" and via == "seed()":
            continue
        try: w = make(np, seed, via); we = None
        except Exception as e: w, we = None, (type(e).__name__, str(e))
        try: g = make(fnp, seed, via); ge = None
        except Exception as e: g, ge = None, (type(e).__name__, str(e))
        if we != ge:
            bad.append(f"{label} via {via}: numpy={we} fnp={ge}")
        elif we is None and label != "None":
            if not (np.array_equal(g.randint(0, 2**31, 5), w.randint(0, 2**31, 5))
                    and np.array_equal(g.normal(size=3), w.normal(size=3))):
                bad.append(f"{label} via {via}: stream differs")
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "RandomState seed forms diverge from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// numpy's legacy `RandomState.randint` for every integer dtype and range, including a
/// near-full-width int64 range and the 8/16-bit dtypes: fnp raised "integer sample exceeds
/// int64" for `randint(iinfo(int64).min, iinfo(int64).max - 1, dtype=int64)` and drew DIFFERENT
/// values than numpy for int8/int16/uint8/uint16 (numpy buffers 32-bit draws there), found under
/// numpy's own test_multiarray::test_sort_int. Values bit-for-bit, then the stream.
#[test]
fn random_state_randint_matches_numpy_across_dtypes_and_full_ranges() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
bad = []
for dt in ("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"):
    ii = np.iinfo(dt)
    for label, lo, hi in (("full-1", ii.min, ii.max - 1), ("full", ii.min, ii.max), ("small", 0, 10)):
        f, n = fnp.random.RandomState(5), np.random.RandomState(5)
        try: w = n.randint(lo, hi, size=7, dtype=dt); we = None
        except Exception as e: w, we = None, type(e).__name__
        try: g = f.randint(lo, hi, size=7, dtype=dt); ge = None
        except Exception as e: g, ge = None, type(e).__name__
        if we != ge or (we is None and (g.dtype != w.dtype or not np.array_equal(g, w))):
            bad.append(f"{dt} {label}: numpy={we or w.tolist()} fnp={ge or (g.tolist() if g is not None else None)}")
        elif not np.array_equal(f.randint(0, 1000, 3), n.randint(0, 1000, 3)):
            bad.append(f"{dt} {label}: stream diverged after the call")
np.random.seed(11); w = np.random.randint(np.iinfo("l").min, np.iinfo("l").max - 1, size=5, dtype="l")
fnp.random.seed(11); g = fnp.random.randint(np.iinfo("l").min, np.iinfo("l").max - 1, size=5, dtype="l")
if not np.array_equal(g, w):
    bad.append("module-level randint full int64")
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "RandomState.randint diverges from numpy: {bad:?}"
        );
        Ok(())
    });
}

/// Bead rc0923 .6 acceptance: every Generator distribution in the method table, at 3 seeds, with
/// (a) scalar parameters, (b) a 1-D array parameter, (c) a 2-D (2, 1) parameter broadcast against
/// `size=(2, 3)`, and (d) an incompatible shape - a (3,) parameter with `size=(2,)` - must give
/// numpy's value byte-for-byte (type, dtype, shape, bytes) or numpy's exception type, and leave
/// the stream where numpy leaves it (checked by one more draw). The (2, 1)-against-size case is
/// the negative control for a sampler that draws per parameter column instead of in C order.
/// Every divergence is reported as `method form seed`.
#[test]
fn distribution_method_table_matches_numpy_across_param_shapes_and_seeds() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
# (method, first parameter, scalar value, 1-D values, other scalar kwargs)
table = [
 ("normal", "loc", 0.5, [0.5, 1.0, 2.5], {"scale": 2.0}),
 ("uniform", "low", 0.5, [0.0, 0.5, 1.0], {"high": 3.0}),
 ("exponential", "scale", 1.5, [0.5, 1.0, 2.5], {}),
 ("gamma", "shape", 1.5, [0.5, 1.0, 2.5], {"scale": 2.0}),
 ("beta", "a", 1.5, [0.5, 1.0, 2.5], {"b": 2.0}),
 ("chisquare", "df", 2.5, [1.5, 2.0, 3.5], {}),
 ("f", "dfnum", 2.5, [1.5, 2.0, 3.5], {"dfden": 4.0}),
 ("noncentral_chisquare", "df", 2.5, [1.5, 2.0, 3.5], {"nonc": 1.0}),
 ("noncentral_f", "dfnum", 2.5, [1.5, 2.0, 3.5], {"dfden": 4.0, "nonc": 1.0}),
 ("standard_gamma", "shape", 1.5, [0.5, 1.0, 2.5], {}),
 ("standard_t", "df", 2.5, [1.5, 2.0, 3.5], {}),
 ("vonmises", "mu", 0.5, [0.0, 0.5, 1.0], {"kappa": 1.5}),
 ("pareto", "a", 1.5, [0.5, 1.0, 2.5], {}),
 ("weibull", "a", 1.5, [0.5, 1.0, 2.5], {}),
 ("power", "a", 1.5, [0.5, 1.0, 2.5], {}),
 ("laplace", "loc", 0.5, [0.5, 1.0, 2.5], {"scale": 2.0}),
 ("gumbel", "loc", 0.5, [0.5, 1.0, 2.5], {"scale": 2.0}),
 ("logistic", "loc", 0.5, [0.5, 1.0, 2.5], {"scale": 2.0}),
 ("lognormal", "mean", 0.5, [0.5, 1.0, 2.5], {"sigma": 0.5}),
 ("rayleigh", "scale", 1.5, [0.5, 1.0, 2.5], {}),
 ("wald", "mean", 1.5, [0.5, 1.0, 2.5], {"scale": 2.0}),
 ("triangular", "left", -0.5, [-1.0, -0.5, 0.0], {"mode": 0.5, "right": 2.0}),
 ("binomial", "n", 10, [5, 10, 20], {"p": 0.4}),
 ("negative_binomial", "n", 10, [5, 10, 20], {"p": 0.4}),
 ("poisson", "lam", 3.5, [0.5, 3.0, 25.0], {}),
 ("zipf", "a", 2.5, [2.0, 2.5, 3.5], {}),
 ("geometric", "p", 0.4, [0.2, 0.5, 0.7], {}),
 ("hypergeometric", "ngood", 10, [5, 10, 20], {"nbad": 8, "nsample": 4}),
 ("logseries", "p", 0.4, [0.2, 0.5, 0.7], {}),
 ("integers", "low", 2, [0, 3, 7], {"high": 40}),
]
def same(a, b):
    return (type(a) is type(b) and np.shape(a) == np.shape(b)
            and np.asarray(a).dtype == np.asarray(b).dtype
            and np.asarray(a).tobytes() == np.asarray(b).tobytes())
def outcome(rng, name, kw):
    try:
        value = getattr(rng, name)(**kw)
        err = None
    except Exception as exc:
        value, err = None, type(exc).__name__
    return value, err, rng.random(2)
bad = []
count = 0
for name, first, scalar, one_d, others in table:
    column = np.array(one_d[:2]).reshape(2, 1)
    forms = {
        "scalar": dict(others, **{first: scalar}),
        "1-D": dict(others, **{first: np.array(one_d)}),
        "2-D(2,1) x size(2,3)": dict(others, size=(2, 3), **{first: column}),
        "incompatible (3,) x size(2,)": dict(others, size=(2,), **{first: np.array(one_d)}),
    }
    for form, kw in forms.items():
        for seed in (0, 7, 123):
            count += 1
            gv, ge, gnext = outcome(fnp.random.default_rng(seed), name, kw)
            wv, we, wnext = outcome(np.random.default_rng(seed), name, kw)
            if ge != we or (we is None and not same(gv, wv)) or not same(gnext, wnext):
                bad.append(f"{name} {form} seed={seed}: numpy_err={we} fnp_err={ge}")
result = (count, bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (count, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(count, 30 * 4 * 3, "method table or form set drifted");
        assert!(
            bad.is_empty(),
            "distribution cells diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Former DISCREPANCIES.md DISC-004 (multivariate_normal "Cholesky, not SVD") and DISC-005
/// (multivariate_hypergeometric "sequential draws") claimed seeded streams that differ from
/// numpy. At the Python surface both are seed-exact: every draw and the stream position after
/// it must match numpy. docs/DIVERGENCES.md cites this test as the evidence for retiring them.
#[test]
fn multivariate_distributions_are_seed_exact_with_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
cov = [[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 0.5]]
singular = [[1.0, 1.0], [1.0, 1.0]]
cells = []
for seed in (0, 11, 2024):
    for method in ("marginals", "count"):
        for colors, nsample, size in (([5, 10, 15], 12, 6), ([0, 3, 40, 2], 20, (2, 3)), ([7], 7, None)):
            kw = dict(size=size, method=method)
            cells.append((seed, "multivariate_hypergeometric", (colors, nsample), kw))
    cells.append((seed, "multivariate_normal", ([0.0, 1.0, -2.0], cov), dict(size=4)))
    cells.append((seed, "multivariate_normal", ([0.5, -0.5], singular), dict(size=(2, 2), method="svd")))
    cells.append((seed, "multivariate_normal", ([0.0, 1.0, -2.0], cov), dict(size=3, method="cholesky")))
def run(rng, name, args, kw):
    try:
        value, err = getattr(rng, name)(*args, **kw), None
    except Exception as exc:
        value, err = None, type(exc).__name__
    return value, err, rng.random(2)
bad = []
distinct = set()
for seed, name, args, kw in cells:
    gv, ge, gnext = run(fnp.random.default_rng(seed), name, args, kw)
    wv, we, wnext = run(np.random.default_rng(seed), name, args, kw)
    if we is None:
        distinct.add(np.asarray(wv).tobytes())
    same = (ge == we and np.asarray(gnext).tobytes() == wnext.tobytes()
            and (we is not None or (np.asarray(gv).dtype == wv.dtype
                                    and np.shape(gv) == wv.shape
                                    and np.asarray(gv).tobytes() == wv.tobytes())))
    if not same:
        bad.append(f"{name}{args} {kw} seed={seed}: numpy_err={we} fnp_err={ge}")
result = (len(cells), len(distinct), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (count, distinct, bad): (usize, usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(count, 3 * (2 * 3 + 3), "cell table drifted");
        // Negative control: the seeds and parameters must actually move the draws, or
        // byte equality above would be satisfied by a constant stream. The six
        // single-colour cells (colors=[7], nsample=7) are deterministic by construction and
        // collapse to one value; every other cell must be distinct.
        assert!(
            distinct >= count - 5,
            "only {distinct} distinct numpy draws across {count} cells"
        );
        assert!(
            bad.is_empty(),
            "multivariate draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Seed-exactness across the Generator surface (47 distribution calls incl. both branches of
/// gamma/binomial/poisson/hypergeometric/vonmises, plus choice/permutation/permuted/shuffle/
/// multinomial/dirichlet/bytes/spawn), RandomState's legacy methods, and every bit generator's
/// raw stream, jumped stream and SeedSequence state - byte-compared with numpy, with the stream
/// position after each Generator draw compared too. The rest of this file compares with
/// allclose, which is why two one-ulp divergences went unseen (bead .8): dirichlet divided by
/// the gamma sum where numpy multiplies by its reciprocal, and vonmises wrapped the angle with
/// rem_euclid where numpy folds |angle| with fmod (and bounds the kappa > 1e6 wrapped normal
/// with one conditional shift). vonmises(0.5, 4.0, size=1000) differed in 4 draws per seed.
#[test]
fn generator_randomstate_and_bit_generator_streams_are_seed_exact_with_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
GEN = [
    ("random", (), {}), ("random", (), {"dtype": np.float32}),
    ("integers", (0, 10), {}), ("integers", (-5, 2**40), {}), ("integers", (0, 256), {"dtype": np.uint8}),
    ("integers", (0, 7), {"endpoint": True, "dtype": np.int16}),
    ("standard_normal", (), {}), ("standard_normal", (), {"dtype": np.float32}),
    ("normal", (3.0, 2.5), {}), ("uniform", (-2.0, 5.0), {}), ("standard_exponential", (), {}),
    ("standard_exponential", (), {"method": "inv"}), ("exponential", (2.0,), {}),
    ("standard_gamma", (0.5,), {}), ("standard_gamma", (3.0,), {}), ("gamma", (2.0, 1.5), {}),
    ("beta", (0.3, 0.7), {}), ("beta", (2.0, 5.0), {}), ("chisquare", (3.0,), {}), ("f", (5.0, 7.0), {}),
    ("noncentral_chisquare", (3.0, 1.5), {}), ("noncentral_f", (5.0, 7.0, 0.5), {}),
    ("standard_t", (4.0,), {}), ("standard_cauchy", (), {}), ("laplace", (1.0, 2.0), {}),
    ("logistic", (0.5, 1.5), {}), ("lognormal", (0.2, 0.9), {}), ("gumbel", (0.0, 1.2), {}),
    ("weibull", (1.7,), {}), ("pareto", (3.0,), {}), ("power", (2.5,), {}), ("rayleigh", (1.5,), {}),
    ("wald", (1.0, 2.0), {}), ("vonmises", (0.5, 4.0), {}), ("vonmises", (-2.9, 50.0), {}),
    ("vonmises", (0.5, 2e6), {}), ("vonmises", (3.1, 1e-9), {}),
    ("triangular", (-1.0, 0.5, 2.0), {}), ("binomial", (10, 0.3), {}), ("binomial", (1000, 0.6), {}),
    ("negative_binomial", (5, 0.4), {}), ("poisson", (3.5,), {}), ("poisson", (150.0,), {}),
    ("geometric", (0.2,), {}), ("hypergeometric", (20, 30, 15), {}), ("hypergeometric", (2000, 3000, 500), {}),
    ("logseries", (0.7,), {}), ("zipf", (2.5,), {}),
]
EXTRA = [
    lambda g, n: g.choice(100, n), lambda g, n: g.choice(1000, min(n, 1000), replace=False),
    lambda g, n: g.choice(4, n, p=[0.1, 0.2, 0.3, 0.4]), lambda g, n: g.permutation(n),
    lambda g, n: g.permuted(np.arange(n)), lambda g, n: (lambda a: (g.shuffle(a), a)[1])(np.arange(n)),
    lambda g, n: g.multinomial(20, [0.1, 0.4, 0.5], n), lambda g, n: g.dirichlet([0.5, 1.0, 2.0], n),
    lambda g, n: g.dirichlet([5.0] * 6, n), lambda g, n: g.bytes(n),
]
LEGACY = [
    lambda r, n: r.rand(n), lambda r, n: r.randn(n), lambda r, n: r.randint(0, 100, n),
    lambda r, n: r.normal(1, 2, n), lambda r, n: r.standard_gamma(2.5, n), lambda r, n: r.beta(0.5, 0.5, n),
    lambda r, n: r.binomial(20, 0.3, n), lambda r, n: r.poisson(4.0, n), lambda r, n: r.choice(50, n),
    lambda r, n: r.permutation(n), lambda r, n: r.multinomial(10, [0.2, 0.3, 0.5], n),
    lambda r, n: r.hypergeometric(10, 20, 7, n), lambda r, n: r.zipf(3.0, n),
]
def same(a, b):
    if isinstance(b, bytes):
        return a == b
    a, b2 = np.asarray(a), np.asarray(b)
    return type(a) is type(b2) and a.dtype == b2.dtype and a.shape == b2.shape and a.tobytes() == b2.tobytes()
bad = []
cells = 0
distinct = set()
for seed in (0, 12345, 2**40 + 7):
    for size in (None, 1, 7, 1000):
        for name, args, kw in GEN:
            g1, g2 = fnp.random.default_rng(seed), np.random.default_rng(seed)
            r = getattr(g1, name)(*args, size=size, **kw)
            s = getattr(g2, name)(*args, size=size, **kw)
            cells += 1
            distinct.add(np.asarray(s).tobytes())
            if type(r) is not type(s) or not same(r, s) or not same(g1.random(2), g2.random(2)):
                bad.append(f"Generator.{name}{args}{kw} size={size} seed={seed}")
    for n in (1, 7, 500):
        for i, fn in enumerate(EXTRA):
            cells += 1
            if not same(fn(fnp.random.default_rng(seed), n), fn(np.random.default_rng(seed), n)):
                bad.append(f"Generator extra #{i} n={n} seed={seed}")
        for i, fn in enumerate(LEGACY):
            cells += 1
            if not same(fn(fnp.random.RandomState(seed % 2**32), n), fn(np.random.RandomState(seed % 2**32), n)):
                bad.append(f"RandomState #{i} n={n} seed={seed}")
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        b1, b2 = getattr(fnp.random, bg)(seed), getattr(np.random, bg)(seed)
        cells += 1
        if not same(b1.random_raw(64), b2.random_raw(64)):
            bad.append(f"{bg}.random_raw seed={seed}")
        if hasattr(np.random, bg) and bg != "SFC64":
            cells += 1
            if not same(b1.jumped(3).random_raw(8), b2.jumped(3).random_raw(8)):
                bad.append(f"{bg}.jumped seed={seed}")
    cells += 1
    if not same(fnp.random.SeedSequence(seed).generate_state(8), np.random.SeedSequence(seed).generate_state(8)):
        bad.append(f"SeedSequence seed={seed}")
result = (cells, len(distinct), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (cells, distinct, bad): (usize, usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(cells, 813, "cell table drifted");
        // Negative control: seeds, sizes and parameters must move the draws, or byte equality
        // would be satisfied by a constant stream (421 distinct under numpy 2.4.3; draws that
        // coincide are the size=None / size=1 pairs and degenerate parameters).
        assert!(
            distinct >= 400,
            "only {distinct} distinct numpy Generator draws across the table"
        );
        assert!(
            bad.is_empty(),
            "random streams diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// numpy's `advance(delta)` on PCG64, PCG64DXSM and Philox (bead .30): for seeds {0, 12345,
/// 2**40 + 7} and deltas {0, 1, 12345, 2**64 + 3, 2**127, -1} (and 2**200 on Philox's 256-bit
/// counter), `advance(d).random_raw(8)` must equal numpy's word for word, `advance` must return
/// the SAME object, and a uint32 buffered by `Generator.integers(..., dtype=uint32)` before an
/// advance must not leak after it. `delta` goes through numpy's own `delta & mask`, so a NumPy
/// integer is numpy's OverflowError and a float its TypeError. And the method SURFACE must be
/// numpy's: `hasattr(SFC64(0), "jumped")` and `hasattr(MT19937(0), "advance")` are False there
/// (fnp's shared pyclass used to give every generator `jumped`, and none of them `advance`).
#[test]
fn bit_generator_advance_matches_numpy_streams_and_surface() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
bad = []
cells = 0
for name in ("PCG64", "PCG64DXSM", "Philox"):
    deltas = [0, 1, 12345, 2**64 + 3, 2**127, -1] + ([2**200] if name == "Philox" else [])
    for seed in (0, 12345, 2**40 + 7):
        for d in deltas:
            ours, theirs = getattr(fnp.random, name)(seed), getattr(np.random, name)(seed)
            if ours.advance(d) is not ours:
                bad.append(f"{name}({seed}).advance({d}) did not return self")
            cells += 1
            if ours.random_raw(8).tolist() != theirs.advance(d).random_raw(8).tolist():
                bad.append(f"{name}({seed}).advance({d})")
        ours, theirs = getattr(fnp.random, name)(seed), getattr(np.random, name)(seed)
        og, tg = fnp.random.Generator(ours), np.random.Generator(theirs)
        first = (og.integers(0, 2**32, dtype=np.uint32), tg.integers(0, 2**32, dtype=np.uint32))
        ours.advance(5)
        theirs.advance(5)
        after = (og.integers(0, 2**32, dtype=np.uint32), tg.integers(0, 2**32, dtype=np.uint32))
        cells += 1
        if int(first[0]) != int(first[1]) or int(after[0]) != int(after[1]):
            bad.append(f"{name}({seed}) buffered uint32 across advance: {first} {after}")
    for d in (np.int64(5), 1.5, "5"):
        def outcome(module):
            try:
                getattr(module.random, name)(1).advance(d)
                return "ok"
            except Exception as ex:
                return type(ex).__name__
        cells += 1
        if outcome(fnp) != outcome(np):
            bad.append(f"{name}.advance({d!r}): fnp={outcome(fnp)} numpy={outcome(np)}")
for name in ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"):
    for attr in ("jumped", "advance"):
        cells += 1
        mine = hasattr(getattr(fnp.random, name)(0), attr)
        if mine != hasattr(getattr(np.random, name)(0), attr):
            bad.append(f"hasattr({name}(0), {attr!r}) = {mine}")
result = (cells, bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (cells, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(cells, 85, "cell table drifted");
        assert!(bad.is_empty(), "advance diverges from numpy: {bad:#?}");
        Ok(())
    });
}

/// Divergences numpy's own random test suites found through the drop-in harness (bead
/// rc0923 .8). Every cell compares fnp's full outcome with numpy's: value bytes, or the
/// exception type and message, plus the warnings raised. On the pre-fix build 58 of the 67
/// cells failed. Examples:
/// - `shuffle` of a list raised AttributeError (numpy shuffles any mutable sequence in place).
/// - `choice(n, p=float32_softmax)` raised "upper_bound must be > 0". numpy widens its sum
///   tolerance to the p dtype's sqrt(eps), and searches a normalized cdf.
/// - `integers(dtype='>i4')` and `random(dtype='>f8')` were accepted as native order.
/// - `default_rng(np.array([1, 2, 3]))` raised TypeError.
/// - `uniform(-1e308, 1e308)` drew infinities.
/// - `standard_gamma(dtype=float32)` was refused.
///
/// The `p32` cells are chosen so that draws land between the raw and the normalized cdf
/// boundary, which a raw-cumsum search gets wrong.
#[test]
fn generator_shuffle_choice_dtype_uniform_mvhg_and_seed_surfaces_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
import warnings

def outcome(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = call()
            if isinstance(value, np.ndarray):
                got = ("ok", value.dtype.str, value.shape, value.tobytes())
            elif isinstance(value, np.generic):
                got = ("ok", value.dtype.str, repr(value))
            else:
                got = ("ok", repr(value))
        except Exception as ex:
            got = (type(ex).__name__, str(ex))
    return got + (sorted((w.category.__name__, str(w.message)) for w in caught),)

def shuffled(m, x, **kw):
    m.random.default_rng(7).shuffle(x, **kw)
    return x

logits = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
softmax32 = np.exp(logits) / np.exp(logits).sum()
p32 = np.array([0.5, 0.4998], dtype=np.float32)
cases = {
    # shuffle: numpy's untyped path for any mutable sequence, same draws as the array path.
    "shuffle list": lambda m: shuffled(m, list(range(10))),
    "shuffle nested list": lambda m: shuffled(m, [[1, 2], [3, 4], [5, 6]]),
    "shuffle list then draw": lambda m: (lambda g: (g.shuffle(list(range(50))), g.integers(0, 1000, 5).tolist()))(m.random.default_rng(11)),
    "shuffle bytearray": lambda m: bytes(shuffled(m, bytearray(b"abcdef"))),
    "shuffle tuple": lambda m: shuffled(m, (1, 2, 3)),
    "shuffle list axis=1": lambda m: shuffled(m, [[1, 2], [3, 4]], axis=1),
    "shuffle dict warns": lambda m: shuffled(m, {0: "a", 1: "b", 2: "c"}),
    "shuffle int": lambda m: shuffled(m, 5),
    # choice: numpy's p checks, messages and float32/float16 tolerance; normalized cdf.
    "choice softmax32": lambda m: m.random.default_rng(1).choice(1000, size=50, p=softmax32),
    "choice softmax32 no replace": lambda m: m.random.default_rng(1).choice(1000, size=50, replace=False, p=softmax32),
    "choice p32 window 1e5": lambda m: m.random.default_rng(2).choice(2, size=100000, p=p32),
    "choice p32 size-1": lambda m: [int(m.random.default_rng(s).choice(2, p=p32)) for s in range(300)],
    "choice p16 array a": lambda m: m.random.default_rng(1).choice([7, 8, 9], size=20, p=np.array([0.33, 0.33, 0.33], dtype=np.float16)),
    "choice p nan": lambda m: m.random.default_rng(1).choice(3, p=[0.5, np.nan, 0.5]),
    "choice p inf -inf": lambda m: m.random.default_rng(1).choice(2, p=[np.inf, -np.inf]),
    "choice p negative": lambda m: m.random.default_rng(1).choice(3, p=[0.5, -0.1, 0.6]),
    "choice p sum": lambda m: m.random.default_rng(1).choice(3, p=[0.5, 0.1, 0.1]),
    "choice p 2-D": lambda m: m.random.default_rng(1).choice(4, p=[[0.25, 0.25], [0.25, 0.25]]),
    "choice p scalar": lambda m: m.random.default_rng(1).choice(3, p=1.0),
    "choice too big": lambda m: m.random.default_rng(1).choice(3, 4, replace=False),
    "choice array too big": lambda m: m.random.default_rng(1).choice([1, 2, 3], 4, replace=False),
    "choice fewer nonzero": lambda m: m.random.default_rng(1).choice(3, 3, replace=False, p=[0.5, 0.5, 0.0]),
    "choice empty a": lambda m: m.random.default_rng(1).choice([], 2),
    "choice float a": lambda m: m.random.default_rng(3).choice(5.0),
    "choice p ok f64": lambda m: m.random.default_rng(3).choice(5, 8, p=[0.1, 0.2, 0.3, 0.2, 0.2]),
    # dtypes: numpy's float32 standard_gamma; non-native byte orders refused like numpy.
    "standard_gamma f32": lambda m: m.random.default_rng(3).standard_gamma(1.0, size=4, dtype=np.float32),
    "standard_gamma f32 then draw": lambda m: (lambda g: (g.standard_gamma(0.5, 3, dtype=np.float32), g.random(2))[1])(m.random.default_rng(3)),
    "standard_gamma i4": lambda m: m.random.default_rng(3).standard_gamma(1.0, dtype=np.int32),
    "integers >i4": lambda m: m.random.default_rng(3).integers(0, 10, size=3, dtype=">i4"),
    "integers f8": lambda m: m.random.default_rng(3).integers(0, 5, dtype=np.float64),
    "randint f8": lambda m: m.random.RandomState(3).randint(0, 5, dtype=np.float64),
    "random >f8": lambda m: m.random.default_rng(3).random(3, dtype=">f8"),
    "random i4": lambda m: m.random.default_rng(3).random(3, dtype=np.int32),
    "standard_normal >f8": lambda m: m.random.default_rng(3).standard_normal(3, dtype=">f8"),
    "generate_state >u4": lambda m: m.random.SeedSequence(5).generate_state(2, dtype=">u4"),
    "generate_state None": lambda m: m.random.SeedSequence(5).generate_state(2, dtype=None),
    "generate_state u8": lambda m: m.random.SeedSequence(5).generate_state(2, dtype="u8"),
    # uniform: a non-finite range is OverflowError.
    "uniform huge range": lambda m: m.random.default_rng(3).uniform(-1e308, 1e308),
    "uniform inf": lambda m: m.random.default_rng(3).uniform(0, np.inf),
    "uniform nan": lambda m: m.random.default_rng(3).uniform(0, np.nan),
    "uniform negative range": lambda m: m.random.default_rng(3).uniform(1, 0),
    "legacy uniform inf": lambda m: m.random.RandomState(3).uniform(-np.inf, np.inf),
    "legacy uniform negative range": lambda m: m.random.RandomState(3).uniform(1, 0, 3),
    # multivariate_hypergeometric: numpy's colors / nsample validation.
    "mvhg negative color": lambda m: m.random.default_rng(3).multivariate_hypergeometric([3, -1], 2),
    "mvhg 2-D colors": lambda m: m.random.default_rng(3).multivariate_hypergeometric([[3, 4]], 2),
    "mvhg float colors": lambda m: m.random.default_rng(3).multivariate_hypergeometric([3.0, 4.0], 2),
    "mvhg empty colors": lambda m: m.random.default_rng(3).multivariate_hypergeometric([], 0, size=3),
    "mvhg nsample float": lambda m: m.random.default_rng(3).multivariate_hypergeometric([3, 4], 2.5),
    "mvhg nsample negative": lambda m: m.random.default_rng(3).multivariate_hypergeometric([3, 4], -1),
    "mvhg nsample > total": lambda m: m.random.default_rng(3).multivariate_hypergeometric([3, 4], 8),
    "mvhg marginals 1e9": lambda m: m.random.default_rng(3).multivariate_hypergeometric([10**9, 1], 1),
    "mvhg count": lambda m: m.random.default_rng(3).multivariate_hypergeometric([3, 4, 5], 6, size=(2, 2), method="count"),
    # seeds: numpy's _coerce_to_uint32_array and SeedSequence's entropy gate.
    "seed int64 array": lambda m: m.random.default_rng(np.array([1, 2, 3])).integers(0, 2**62, 4),
    "seed 2-D array": lambda m: m.random.default_rng(np.array([[1, 2], [3, 4]])).integers(0, 2**62, 4),
    "seed empty array": lambda m: m.random.default_rng(np.array([], dtype=np.int64)).integers(0, 2**62, 4),
    "seed uint64 array": lambda m: m.random.default_rng(np.array([2**63 + 5], dtype=np.uint64)).integers(0, 2**62, 4),
    "seed 0-d array": lambda m: m.random.default_rng(np.array(5)).integers(0, 2**62, 4),
    "seed negative array": lambda m: m.random.default_rng(np.array([1, -2])).integers(0, 2**62, 4),
    "seed float array": lambda m: m.random.default_rng(np.array([1.0, 2.0])).integers(0, 2**62, 4),
    "seed bool array": lambda m: m.random.default_rng(np.array([True, False])).integers(0, 2**62, 4),
    "MT19937 int8 array": lambda m: m.random.Generator(m.random.MT19937(np.array([1, 2], dtype=np.int8))).integers(0, 2**62, 4),
    "SeedSequence float": lambda m: m.random.SeedSequence(1.5).generate_state(2),
    "SeedSequence str": lambda m: m.random.SeedSequence("5").generate_state(2),
    "SeedSequence str list": lambda m: m.random.SeedSequence(["010", "0x10", "9"]).generate_state(2),
    "SeedSequence bad str": lambda m: m.random.SeedSequence(["x1"]).generate_state(2),
    "SeedSequence uint32 2-D": lambda m: m.random.SeedSequence(np.array([[1, 2], [3, 4]], dtype=np.uint32)).generate_state(2),
    "SeedSequence >u4": lambda m: m.random.SeedSequence(np.array([1, 2], dtype=">u4")).generate_state(2),
}
bad = []
for name, case in cases.items():
    ours, theirs = outcome(lambda: case(fnp)), outcome(lambda: case(np))
    if ours != theirs:
        bad.append(f"{name}: fnp={str(ours)[:160]} numpy={str(theirs)[:160]}")
result = (len(cases), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (cells, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(cells, 67, "cell table drifted");
        assert!(
            bad.is_empty(),
            "random surfaces diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Second round of numpy's own random suites through the drop-in harness (bead rc0923 .8).
/// Every cell compares fnp's full outcome with numpy's (MaskedArray data and mask; object
/// arrays by value). 37 of these 46 cells failed on 3d00b659. The failures included:
/// - `choice([None], size=())` returned the bare element instead of a 0-d array;
/// - `shuffle` of a MaskedArray left its mask behind;
/// - `randint(10)` returned np.int64 where numpy returns a Python int;
/// - `multivariate_hypergeometric(method='marginals')` left numpy's stream after the first
///   variate;
/// - the shuffle/permutation axis errors were plain ValueErrors instead of AxisError;
/// - `set_state(())` raised ValueError instead of IndexError.
#[test]
fn generator_and_random_state_round_two_surfaces_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
import warnings

def outcome(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = call()
            if isinstance(value, np.ma.MaskedArray):
                got = ("masked", value.dtype.str, value.data.tobytes(), np.ma.getmaskarray(value).tobytes())
            elif isinstance(value, np.ndarray) and value.dtype == object:
                got = ("ok", "O", value.shape, repr(value.tolist()))
            elif isinstance(value, np.ndarray):
                got = ("ok", value.dtype.str, value.shape, value.tobytes())
            elif isinstance(value, np.generic):
                got = ("ok", value.dtype.str, repr(value))
            else:
                got = ("ok", type(value).__name__, repr(value))
        except Exception as ex:
            got = (type(ex).__name__, str(ex))
    return got + (sorted((w.category.__name__, str(w.message)) for w in caught),)

def address_form(text):
    # `<name>(<bitgen>) at 0x<HEX>`: compare everything but the address digits themselves.
    head, _, address = text.partition(" at ")
    return (head, address[:2], address[2:] == address[2:].upper() and len(address) > 2)

def shuffled(m, x, **kw):
    m.random.default_rng(7).shuffle(x, **kw)
    return x

def masked(m):
    a = np.ma.masked_values(np.reshape(range(20), (5, 4)) % 3 - 1, -1)
    m.random.default_rng(4).shuffle(a)
    return a

def read_only():
    a = np.arange(5)
    a.flags.writeable = False
    return a

class ThrowingInteger(np.ndarray):
    def __int__(self):
        raise TypeError("no int")

obj_array = np.empty(1, dtype=object)
obj_array[0] = np.array([1, 2])
x32 = np.array([9.9e-01, 9.9e-01] + [1.0e-09] * 8, dtype=np.float32)
cases = {
    # choice: numpy's size=None / size=() tails.
    "choice int size=()": lambda m: m.random.default_rng(3).choice(5, ()),
    "choice array size=()": lambda m: m.random.default_rng(3).choice(np.arange(5) * 10, ()),
    "choice object size=()": lambda m: m.random.default_rng(3).choice([None], ()),
    "choice object scalar": lambda m: m.random.default_rng(3).choice([None]),
    "choice object array element": lambda m: m.random.default_rng(3).choice(obj_array),
    "choice p no-replace scalar": lambda m: m.random.default_rng(3).choice(2, replace=False, p=[0.1, 0.9]),
    "choice 2-D size=()": lambda m: m.random.default_rng(3).choice(np.arange(6).reshape(3, 2), ()),
    # shuffle / permutation: subclass writes, AxisError, read-only, numpy's int rule.
    "shuffle masked": lambda m: masked(m),
    "shuffle axis error": lambda m: shuffled(m, np.arange(10), axis=1),
    "shuffle read-only": lambda m: shuffled(m, read_only()),
    "shuffle 0-d": lambda m: shuffled(m, np.array(3)),
    "permutation str": lambda m: m.random.default_rng(3).permutation("abcd"),
    "permutation negative int": lambda m: m.random.default_rng(3).permutation(-3),
    "permutation 0-d array": lambda m: m.random.default_rng(3).permutation(np.array(5)),
    "permutation axis error": lambda m: m.random.default_rng(3).permutation(np.arange(9).reshape(3, 3), 3),
    "permutation np.int8": lambda m: m.random.default_rng(3).permutation(np.int8(6)),
    # integers / randint: zero size first, numpy's bounds messages, Python ints for dtype=int.
    "randint default scalar type": lambda m: m.random.RandomState(1).randint(10),
    "randint dtype=int": lambda m: m.random.RandomState(1).randint(0, 10, dtype=int),
    "randint dtype=None": lambda m: m.random.RandomState(1).randint(0, 10, dtype=None),
    "randint zero size": lambda m: m.random.RandomState(1).randint(0, 0, size=(3, 0, 4)),
    "randint low >= high": lambda m: m.random.RandomState(1).randint(5, 3),
    "randint high <= 0": lambda m: m.random.RandomState(1).randint(0),
    "integers high <= 0": lambda m: m.random.default_rng(1).integers(-2),
    "integers high < 0": lambda m: m.random.default_rng(1).integers(-2, endpoint=True),
    "integers low >= high": lambda m: m.random.default_rng(1).integers(5, 3),
    "integers low > high": lambda m: m.random.default_rng(1).integers(5, 3, endpoint=True),
    "integers zero size bad bounds": lambda m: m.random.default_rng(1).integers(5, 3, size=0),
    "integers dtype=int": lambda m: m.random.default_rng(1).integers(0, 10, dtype=int),
    "integers dtype=int endpoint": lambda m: m.random.default_rng(1).integers(-2**63, 2**63 - 1, dtype=int, endpoint=True),
    # multivariate_hypergeometric marginals: numpy's loop (remainder to the last color, complement).
    "mvhg marginals": lambda m: m.random.Generator(m.random.MT19937(8675309)).multivariate_hypergeometric([20, 30, 50], 50, size=5, method="marginals"),
    "mvhg marginals > half": lambda m: m.random.Generator(m.random.MT19937(8675309)).multivariate_hypergeometric([20, 30, 50], 60, size=3, method="marginals"),
    # multinomial: Kahan sum and numpy's float32 message.
    "multinomial float32 pvals": lambda m: m.random.Generator(m.random.MT19937(1432985819)).multinomial(1, x32 / x32.sum()),
    # constructors, attributes, reprs, state.
    "Generator(class)": lambda m: m.random.Generator(m.random.MT19937),
    "Generator(int)": lambda m: m.random.Generator(5),
    "Generator _poisson_lam_max": lambda m: m.random.default_rng(1)._poisson_lam_max,
    "RandomState _poisson_lam_max": lambda m: m.random.RandomState(1)._poisson_lam_max,
    "Generator repr": lambda m: address_form(repr(m.random.Generator(m.random.PCG64(1)))),
    "Generator str": lambda m: str(m.random.Generator(m.random.PCG64(1))),
    "RandomState repr": lambda m: address_form(repr(m.random.RandomState(1))),
    "RandomState str": lambda m: str(m.random.RandomState(1)),
    "set_state ()": lambda m: m.random.RandomState(1).set_state(()),
    "set_state short": lambda m: m.random.RandomState(1).set_state(("MT19937",)),
    "set_state list": lambda m: (lambda r: (r.set_state(list(np.random.RandomState(2).get_state())), r.random_sample(3))[1])(m.random.RandomState(1)),
    "set_state int": lambda m: m.random.RandomState(1).set_state(5),
    "set_state bad name": lambda m: m.random.RandomState(1).set_state(("PCG64", np.zeros(624, dtype=np.uint32), 0)),
    "hypergeometric throwing int": lambda m: m.random.default_rng(1).hypergeometric(np.array(1).view(ThrowingInteger), 1, 1),
}
bad = []
for name, case in cases.items():
    ours, theirs = outcome(lambda: case(fnp)), outcome(lambda: case(np))
    if ours != theirs:
        bad.append(f"{name}: fnp={str(ours)[:160]} numpy={str(theirs)[:160]}")
result = (len(cases), bad)
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let (cells, bad): (usize, Vec<String>) = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert_eq!(cells, 46, "cell table drifted");
        assert!(
            bad.is_empty(),
            "random surfaces diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The RNG objects under threads (bead rc0923 .8), as numpy's TestThread and ordinary
/// thread-pool code use them.
/// - Generator, bit generators and SeedSequence were `unsendable`, so a Generator built on
///   one thread and used on another raised PanicException.
/// - A RandomState or Generator SHARED by threads raised "RuntimeError: Already borrowed"
///   whenever one call released the GIL mid-method. That was 287 of 320 module-level
///   `np.random.*` calls from 8 threads.
/// - A `frompyfunc` object used from another thread panicked.
///
/// numpy serializes each object on its lock, so the shared RandomState must produce exactly
/// the serial stream. The re-entrant case has no numpy oracle: numpy's Lock deadlocks there,
/// and fnp must raise instead of hanging. The pre-fix build failed 9 of these checks.
#[test]
fn rng_objects_are_usable_and_serialized_across_threads() {
    with_fnp_and_numpy(|py, module, numpy| {
        let globals = PyDict::new(py);
        globals.set_item("fnp", &module)?;
        globals.set_item("np", &numpy)?;
        let code = std::ffi::CString::new(
            r#"
import threading
from concurrent.futures import ThreadPoolExecutor

bad = []

def on_threads(count, work):
    """Run work(i) on `count` threads; collect every exception, BaseException included."""
    errors = []
    def run(i):
        try:
            work(i)
        except BaseException as ex:
            errors.append(f"{type(ex).__name__}: {str(ex)[:80]}")
    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors

# 1. numpy's TestThread shape: one Generator per thread, all built on this thread.
for name, draw in (
    ("normal", lambda g: g.normal(size=20000)),
    ("exponential", lambda g: g.exponential(scale=np.ones((50, 400)))),
    ("multinomial", lambda g: g.multinomial(10, [1 / 6.0] * 6, size=5000)),
):
    outputs = {}
    for label, m in (("fnp", fnp), ("numpy", np)):
        gens = [m.random.Generator(m.random.MT19937(seed)) for seed in range(4)]
        out = [None] * 4
        def work(i, gens=gens, out=out):
            out[i] = draw(gens[i])
        errors = on_threads(4, work)
        if errors:
            bad.append(f"per-thread {name} ({label}): {errors[:2]}")
        outputs[label] = out
    if not all(o is not None and t is not None and np.array_equal(o, t)
               for o, t in zip(outputs["fnp"], outputs["numpy"])):
        bad.append(f"per-thread {name}: values differ from numpy")

# 2. ONE RandomState shared by 8 threads. numpy serializes every call on its lock, so none
#    fails, and with fixed-consumption draws the final state and the multiset of values are
#    exactly those of the same calls made serially.
calls, per_call = 8 * 25, 1000
serial = np.random.RandomState(2024)
expected = np.sort(np.concatenate([serial.random_sample(per_call) for _ in range(calls)]))
shared = fnp.random.RandomState(2024)
chunks = []
chunks_lock = threading.Lock()
def work(i):
    for _ in range(25):
        chunk = shared.random_sample(per_call)
        with chunks_lock:
            chunks.append(chunk)
errors = on_threads(8, work)
if errors:
    bad.append(f"shared RandomState: {len(errors)} failures, e.g. {errors[:2]}")
elif not np.array_equal(np.sort(np.concatenate(chunks)), expected):
    bad.append("shared RandomState: the draws are not the serial stream")
else:
    ours, theirs = shared.get_state(), serial.get_state()
    if not (np.array_equal(ours[1], theirs[1]) and ours[2] == theirs[2]):
        bad.append("shared RandomState: final state differs from the serial one")

# 3. The module-level legacy functions (all bound to one RandomState) and a shared Generator,
#    mixing native and numpy-delegated methods: no call may fail.
rng = fnp.random.default_rng(7)
mixed = [
    lambda: fnp.random.rand(20000),
    lambda: fnp.random.normal(size=20000),
    lambda: fnp.random.randint(0, 100, 20000),
    lambda: fnp.random.gamma(2.0, size=20000),
    lambda: fnp.random.shuffle(np.arange(50000)),
    lambda: rng.normal(size=20000),
    lambda: rng.integers(0, 100, 20000),
    lambda: rng.standard_gamma(2.0, 20000, dtype=np.float32),
    lambda: rng.choice(1000, 2000, p=np.full(1000, 1e-3)),
    lambda: rng.permutation(50000),
]
def work(i):
    for j in range(20):
        mixed[(i + j) % len(mixed)]()
errors = on_threads(8, work)
if errors:
    bad.append(f"module functions / shared Generator: {len(errors)} failures, e.g. {errors[:2]}")

# 4. A frompyfunc object built here and called from other threads.
add_one = fnp.frompyfunc(lambda x: x + 1, 1, 1)
out = [None] * 4
def work(i):
    out[i] = add_one(np.arange(100) + i)
errors = on_threads(4, work)
if errors or any(o is None or o.tolist() != list(range(1 + i, 101 + i)) for i, o in enumerate(out)):
    bad.append(f"frompyfunc across threads: {errors[:2]}")

# 5. A call back into the RandomState from inside one of its own methods raises instead of
#    hanging (numpy's non-reentrant Lock would deadlock here, so there is no numpy oracle).
class Hostile(list):
    def __setitem__(self, index, value):
        reentrant.random_sample()
        super().__setitem__(index, value)
reentrant = fnp.random.RandomState(1)
try:
    reentrant.shuffle(Hostile(range(5)))
    bad.append("re-entrant call did not raise")
except RuntimeError as ex:
    if "already in use by the calling thread" not in str(ex):
        bad.append(f"re-entrant call raised the wrong RuntimeError: {ex}")
reentrant.random_sample()  # the lock was released
result = bad
"#,
        )
        .expect("script has no NUL");
        py.run(&code, Some(&globals), None)?;
        let bad: Vec<String> = globals
            .get_item("result")?
            .expect("script sets result")
            .extract()?;
        assert!(
            bad.is_empty(),
            "RNG objects misbehave across threads: {bad:#?}"
        );
        Ok(())
    });
}

/// Runs a sweep script with `np`/`fnp` bound and returns its `result = (cells, bad)`.
fn run_sweep(
    py: Python<'_>,
    module: &Bound<'_, PyModule>,
    numpy: &Bound<'_, PyModule>,
    code: &str,
) -> PyResult<(usize, Vec<String>)> {
    let globals = PyDict::new(py);
    globals.set_item("fnp", module)?;
    globals.set_item("np", numpy)?;
    let code = std::ffi::CString::new(code).expect("script has no NUL");
    py.run(&code, Some(&globals), None)?;
    globals
        .get_item("result")?
        .expect("script sets result")
        .extract()
}

/// Every legacy `np.random` distribution with a `size` parameter, 2000 draws each from the same
/// seed, compared BIT FOR BIT (the oracle unit tests in fnp-random allow 1e-12, which is how
/// these survived). Five legacy formulas were numpy's value rounded differently: `f` computed
/// (chi2n/dfnum)/(chi2d/dfden) instead of (chi2n*dfden)/(chi2d*dfnum) (925 of 2000 draws
/// differed), `pareto` used expm1 where legacy numpy uses exp(x)-1 (1174), `power` used U
/// where numpy uses 1-exp(-E) (12), `rayleigh` used sqrt(2*-log(1-U)) where numpy uses
/// sqrt(-2*log1p(-U)) (81), `standard_t` used z/sqrt(chi2/df) where numpy uses
/// sqrt(df/2)*z/sqrt(gamma) (893). 5 of the 37 distributions failed before the fix (numpy
/// 2.4.3 and 2.3.5); 0 after.
#[test]
fn legacy_random_state_distributions_are_bit_exact() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import inspect
SAMPLE = {
    "a": 1.7, "b": 2.0, "n": 10, "p": 0.3, "alpha": [1.0, 2.0], "mean": [0.0, 0.0],
    "cov": [[1.0, 0.0], [0.0, 1.0]], "pvals": [0.2, 0.8], "ngood": 5, "nbad": 7, "nsample": 3,
    "lam": 3.5, "df": 3.3, "dfnum": 2.5, "dfden": 3.5, "nonc": 1.2, "shape": 2.3, "scale": 1.4,
    "loc": 0.2, "low": 0.0, "high": 10.0, "kappa": 1.1, "mu": 0.3, "left": 0.0, "mode": 1.0,
    "right": 2.0, "sigma": 0.8,
}
SKIP = {"seed", "get_state", "set_state", "rand", "randn", "get_bit_generator", "set_bit_generator",
        "default_rng", "shuffle", "bytes", "permutation", "choice", "randint", "random_integers"}
N = 2000
cells, bad = 0, []
for fn in sorted(np.random.__all__):
    nf = getattr(np.random, fn, None)
    if fn in SKIP or not callable(nf) or isinstance(nf, type):
        continue
    try:
        params = inspect.signature(nf).parameters.values()
    except (TypeError, ValueError):
        continue
    required = [p for p in params if p.default is inspect.Parameter.empty and p.kind is p.POSITIONAL_OR_KEYWORD]
    if any(p.name not in SAMPLE for p in required) or "size" not in inspect.signature(nf).parameters:
        continue
    args = [SAMPLE[p.name] for p in required]
    outs = []
    for m in (fnp, np):
        m.random.seed(20260924)
        try:
            outs.append(np.asarray(getattr(m.random, fn)(*args, size=N)))
        except Exception as ex:
            outs.append(f"{type(ex).__name__}: {ex}")
    cells += 1
    ours, theirs = outs
    if isinstance(ours, str) or isinstance(theirs, str):
        if str(ours) != str(theirs):
            bad.append(f"{fn}: fnp={str(ours)[:80]} numpy={str(theirs)[:80]}")
        continue
    if ours.dtype != theirs.dtype or ours.shape != theirs.shape or ours.tobytes() != theirs.tobytes():
        diff = int((ours != theirs).sum()) if ours.shape == theirs.shape else -1
        bad.append(f"{fn}: {diff} of {theirs.size} values differ (dtype {ours.dtype} vs {theirs.dtype})")
result = (cells, bad)
"#,
        )?;
        assert!(
            cells >= 30,
            "the legacy sweep covered only {cells} distributions"
        );
        assert!(
            bad.is_empty(),
            "legacy distributions differ from numpy's bits: {bad:#?}"
        );
        Ok(())
    });
}

/// Every legacy `np.random` function called with its required arguments plus each optional
/// parameter passed EXPLICITLY at numpy's own default (and `None` where the default is not
/// None), seeded identically, compared by value bits, dtype and warnings (169 cells). The
/// argument handling matched before the fix; the 5 cells that failed were the `pareto`,
/// `rayleigh` and `standard_t` value bits fixed with `legacy_random_state_distributions_are_bit_exact`.
#[test]
fn legacy_random_functions_take_numpys_defaults_explicitly() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import inspect, warnings
SAMPLE = {
    "a": 5, "b": 2.0, "n": 10, "p": 0.5, "alpha": [1.0, 2.0], "mean": [0.0, 0.0],
    "cov": [[1.0, 0.0], [0.0, 1.0]], "pvals": [0.2, 0.8], "ngood": 5, "nbad": 5, "nsample": 3,
    "lam": 1.0, "df": 3.0, "dfnum": 2.0, "dfden": 3.0, "nonc": 1.0, "shape": 2.0, "scale": 1.0,
    "loc": 0.0, "x": list(range(5)), "low": 0, "high": 10, "kappa": 1.0, "mu": 0.0,
    "left": 0.0, "mode": 1.0, "right": 2.0, "sigma": 1.0, "length": 4, "seed": 3,
    "state": None,
}
SKIP = {"seed", "get_state", "set_state", "rand", "randn", "get_bit_generator",
        "set_bit_generator", "default_rng", "shuffle", "bytes"}

def outcome(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = call()
            a = np.asarray(r)
            got = ("ok", type(r).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as ex:
            got = (type(ex).__name__, str(ex)[:120])
    return got + (sorted({w.category.__name__ for w in caught}),)

def seeded(m, fn, args, kwargs):
    m.random.seed(1234)
    return getattr(m.random, fn)(*args, **kwargs)

cases = {}
for fn in sorted(np.random.__all__):
    nf = getattr(np.random, fn, None)
    if fn in SKIP or not callable(nf) or isinstance(nf, type):
        continue
    try:
        params = list(inspect.signature(nf).parameters.values())
    except (TypeError, ValueError):
        continue
    required = [p for p in params if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if any(p.name not in SAMPLE for p in required):
        continue
    args = [SAMPLE[p.name] for p in required]
    cases[f"{fn} required only"] = (fn, args, {})
    for p in params:
        if p.default is inspect.Parameter.empty or p.kind is p.VAR_KEYWORD:
            continue
        cases[f"{fn} {p.name}={p.default!r} explicit"] = (fn, args, {p.name: p.default})
        if p.default is not None:
            cases[f"{fn} {p.name}=None"] = (fn, args, {p.name: None})
    cases[f"{fn} size=(2,)"] = (fn, args, {"size": (2,)}) if any(p.name == "size" for p in params) else (fn, args, {})

bad = []
for name, (fn, args, kwargs) in cases.items():
    ours = outcome(lambda: seeded(fnp, fn, args, kwargs))
    theirs = outcome(lambda: seeded(np, fn, args, kwargs))
    if ours != theirs:
        bad.append(f"{name}: fnp={str(ours)[:140]} numpy={str(theirs)[:140]}")
result = (len(cases), bad)
"#,
        )?;
        assert!(
            cells >= 150,
            "the defaults sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy random functions diverge with explicit defaults: {bad:#?}"
        );
        Ok(())
    });
}

/// Every `Generator` method called with its required arguments plus each optional parameter
/// passed EXPLICITLY at numpy's own default (and `None` where the default is not None), from
/// `default_rng(1234)`, compared by value bits, dtype and warnings (182 cells). numpy reads
/// `choice`'s `replace`/`shuffle` and `integers`' `endpoint` by TRUTHINESS, ignores `choice`'s
/// `axis` for an integer population, runs the inverse CDF for any `standard_exponential` method
/// other than 'zig' (None included), and raises its "Unsupported dtype" for an explicit
/// `integers(dtype=None)` before any bounds check. Typed PyO3 parameters raised TypeErrors for
/// all of them (and the ziggurat for `method=None`). 7 of the 182 cells failed before the fix
/// (numpy 2.4.3 and 2.3.5); 0 after.
#[test]
fn generator_methods_take_numpys_defaults_explicitly() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import inspect, warnings
SAMPLE = {
    "a": 5, "b": 2.0, "n": 10, "p": 0.5, "alpha": [1.0, 2.0], "mean": [0.0, 0.0],
    "cov": [[1.0, 0.0], [0.0, 1.0]], "pvals": [0.2, 0.8], "ngood": 5, "nbad": 5, "nsample": 3,
    "lam": 1.0, "df": 3.0, "dfnum": 2.0, "dfden": 3.0, "nonc": 1.0, "shape": 2.0, "scale": 1.0,
    "loc": 0.0, "x": list(range(5)), "low": 0, "high": 10, "kappa": 1.0, "mu": 0.0,
    "left": 0.0, "mode": 1.0, "right": 2.0, "sigma": 1.0, "length": 4, "seed": 3,
    "state": None,
}
SKIP = {"bytes", "spawn", "shuffle", "permuted"}


def outcome(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = call()
            a = np.asarray(r)
            got = ("ok", type(r).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as ex:
            got = (type(ex).__name__, str(ex)[:120])
    return got + (sorted({w.category.__name__ for w in caught}),)

def seeded(m, fn, args, kwargs):
    return getattr(m.random.default_rng(1234), fn)(*args, **kwargs)

cases = {}
for fn in sorted(n for n in dir(np.random.Generator) if not n.startswith("_")):
    nf = getattr(np.random.default_rng(0), fn, None)
    if fn in SKIP or not callable(nf) or isinstance(nf, type):
        continue
    try:
        params = list(inspect.signature(nf).parameters.values())
    except (TypeError, ValueError):
        continue
    required = [p for p in params if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if any(p.name not in SAMPLE for p in required):
        continue
    args = [SAMPLE[p.name] for p in required]
    cases[f"{fn} required only"] = (fn, args, {})
    for p in params:
        if p.default is inspect.Parameter.empty or p.kind is p.VAR_KEYWORD:
            continue
        cases[f"{fn} {p.name}={p.default!r} explicit"] = (fn, args, {p.name: p.default})
        if p.default is not None:
            cases[f"{fn} {p.name}=None"] = (fn, args, {p.name: None})
    cases[f"{fn} size=(2,)"] = (fn, args, {"size": (2,)}) if any(p.name == "size" for p in params) else (fn, args, {})

bad = []
for name, (fn, args, kwargs) in cases.items():
    ours = outcome(lambda: seeded(fnp, fn, args, kwargs))
    theirs = outcome(lambda: seeded(np, fn, args, kwargs))
    if ours != theirs:
        bad.append(f"{name}: fnp={str(ours)[:140]} numpy={str(theirs)[:140]}")
result = (len(cases), bad)
"#,
        )?;
        assert!(
            cells >= 150,
            "the Generator defaults sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator methods diverge with explicit defaults: {bad:#?}"
        );
        Ok(())
    });
}

/// The bit-generator surface numpy's own test_smoke/test_direct drive, cell by cell against
/// numpy: a state set or an `advance` through `generator.bit_generator` must stick (the getter
/// used to push the Generator's stale copy back over it), `random_raw(output=False)` advances by
/// `sum(size)` and returns None, `_benchmark` knows 'uint64'/'double' only, MT19937 takes the
/// legacy state tuple, `Philox(seed, counter, key)` builds numpy's state, a strided, read-only
/// or byte-swapped `out=` is refused, and an F-order one is filled in memory order. All 79 cells
/// diverged before the fix (numpy 2.4.3); 0 after, on 2.4.3 and 2.3.5.
#[test]
fn bit_generator_state_surface_matches_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
def norm(value):
    if isinstance(value, dict):
        return {k: norm(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(norm(v) for v in value)
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    return value

def outcome(call):
    try:
        return ("ok", norm(call()))
    except Exception as ex:
        return (type(ex).__name__, str(ex)[:100])

BITGENS = ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64")
def restored(m, name):
    g = m.random.Generator(getattr(m.random, name)(7))
    saved = g.bit_generator.state
    g.random(5)
    g.bit_generator.state = saved
    return g.bit_generator.state, g.random(3)
def advance_symmetry(m, name):
    g = m.random.Generator(getattr(m.random, name)(7))
    saved = g.bit_generator.state
    step = -0x9e3779b97f4a7c150000000000000000
    out = []
    for delta in (step, 2**128 + step, 10 * 2**128 + step):
        g.bit_generator.state = saved
        g.bit_generator.advance(delta)
        out.append(int(g.integers(1 << 30)))
    return out
def raw_then_state(m, name, size):
    bg = getattr(m.random, name)(11)
    return bg.random_raw(size, output=False), bg.state
def benchmark(m, name, *args):
    bg = getattr(m.random, name)(11)
    return bg._benchmark(*args), bg.state
def mt_tuple(m, make):
    bg = m.random.MT19937(3)
    bg.state = make(np)
    return bg.state, bg.random_raw(2)
def philox(m, *args, **kwargs):
    bg = m.random.Philox(*args, **kwargs)
    return bg.state, bg.random_raw(3)
def fill(m, method, out, *args):
    return getattr(m.random.default_rng(5), method)(*args, out=out)

cases = {}
for name in BITGENS:
    cases[f"{name} state restore"] = lambda m, name=name: restored(m, name)
    for size in (None, 3, (2, 3), 0):
        cases[f"{name} random_raw({size}, output=False)"] = lambda m, name=name, size=size: raw_then_state(m, name, size)
    for args in ((4,), (4, "double"), (1, "uint32"), (1, "int32")):
        cases[f"{name} _benchmark{args}"] = lambda m, name=name, args=args: benchmark(m, name, *args)
for name in ("PCG64", "PCG64DXSM", "Philox"):
    cases[f"{name} advance symmetry"] = lambda m, name=name: advance_symmetry(m, name)
key = np.random.MT19937(9).state["state"]["key"]
LEGACY = {
    "3-tuple": lambda n: ("MT19937", key, 17),
    "RandomState 5-tuple": lambda n: n.random.RandomState(4).get_state(),
    "wrong name": lambda n: ("PCG64", key, 17),
    "4-tuple": lambda n: ("MT19937", key, 17, 0),
}
for label, make in LEGACY.items():
    cases[f"MT19937 state = {label}"] = lambda m, make=make: mt_tuple(m, make)
PHILOX = {
    "counter int": ((3,), {"counter": 12345}),
    "counter max": ((3,), {"counter": 2**256 - 1}),
    "counter words": ((3,), {"counter": np.array([1, 2, 3, 4], dtype=np.uint64)}),
    "counter + seed": ((5,), {"counter": 7}),
    "key int": ((), {"key": 2**128 - 1}),
    "key words": ((), {"key": [5, 6]}),
    "key + counter": ((), {"key": 99, "counter": [0, 0, 0, 1]}),
    "seed and key": ((1, None, 1), {}),
    "key too big": ((None, None, 2**257 + 1), {}),
    "negative counter": ((), {"counter": -1}),
    "counter 3 words": ((), {"counter": [1, 2, 3]}),
}
for label, (args, kwargs) in PHILOX.items():
    cases[f"Philox {label}"] = lambda m, args=args, kwargs=kwargs: philox(m, *args, **kwargs)
swapped = np.empty(6, dtype=">f8")
readonly = np.empty(6)
readonly.flags.writeable = False
OUTS = {
    "strided": lambda: np.empty(12)[::2],
    "F-order": lambda: np.empty((3, 4), order="F"),
    "byte-swapped": lambda: swapped.copy(),
    "read-only": lambda: readonly,
}
for label, make in OUTS.items():
    for method, args in (("random", ()), ("standard_normal", ()), ("standard_exponential", ()),
                         ("standard_gamma", (2.0,))):
        cases[f"{method}(out={label})"] = lambda m, method=method, make=make, args=args: fill(m, method, make(), *args)

bad = []
for label, call in cases.items():
    ours, theirs = outcome(lambda: call(fnp)), outcome(lambda: call(np))
    if ours != theirs:
        bad.append(f"{label}: fnp={str(ours)[:160]} numpy={str(theirs)[:160]}")
result = (len(cases), bad)
"#,
        )?;
        assert!(
            cells >= 60,
            "the bit-generator sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "bit-generator state surface diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy `shuffle` / `permutation` / `choice` answer numpy bit for bit (the returned values,
/// the shuffled operand, and the MT19937 state afterwards) on the native routes - exact
/// writeable ndarrays and lists for `shuffle`, ints and exact ndarrays for `permutation`, the
/// unweighted cases of `choice` - and on every operand those routes hand back to numpy
/// (read-only, 0-d, tuples, masked, np.integer, `p=`, bad sizes, a too-large sample). Before
/// these were native, each call round-tripped the state through a fresh numpy RandomState:
/// `shuffle` of 4 items took 1.5 ms (3,756x numpy).
#[test]
fn legacy_shuffle_permutation_choice_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings

def norm(v):
    if isinstance(v, np.ndarray):
        return ("nd", type(v).__name__, v.dtype.str, v.shape, v.tobytes() if v.dtype != object else repr(v.tolist()))
    if isinstance(v, list):
        return ("list", repr(v))
    return (type(v).__name__, repr(v))

def outcome(m, seed, op, make, args, kwargs, module_level):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if module_level:
            m.random.seed(seed)
            target = m.random
        else:
            target = m.random.RandomState(seed)
        x = make()
        try:
            results = [norm(getattr(target, op)(x, *args, **kwargs)) for _ in range(2)]
        except Exception as ex:
            return (type(ex).__name__, str(ex)[:70])
        state = target.get_state()
    return (results, norm(x), state[2], state[1].tobytes(), sorted(c.category.__name__ for c in caught))

def readonly():
    a = np.arange(5.0)
    a.setflags(write=False)
    return a

OPERANDS = {
    "list10": lambda: list(range(10)), "list1": lambda: [5], "list0": lambda: [],
    "nested": lambda: [[1, 2], [3], [4, 5, 6]], "f8 1000": lambda: np.arange(1000.0),
    "i4": lambda: np.arange(37, dtype=np.int32), "2-D": lambda: np.arange(60.0).reshape(12, 5),
    "3-D": lambda: np.arange(120).reshape(4, 5, 6), "empty": lambda: np.empty(0),
    "empty 2-D": lambda: np.empty((0, 3)), "object": lambda: np.array(["x", 3, 2.5], dtype=object),
    "strided": lambda: np.arange(40.0)[::3], "F-order": lambda: np.asfortranarray(np.arange(20.0).reshape(4, 5)),
    "str": lambda: np.array(["a", "bb", "ccc", "d"]), "0-d": lambda: np.array(3.0), "tuple": lambda: (1, 2, 3),
    "readonly": readonly, "masked": lambda: np.ma.array([1, 2, 3, 4], mask=[0, 1, 0, 0]),
    "int7": lambda: 7, "int0": lambda: 0, "int-3": lambda: -3, "True": lambda: True,
    "np.int8": lambda: np.int8(4), "float": lambda: 2.5,
}
CHOICE = [
    ((), {}), ((5,), {}), ((), {"size": (2, 3)}), ((), {"size": ()}), ((), {"size": 0}),
    ((4, False), {}), ((), {"size": 10, "replace": False}), ((), {"size": 11, "replace": False}),
    ((), {"replace": False}), ((), {"p": [0.1, 0.2, 0.3, 0.2, 0.2]}), ((), {"p": None}),
    ((), {"size": 3.0}), ((), {"size": -1}), ((), {"shape": 3}), ((3, True, None), {}),
]
CHOICE_POPULATIONS = {
    "int10": lambda: 10, "int5": lambda: 5, "arr5": lambda: np.array([10.5, 20.5, 30.5, 40.5, 50.5]),
    "str3": lambda: np.array(["a", "bb", "ccc"]), "True": lambda: True, "zero": lambda: 0,
    "empty": lambda: np.array([]), "2-D": lambda: np.arange(6).reshape(2, 3), "list": lambda: [1, 2, 3],
    "huge": lambda: 2 ** 40, "np.int64": lambda: np.int64(5),
}
cases = []
for op in ("shuffle", "permutation"):
    for label, make in OPERANDS.items():
        cases.append((f"{op} {label}", op, make, (), {}))
for label, make in CHOICE_POPULATIONS.items():
    for args, kwargs in CHOICE:
        cases.append((f"choice {label} {args} {kwargs}", "choice", make, args, kwargs))
bad = []
for name, op, make, args, kwargs in cases:
    for module_level in (False, True):
        for seed in (0, 42):
            ours = outcome(fnp, seed, op, make, args, kwargs, module_level)
            theirs = outcome(np, seed, op, make, args, kwargs, module_level)
            if ours != theirs:
                bad.append(f"{name} module={module_level} seed={seed}: fnp={str(ours)[:120]} numpy={str(theirs)[:120]}")
result = (len(cases) * 4, bad)
"#,
        )?;
        assert!(
            cells >= 500,
            "the legacy shuffle/choice sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy shuffle/permutation/choice diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy `binomial` / `poisson` answer numpy bit for bit - values, and the MT19937 state and
/// Gaussian cache afterwards - on the native routes (a Python int `n >= 0` with a float `p` in
/// [0, 1]; a Python number `0 <= lam <= 1e15`) and on everything handed to numpy (arrays,
/// numpy scalars, out-of-range values with numpy's messages). The cases that decide
/// bit-exactness: legacy binomial draws one uniform even for `n == 0` or `p == 0`, where the
/// modern kernel returns early; and its inversion computes `(1-p)^n` as `exp(n * log(q))`, not
/// `exp(n * log1p(-p))` - the 5,000-draw cells straddle the inversion/BTPE split at
/// `n * p == 30` and `p` on both sides of 0.5. Each call used to round-trip the state through
/// numpy at ~1.1 ms (2,137x numpy for `binomial(10, .5)`).
#[test]
fn legacy_binomial_poisson_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings

def norm(v):
    if isinstance(v, np.ndarray):
        return ("nd", v.dtype.str, v.shape, v.tobytes())
    return (type(v).__name__, repr(v))

def outcome(m, seed, op, args, kwargs, module_level):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if module_level:
            m.random.seed(seed)
            target = m.random
        else:
            target = m.random.RandomState(seed)
        try:
            results = [norm(getattr(target, op)(*args, **kwargs)) for _ in range(2)]
        except Exception as ex:
            return (type(ex).__name__, str(ex)[:70])
        state = target.get_state()
    return (results, state[2], state[1].tobytes(), state[3], state[4], sorted(c.category.__name__ for c in caught))

cases = []
for n, p in [(10, 0.5), (0, 0.5), (100, 0.0), (0, 0.0), (5, 1.0), (0, 1.0), (30, 0.99), (60, 0.5),
             (61, 0.5), (1000, 0.3), (1000, 0.97), (7, 0.1), (300, 0.1), (301, 0.1), (29, 0.9),
             (2 ** 40, 0.3), (True, 0.5), (10, 1), (10, 0)]:
    for kwargs in ({}, {"size": 3}, {"size": (2, 3)}, {"size": ()}, {"size": 5000}):
        cases.append(("binomial", (n, p), kwargs))
for args, kwargs in [((-1, 0.5), {}), ((5, 1.5), {}), ((5, float("nan")), {}), ((2.7, 0.5), {}),
                     ((np.int64(5), 0.5), {}), ((5, np.float64(0.3)), {}), (([5, 6], 0.5), {}),
                     ((5, [0.1, 0.9]), {}), ((5, 0.5), {"size": -1}), ((5,), {}), ((5, 0.5, 3, 4), {})]:
    cases.append(("binomial", args, kwargs))
for lam in [0.0, 1e-3, 0.5, 5.0, 9.99, 10.0, 10.01, 50.0, 1e6, 3, True]:
    for kwargs in ({}, {"size": 4}, {"size": (3, 2)}, {"size": ()}, {"size": 5000}):
        cases.append(("poisson", (lam,), kwargs))
for args, kwargs in [((), {}), ((-1.0,), {}), ((float("nan"),), {}), ((1e19,), {}),
                     ((np.float64(2.0),), {}), (([1.0, 2.0],), {}), ((), {"lam": 4.0, "size": 2}),
                     ((3.0,), {"size": -2})]:
    cases.append(("poisson", args, kwargs))
bad = []
for op, args, kwargs in cases:
    for module_level in (False, True):
        for seed in (0, 99):
            ours = outcome(fnp, seed, op, args, kwargs, module_level)
            theirs = outcome(np, seed, op, args, kwargs, module_level)
            if ours != theirs:
                bad.append(f"{op}{args} {kwargs} module={module_level} seed={seed}: fnp={str(ours)[:120]} numpy={str(theirs)[:120]}")
result = (len(cases) * 4, bad)
"#,
        )?;
        assert!(
            cells >= 600,
            "the legacy binomial/poisson sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy binomial/poisson diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The legacy distributions ported from numpy's `legacy-distributions.c` (bead
/// `deadlock-audit-ijos9`: each call used to round-trip the MT19937 state through a numpy
/// RandomState at ~75 us, 23-123x numpy) answer numpy bit for bit - values, then the MT19937
/// state and Gaussian cache afterwards - both natively (finite Python-number parameters numpy
/// accepts) and on everything still handed to numpy (arrays, numpy scalars, NaN/inf, -0.0,
/// out-of-range values with numpy's messages). `multivariate_normal` is numpy's own Python-level
/// algorithm over the native standard_normal (numpy's svd / allclose / dot), with its
/// check_valid warn / raise / ignore and shape errors. The regimes are the kernels' own branches:
/// noncentral chi-square's `df > 1` Gaussian path and its `df <= 1` modern-Poisson path at a mean
/// either side of the PTRS switch at 10, vonmises below 1e-8 / 1e-5 and above, hypergeometric's
/// HYP (sample <= 10) and HRUA (sample > 10, including sample > population / 2), logseries near
/// p = 1, and a multinomial whose running `1 - sum` makes a conditional probability exceed 1
/// (numpy's kernel takes a negative-q branch there, so that operand must stay numpy's). Checked
/// with numpy's own Generator over the same MT19937 state: its modern kernels give a different
/// stream for noncentral_chisquare, noncentral_f, wald, negative_binomial, dirichlet,
/// hypergeometric (HYP, and HRUA at (5, 10, 11) / (200, 100, 290)) and vonmises at kappa = 1e7,
/// so reusing them fails here. logseries is NOT discriminated: numpy's modern `log1p`/`expm1`
/// kernel lands on the same integers at every p above, and legacy multinomial IS the modern one.
#[test]
fn legacy_distributions_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings

def norm(v):
    if isinstance(v, np.ndarray):
        return ("nd", v.dtype.str, v.shape, v.tobytes())
    return (type(v).__name__, repr(v))

def outcome(m, seed, op, args, kwargs, module_level):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if module_level:
            m.random.seed(seed)
            target = m.random
        else:
            target = m.random.RandomState(seed)
        target.standard_normal()  # leave a cached Gaussian for the kernels that consume it
        try:
            results = [norm(getattr(target, op)(*args, **kwargs)) for _ in range(2)]
        except Exception as ex:
            return (type(ex).__name__, str(ex)[:70])
        state = target.get_state()
    return (results, state[2], state[1].tobytes(), state[3], state[4], sorted(c.category.__name__ for c in caught))

nan, inf = float("nan"), float("inf")
native = {
    "noncentral_chisquare": [(3, 2), (0.5, 2.0), (1.0, 30.0), (0.2, 19.0), (3, 0), (0.2, 0.0), (5, 1e-10), (1e-3, 5)],
    "noncentral_f": [(3, 5, 2), (0.5, 0.5, 1), (1, 1, 0), (10, 20, 30), (0.3, 2, 25)],
    "wald": [(1, 1), (0.5, 3), (3, 0.5), (1e-3, 1e3), (1e3, 1e-3)],
    "vonmises": [(0, 1), (1, 1e-9), (0.5, 5e-6), (-2, 1e-5), (3, 50), (0, 1e7), (10, 0.0), (-10, 2), (True, 3)],
    "negative_binomial": [(5, 0.5), (1, 0.9), (0.5, 0.3), (10, 1.0), (100, 0.01), (3, 1)],
    "logseries": [(0.0,), (0.3,), (0.9,), (0.999,), (0.9999999,), (-0.0,), (1e-12,)],
    "hypergeometric": [(10, 5, 7), (100, 200, 50), (5, 10, 11), (200, 100, 290), (0, 10, 3), (10, 0, 3),
                       (1, 1, 2), (10 ** 6, 10 ** 6, 1000), (True, 5, 1), (7, 3, 10)],
    "dirichlet": [([1, 1, 1],), ([0.5, 2.0, 3.0],), ((0.1, 0.1),), (np.array([2.0, 3.0]),),
                  (np.array([1, 2, 3]),), ([1e-3] * 4,), ([5.0],), (np.array([0.5, 1.5], dtype=np.float32),)],
    "multinomial": [(10, [0.2, 0.3, 0.5]), (0, [0.5, 0.5]), (100, [1 / 6] * 6), (5, [1.0]), (20, [0.0, 1.0]),
                    (1000, np.array([0.1, 0.9])), (7, (0.3, 0.3, 0.4)), (10 ** 6, [0.25] * 4), (True, [0.5, 0.5]),
                    (10, [0.5, 0.6]), (10, [0.7, 0.3000000000001, 0.0])],
    "multivariate_normal": [([0, 0], [[1, 0], [0, 1]]), ([1.0, -2.0, 0.5], [[2, 0.3, 0.1], [0.3, 1, 0.2], [0.1, 0.2, 0.5]]),
                            ([0, 0], [[1, 2], [2, 1]]), (np.array([0.0]), np.array([[4.0]])),
                            ([0, 0], [[1, 2], [2, 1]], None, "raise"), ([0, 0], [[1, 2], [2, 1]], None, "ignore"),
                            ([0, 0], [[1, 0], [0, 1]], None, "bogus"), ([0, 0], [[1, 1e-9], [0, 1]], None, "raise", 1e-12)],
}
delegated = {
    "noncentral_chisquare": [(-1, 2), (0, 2), (3, -0.0), (3, -1), (3, nan), (nan, 2), (inf, 2), (3, [1, 2]),
                             (np.float64(3), 2), (3,)],
    "noncentral_f": [(0, 1, 1), (1, -1, 1), (1, 1, -0.0), (1, 1, nan), ([1, 2], 1, 1)],
    "wald": [(0, 1), (1, 0), (-1, 1), (nan, 1), (1, inf), ([1, 2], 1)],
    "vonmises": [(0, -0.0), (0, -1), (0, nan), (nan, 1), (inf, 1), (0, [1, 2]), (np.float64(0), 1)],
    "negative_binomial": [(0, 0.5), (5, 0), (5, 1.5), (5, nan), (np.float64(5), 0.5), ([1, 2], 0.5), (inf, 0.5)],
    "logseries": [(1.0,), (-0.1,), (nan,), ([0.1, 0.2],), (np.float64(0.5),)],
    "hypergeometric": [(5, 5, 11), (-1, 5, 1), (5, 5, 0), (5.0, 5, 1), (np.int64(5), 5, 2), ([5, 6], 5, 1),
                       (2 ** 63, 1, 1), (5, 5)],
    "dirichlet": [([0, 1],), ([-1, 1],), ([nan, 1],), ([inf, 1],), ([[1, 2]],), ([],), ([1j, 1],), ("ab",), (3,)],
    "multinomial": [(10, [0.6, 0.6, 0.1]), (-1, [0.5, 0.5]), (10, [1.5, -0.5]), (10, [nan, 1]), (10.0, [0.5, 0.5]),
                    (10, 0.5), (10, []), (np.int64(10), [0.5, 0.5]), (10, [[0.5, 0.5]])],
    "multivariate_normal": [([[0, 0]], [[1, 0], [0, 1]]), ([0, 0], [[1, 0, 0], [0, 1, 0]]), ([0, 0, 0], [[1, 0], [0, 1]]),
                            ([0, 0], [[nan, 0], [0, 1]]), ([0, 0],), (), ([0], [[1]], None, "warn", 1e-8, 5)],
}
cases = []
for op, params in native.items():
    for args in params:
        for kwargs in ({}, {"size": 3}, {"size": (2, 3)}, {"size": ()}, {"size": 2000}):
            cases.append((op, args, kwargs))
for op, params in delegated.items():
    for args in params:
        cases.append((op, args, {}))
    cases.append((op, native[op][0], {"size": -1}))
    cases.append((op, native[op][0], {"size": 2.5}))
cases.append(("wald", (), {"mean": 2.0, "scale": 3.0, "size": 2}))
cases.append(("hypergeometric", (10, 5), {"nsample": 4}))
cases.append(("multinomial", (), {"n": 4, "pvals": [0.5, 0.5], "size": (2,)}))
cases.append(("vonmises", (0, 1, 3, 4), {}))
cases.append(("multivariate_normal", (), {"mean": [0, 0], "cov": [[1, 0], [0, 1]], "size": (2,), "tol": 1e-6}))
cases.append(("multivariate_normal", ([0, 0],), {"cov": [[1, 0], [0, 1]], "bogus": 1}))
cases.append(("multivariate_normal", ([0, 0], [[1, 0], [0, 1]]), {"mean": [0, 0]}))
bad = []
for op, args, kwargs in cases:
    for module_level in (False, True):
        for seed in (0, 99):
            ours = outcome(fnp, seed, op, args, kwargs, module_level)
            theirs = outcome(np, seed, op, args, kwargs, module_level)
            if ours != theirs:
                bad.append(f"{op}{args} {kwargs} module={module_level} seed={seed}: fnp={str(ours)[:120]} numpy={str(theirs)[:120]}")
result = (len(cases) * 4, bad)
"#,
        )?;
        assert!(
            cells >= 1_600,
            "the legacy distribution sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy distributions diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// A bad `size` is numpy's error, word for word: numpy's fills allocate with `np.empty(size)`,
/// so "negative dimensions are not allowed", "expected a sequence of integers or a single
/// integer, got '2.5'", "'float' object cannot be interpreted as an integer", "array is too
/// big", "Maximum allowed dimension exceeded". fnp's size parser answered in its own words
/// ("RandomState.random_sample(size): negative dimensions are not allowed"). Valid unusual sizes
/// (numpy integers, an int array) must still draw.
#[test]
fn bad_sizes_raise_numpys_errors() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
def outcome(f):
    try:
        r = f()
        return ("ok", np.shape(r))
    except Exception as ex:
        return (type(ex).__name__, str(ex))

sizes = [-1, (2, -1), 2.5, "x", (2, 2.5), True, (True, 2), np.int64(3), np.array([2, 3]), (2 ** 40, 2 ** 40),
         2 ** 63, [2, 3], ()]
methods = {
    "RandomState.random_sample": lambda m, size: m.random.RandomState(0).random_sample(size),
    "RandomState.standard_normal": lambda m, size: m.random.RandomState(0).standard_normal(size),
    "RandomState.standard_exponential": lambda m, size: m.random.RandomState(0).standard_exponential(size),
    "RandomState.normal": lambda m, size: m.random.RandomState(0).normal(0.0, 1.0, size),
    "RandomState.gamma": lambda m, size: m.random.RandomState(0).gamma(2.0, 1.0, size),
    "module random_sample": lambda m, size: m.random.random_sample(size),
    "Generator.random": lambda m, size: m.random.default_rng(0).random(size),
    "Generator.standard_normal": lambda m, size: m.random.default_rng(0).standard_normal(size),
    "Generator.exponential": lambda m, size: m.random.default_rng(0).exponential(1.0, size),
}
bad = []
for label, f in methods.items():
    for size in sizes:
        ours, theirs = outcome(lambda: f(fnp, size)), outcome(lambda: f(np, size))
        if ours != theirs:
            bad.append(f"{label} size={size!r}: fnp={ours} numpy={theirs}")
result = (len(methods) * len(sizes), bad)
"#,
        )?;
        assert!(
            cells >= 100,
            "the bad-size sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "bad sizes must raise numpy's errors: {bad:#?}"
        );
        Ok(())
    });
}

/// `RandomState(bit_generator)` draws THROUGH the caller's object, as numpy's does (bead
/// `deadlock-audit-mv5a3`): `rs._bit_generator is bg`, a draw via either advances both, and
/// every legacy method - native (random_sample, gauss, randint's buffered 32-bit halves,
/// binomial, gamma, shuffle, ...) and delegated (vonmises, multivariate_normal) - gives numpy's
/// values over PCG64, PCG64DXSM, Philox and SFC64 as well as MT19937. Also numpy's
/// get_state (a dict and a RuntimeWarning off MT19937), seed (TypeError off MT19937),
/// set_state (Gaussian cache set before the bit generator's own "state must be for a PCG64 RNG"),
/// str, pickle over the same kind, the bit generators' own state-setter messages, a CLASS where
/// an instance belongs (ValueError), and the module-level seed / get_bit_generator /
/// set_bit_generator acting on THIS module's global RandomState. Before, fnp read a bit
/// generator as seed material ("Cannot cast scalar from dtype(O) to dtype(int64)"), its
/// `_bit_generator` was a detached copy, and get/set_bit_generator were numpy's functions acting
/// on numpy's singleton: 60 of these 69 cells failed on 34eca460.
#[test]
fn random_state_over_a_bit_generator_object_matches_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import pickle
import sys
import warnings

# pickle finds RandomState through `<module>.random`: a real install imports `fnp_python` and
# registers `fnp_python.random`, but this harness builds the module in-process, so register both
# the way an import would.
sys.modules.setdefault(fnp.__name__, fnp)
sys.modules.setdefault(fnp.__name__ + ".random", fnp.random)

def outcome(f):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            r = f()
            if isinstance(r, np.ndarray):
                r = ("nd", r.dtype.str, r.tobytes())
            elif isinstance(r, dict):
                r = repr(sorted((k, repr(v)) for k, v in r.items()))
            else:
                r = repr(r)
            got = ("ok", r)
        except Exception as ex:
            got = (type(ex).__name__, str(ex)[:80])
    return got + (sorted({w.category.__name__ for w in caught}),)

def over(m, name, seed=5):
    bg = getattr(m.random, name)(seed)
    return m.random.RandomState(bg), bg

def draws(rs):
    return [rs.random_sample(3), rs.standard_normal(3), rs.randint(0, 100, 5), rs.randint(0, 2 ** 40, 3),
            rs.standard_normal(), rs.tomaxint(2), rs.bytes(7), rs.binomial(10, 0.3, 4), rs.gamma(2.0, size=3),
            rs.noncentral_chisquare(3, 2, 3), rs.shuffle(list(range(9))), rs.permutation(8), rs.choice(10, 4),
            rs.vonmises(0, 1, 3), rs.multivariate_normal([0, 0], [[1, 0], [0, 1]], 2), rs.randint(0, 5, 3, dtype=np.uint8)]

cases = {}
for name in ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"):
    other = "PCG64" if name == "MT19937" else "MT19937"
    cases[f"{name} draws"] = lambda m, name=name: draws(over(m, name)[0])
    cases[f"{name} shared state"] = lambda m, name=name: (lambda rs, bg: (
        rs.random_sample(), bg.random_raw(), rs.random_sample(), rs._bit_generator is bg, bg.state))(*over(m, name))
    cases[f"{name} get_state"] = lambda m, name=name: over(m, name)[0].get_state()
    cases[f"{name} get_state legacy=False"] = lambda m, name=name: over(m, name)[0].get_state(legacy=False)
    cases[f"{name} seed"] = lambda m, name=name: (lambda rs: (rs.seed(3), rs.random_sample(2)))(over(m, name)[0])
    cases[f"{name} str"] = lambda m, name=name: str(over(m, name)[0])
    cases[f"{name} set MT tuple"] = lambda m, name=name: (lambda rs: (
        rs.standard_normal(), rs.set_state(m.random.RandomState(1).get_state()), rs.get_state(legacy=False)))(over(m, name)[0])
    cases[f"{name} set own dict"] = lambda m, name=name: (lambda rs, other_rs: (
        rs.set_state(other_rs.get_state(legacy=False)), rs.random_sample(4)))(over(m, name)[0], over(m, name, 9)[0])
    cases[f"{name} set missing keys"] = lambda m, name=name: over(m, name)[0].set_state({"bit_generator": name})
    cases[f"{name} pickle"] = lambda m, name=name: (lambda rs: (lambda r2: (
        type(r2._bit_generator).__name__, r2.random_sample(3), rs.random_sample(3)))(pickle.loads(pickle.dumps(rs))))(over(m, name)[0])
    cases[f"{name} state setter mismatch"] = lambda m, name=name, other=other: setattr(
        getattr(m.random, name)(0), "state", getattr(m.random, other)(1).state)
    cases[f"{name} state setter non-dict"] = lambda m, name=name: setattr(getattr(m.random, name)(0), "state", [1, 2])
    cases[f"{name} class"] = lambda m, name=name: m.random.RandomState(getattr(m.random, name))
cases["default _bit_generator shared"] = lambda m: (lambda rs: (lambda bg: (
    rs.random_sample(), bg.state["state"]["pos"], rs._bit_generator is bg, bg.random_raw(), rs.random_sample()))(rs._bit_generator))(m.random.RandomState(4))
cases["default_rng(rs) shares it"] = lambda m: (lambda rs: m.random.default_rng(rs).bit_generator is rs._bit_generator)(m.random.RandomState(4))
cases["seeded ints still seed"] = lambda m: m.random.RandomState([1, 2, 3]).random_sample(3)

def module_level(m):
    original = m.random.get_bit_generator()
    try:
        seen = [original is m.random.mtrand._rand._bit_generator]
        m.random.seed(98765)
        mt_values = m.random.randint(0, 2 ** 30, 10)
        bg = m.random.PCG64(0)
        m.random.set_bit_generator(bg)
        seen += [m.random.get_bit_generator() is bg, str(m.random.mtrand._rand)]
        seen.append(m.random.get_state(legacy=False))
        m.random.seed(98765)
        seen += [m.random.randint(0, 2 ** 30, 10), mt_values, bg.state]
        try:
            m.random.set_state(m.random.RandomState(0).get_state())
        except ValueError as ex:
            seen.append(str(ex))
        for bad_value in (m.random.MT19937, 3):
            try:
                m.random.set_bit_generator(bad_value)
            except Exception as ex:
                seen.append((type(ex).__name__, str(ex)))
        return seen
    finally:
        m.random.set_bit_generator(original)
cases["module seed / set_bit_generator / get_bit_generator"] = module_level

bad = []
for label, f in cases.items():
    ours, theirs = outcome(lambda: f(fnp)), outcome(lambda: f(np))
    if ours != theirs:
        bad.append(f"{label}: fnp={str(ours)[:150]} numpy={str(theirs)[:150]}")
result = (len(cases), bad)
"#,
        )?;
        assert!(
            cells >= 65,
            "the bit generator object sweep covered only {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "RandomState over a bit generator object diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// A bit generator's `seed_seq` is numpy's `_seed_seq` (numpy's test_direct::test_non_spawnable):
/// a seed that is an `ISeedSequence` - numpy's ABC, which callers register with - is used as is
/// and seeds through its own `generate_state`; `spawn` refuses a seed sequence that is not an
/// `ISpawnableSeedSequence` (None after legacy seeding or Philox `key=`) and otherwise builds
/// `type(self)(seed=child)`; `state =` and a dict `__setstate__` keep the seed sequence; the
/// `(state, seed_seq)` pickle restores it; `jumped()` gets a fresh one; and `spawn`'s count
/// converts as numpy's Cython `int` then `uint32_t` do. Before, fnp read such a seed as entropy
/// ("SeedSequence expects int or sequence of ints"), cleared `seed_seq` on every state set and
/// then spawned from the generator's state, and its SeedSequence was not an `ISeedSequence`:
/// 110 of these 137 cells failed on c417de69; 0 after on numpy 2.4.3 and 2.3.5. Not covered: a
/// `generate_state` that returns too FEW words, which numpy reads past the end of (its values
/// change run to run) and fnp refuses with ValueError.
#[test]
fn bit_generator_seed_sequence_protocol_matches_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import pickle
import sys
import types
from numpy.random.bit_generator import ISeedSequence, ISpawnableSeedSequence

# pickle finds classes through their modules: register fnp (built in-process by this harness)
# and a module for the fake seed sequences below.
sys.modules.setdefault(fnp.__name__, fnp)
sys.modules.setdefault(fnp.__name__ + ".random", fnp.random)

class Fake:
    def generate_state(self, n_words, dtype=np.uint32):
        return (np.arange(n_words, dtype=np.uint64) * 2654435761 + 7).astype(dtype)

class SpawnFake(Fake):
    def __init__(self, k=0):
        self.k = k
    def generate_state(self, n_words, dtype=np.uint32):
        return (np.arange(n_words, dtype=np.uint64) * 2654435761 + 7 + self.k).astype(dtype)
    def spawn(self, n):
        return [SpawnFake(self.k * 10 + i + 1) for i in range(n)]

fakes = types.ModuleType("fnp_seed_sequence_fakes")
sys.modules[fakes.__name__] = fakes
for cls in (Fake, SpawnFake):
    cls.__module__ = fakes.__name__
    setattr(fakes, cls.__name__, cls)
ISeedSequence.register(Fake)
ISpawnableSeedSequence.register(SpawnFake)

def ent(ss):
    return getattr(ss, "entropy", type(ss).__name__) if ss is not None else None

def outcome(f):
    try:
        r = f()
        if isinstance(r, np.ndarray):
            return ("ok", r.dtype.str, r.tolist())
        return ("ok", r)
    except Exception as ex:
        return (type(ex).__name__, str(ex))

cases = {}
for kind in ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"):
    K = lambda m, kind=kind: getattr(m.random, kind)
    cases[f"{kind} fake draws"] = lambda m, K=K: K(m)(Fake()).random_raw(4)
    cases[f"{kind} fake seed_seq identity"] = lambda m, K=K: (lambda f: K(m)(f).seed_seq is f)(Fake())
    cases[f"{kind} fake spawn"] = lambda m, K=K: K(m)(Fake()).spawn(2)
    cases[f"{kind} fake spawn 0"] = lambda m, K=K: K(m)(Fake()).spawn(0)
    cases[f"{kind} Generator(fake).spawn"] = lambda m, K=K: m.random.Generator(K(m)(Fake())).spawn(1)
    cases[f"{kind} spawnfake children"] = lambda m, K=K: [c.random_raw(2).tolist() for c in K(m)(SpawnFake()).spawn(3)]
    cases[f"{kind} spawnfake child seed_seqs"] = lambda m, K=K: [type(c.seed_seq).__name__ + str(c.seed_seq.k) for c in K(m)(SpawnFake()).spawn(2)]
    for arg in (-1, 2**32, -2**40, 2**70, 1.5, "2", True, np.int64(2), 0):
        cases[f"{kind} spawn {arg!r}"] = lambda m, K=K, arg=arg: len(K(m)(3).spawn(arg))
    cases[f"{kind} spawnfake spawn -1"] = lambda m, K=K: K(m)(SpawnFake()).spawn(-1)
    cases[f"{kind} fake spawn 2**32"] = lambda m, K=K: K(m)(Fake()).spawn(2**32)
    cases[f"{kind} restore keeps seed_seq"] = lambda m, K=K: (lambda b: (b.random_raw(3), setattr(b, "state", b.state), ent(b.seed_seq), [c.random_raw(1).tolist() for c in b.spawn(2)])[2:])(K(m)(5))
    cases[f"{kind} restore then spawn"] = lambda m, K=K: (lambda b, s: (b.random_raw(9), setattr(b, "state", s), [c.random_raw(2).tolist() for c in b.spawn(2)])[2])(*(lambda b: (b, b.state))(K(m)(7)))
    cases[f"{kind} pickle keeps seed_seq"] = lambda m, K=K: (lambda b: (ent(b.seed_seq), [c.random_raw(1).tolist() for c in b.spawn(1)]))(pickle.loads(pickle.dumps(K(m)(11))))
    cases[f"{kind} pickle fake"] = lambda m, K=K: (lambda b: (type(b.seed_seq).__name__, b.random_raw(2).tolist()))(pickle.loads(pickle.dumps(K(m)(SpawnFake(4)))))
    cases[f"{kind} setstate dict keeps"] = lambda m, K=K: (lambda b: (b.__setstate__(K(m)(3).state), ent(b.seed_seq))[1])(K(m)(9))
    cases[f"{kind} setstate pair None"] = lambda m, K=K: (lambda b: (b.__setstate__((K(m)(3).state, None)), b.seed_seq, outcome(lambda: b.spawn(1))[0])[1:])(K(m)(9))
    if kind != "SFC64":
        cases[f"{kind} jumped seed_seq fresh"] = lambda m, K=K: (lambda b: ent(b.jumped().seed_seq) != ent(b.seed_seq))(K(m)(13))
        cases[f"{kind} jumped draws"] = lambda m, K=K: K(m)(13).jumped().random_raw(2)
cases["legacy RandomState bit generator spawn"] = lambda m: m.random.RandomState(0)._bit_generator.spawn(2)
cases["legacy seed_seq"] = lambda m: m.random.RandomState(0)._bit_generator.seed_seq
cases["Philox key spawn"] = lambda m: m.random.Philox(key=5).spawn(1)
cases["Philox key seed_seq"] = lambda m: m.random.Philox(key=5).seed_seq
cases["SeedSequence is an ISpawnableSeedSequence"] = lambda m: isinstance(m.random.SeedSequence(1), ISpawnableSeedSequence)
cases["SeedSequence spawn -1"] = lambda m: m.random.SeedSequence(1).spawn(-1)
cases["default_rng(fake).random"] = lambda m: m.random.default_rng(Fake()).random(3)
cases["default_rng(spawnfake).spawn"] = lambda m: [g.random(2).tolist() for g in m.random.default_rng(SpawnFake()).spawn(2)]
cases["own SeedSequence kept as seed_seq"] = lambda m: (lambda s: m.random.PCG64(s).seed_seq is s)(m.random.SeedSequence(3))

bad = []
for label, f in cases.items():
    ours, theirs = outcome(lambda: f(fnp)), outcome(lambda: f(np))
    if ours != theirs:
        bad.append(f"{label}: fnp={str(ours)[:150]} numpy={str(theirs)[:150]}")
result = (len(cases), bad)
"#,
        )?;
        assert_eq!(cells, 137, "the seed sequence sweep's cell table drifted");
        assert!(
            bad.is_empty(),
            "bit generator seed sequences diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Strict mode spawns any number of children, as numpy does (its loop index is a uint32_t):
/// `SeedSequence(1).spawn(5000)` and `PCG64(1).spawn(5000)` must equal numpy's children - spawn
/// keys, states and first draws - and the lineage must continue past them. Before
/// deadlock-audit-r8eqg both raised ValueError "seed sequence spawn contract violated": the
/// packet-007 budget of 4096 children per call applied in every mode. (Hardened mode keeps it:
/// conformance_runtime_mode.)
#[test]
fn seed_sequence_spawns_past_the_packet_budget_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
def outcome(f):
    try:
        return ("ok", f())
    except Exception as exc:
        return ("raised", type(exc).__name__)

def children_of(m, n):
    ss = m.random.SeedSequence(1)
    kids = ss.spawn(n)
    more = ss.spawn(2)
    return (len(kids), [tuple(k.spawn_key) for k in kids[::997]] + [tuple(kids[-1].spawn_key)],
            kids[-1].generate_state(4).tolist(), [tuple(k.spawn_key) for k in more],
            ss.n_children_spawned)

def generators_of(m, n):
    gens = m.random.PCG64(1).spawn(n)
    return (len(gens), [m.random.Generator(g).integers(0, 2**62, 3).tolist() for g in gens[::1231]],
            m.random.Generator(gens[-1]).random(2).tolist())

cells = 0
bad = []
for n in (4096, 4097, 5000):
    for label, f in (("SeedSequence.spawn", children_of), ("PCG64.spawn", generators_of)):
        cells += 1
        ours, theirs = outcome(lambda: f(fnp, n)), outcome(lambda: f(np, n))
        if ours != theirs:
            bad.append(f"{label}({n}): fnp={str(ours)[:160]} numpy={str(theirs)[:160]}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 6, "the spawn-count cell table drifted");
        assert!(
            bad.is_empty(),
            "strict-mode spawn must match numpy past the packet-007 budget: {bad:#?}"
        );
        Ok(())
    });
}

/// numpy pickles its random objects through `numpy.random._pickle`: a bit generator reduces to
/// `__bit_generator_ctor(type(self))` plus `(state, seed_seq)`, a Generator to
/// `__generator_ctor(bit_generator)` with no state (a dict state is the pre-2.0 legacy path), a
/// RandomState to `__randomstate_ctor(bit_generator)` plus its state, and each constructor also
/// takes a bit generator's NAME, which is how an old pickle loads (numpy's
/// test_generator_ctor_old_style_pickle / test_randomstate_ctor_old_style_pickle). fnp reduced to
/// its classes - a 2-tuple for Generator - and had no `_pickle`: 40 of these 62 cells failed on
/// d7dfb568.
#[test]
fn random_objects_pickle_through_numpys_constructors() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import copy
import pickle
import sys

# pickle finds classes and functions through their modules: a real install imports `fnp_python`,
# but this harness builds the module in-process, so register it the way an import would.
sys.modules.setdefault(fnp.__name__, fnp)
sys.modules.setdefault(fnp.__name__ + ".random", fnp.random)

def outcome(f):
    try:
        r = f()
        if isinstance(r, np.ndarray):
            return ("ok", r.dtype.str, r.tolist())
        return ("ok", r)
    except Exception as ex:
        return (type(ex).__name__, str(ex))

cases = {}
for kind in ("MT19937", "PCG64", "PCG64DXSM", "Philox", "SFC64"):
    K = lambda m, kind=kind: getattr(m.random, kind)
    cases[f"{kind} reduce shape"] = lambda m, K=K: (lambda r: (len(r), r[0].__name__, [x.__name__ for x in r[1]], len(r[2])))(K(m)(1).__reduce__())
    cases[f"{kind} ctor by name"] = lambda m, K=K, kind=kind: type(K(m)(1).__reduce__()[0](kind)).__name__
    cases[f"{kind} ctor unknown"] = lambda m, K=K: K(m)(1).__reduce__()[0]("Nope")
    cases[f"{kind} pickle draws"] = lambda m, K=K: (lambda b: (b.random_raw(2), pickle.loads(pickle.dumps(b)).random_raw(3).tolist()))(K(m)(4))[1]
    cases[f"Generator({kind}) reduce shape"] = lambda m, K=K: (lambda r: (len(r), r[0].__name__, type(r[1][0]).__name__, r[2]))(m.random.Generator(K(m)(0)).__reduce__())
    cases[f"Generator({kind}) old-style ctor"] = lambda m, K=K, kind=kind: (lambda g: (lambda ctor, bg: (lambda b: (setattr(b.bit_generator, "state", bg.state), b.bit_generator.state == bg.state, b.random(2).tolist())[1:])(ctor(kind)))(g.__reduce__()[0], g.__reduce__()[1][0]))((lambda g: (g.standard_normal(1), g)[1])(m.random.Generator(K(m)(0))))
    cases[f"Generator({kind}) pickle"] = lambda m, K=K: (lambda g: (g.random(3), pickle.loads(pickle.dumps(g)).random(3).tolist()))(m.random.Generator(K(m)(2)))[1]
    cases[f"Generator({kind}) deepcopy"] = lambda m, K=K: copy.deepcopy(m.random.Generator(K(m)(2))).random(2).tolist()
    cases[f"Generator setstate dict ({kind})"] = lambda m, K=K: (lambda g: (g.__setstate__(K(m)(8).state), g.random(2).tolist())[1])(m.random.Generator(K(m)(0)))
    cases[f"RandomState({kind}) reduce shape"] = lambda m, K=K: (lambda r: (len(r), r[0].__name__, type(r[1][0]).__name__, sorted(r[2])))(m.random.RandomState(K(m)(0)).__reduce__())
    cases[f"RandomState({kind}) pickle"] = lambda m, K=K: (lambda rs: (rs.standard_normal(1), pickle.loads(pickle.dumps(rs)).standard_normal(3).tolist()))(m.random.RandomState(K(m)(3)))[1]
cases["RandomState() reduce shape"] = lambda m: (lambda r: (len(r), r[0].__name__, type(r[1][0]).__name__, sorted(r[2])))(m.random.RandomState(0).__reduce__())
cases["RandomState(seed) pickle"] = lambda m: (lambda rs: (rs.standard_normal(1), pickle.loads(pickle.dumps(rs)).standard_normal(3).tolist(), rs.standard_normal(2).tolist()))(m.random.RandomState(7))[1:]
cases["RandomState old-style ctor"] = lambda m: (lambda rs: (lambda ctor, args, st: (lambda b: (b.set_state(st), repr(b.get_state(legacy=False)) == repr(st), b.standard_normal(2).tolist())[1:])(ctor("MT19937")))(*rs.__reduce__()))((lambda rs: (rs.standard_normal(1), rs)[1])(m.random.RandomState(m.random.MT19937(0))))
cases["module _rand pickle"] = lambda m: pickle.loads(pickle.dumps(m.random.mtrand._rand)).__class__.__name__
cases["_pickle names"] = lambda m: sorted(n for n in dir(m.random._pickle) if n.startswith("__") and n.endswith("ctor"))
cases["_pickle ctor default"] = lambda m: type(m.random._pickle.__generator_ctor()).__name__
cases["_pickle bg ctor default"] = lambda m: type(m.random._pickle.__bit_generator_ctor()).__name__

bad = []
for label, f in cases.items():
    ours, theirs = outcome(lambda: f(fnp)), outcome(lambda: f(np))
    if ours != theirs:
        bad.append(f"{label}: fnp={str(ours)[:150]} numpy={str(theirs)[:150]}")
result = (len(cases), bad)
"#,
        )?;
        assert_eq!(cells, 62, "the random pickle sweep's cell table drifted");
        assert!(
            bad.is_empty(),
            "random objects pickle differently from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The float64 fills write straight into the array they return - a fresh `numpy.empty`, or the
/// caller's `out` in MEMORY order (an F-order `out` through its transpose) - and every shape
/// must still be numpy's bit for bit: sizes either side of the 2^16 parallel-fill floor, empty
/// and 0-d outputs (`size=()` first raised "BufferError: shape is null": a 0-d array exports no
/// buffer shape), `out=` returned as itself, and the legacy random_sample / rand /
/// standard_normal fills.
#[test]
fn random_fills_into_the_returned_array_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
def norm(v):
    if isinstance(v, np.ndarray):
        return ("nd", v.dtype.str, v.shape, v.tobytes())
    return (type(v).__name__, repr(v))

bad, cells = [], 0
for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
    for n in (0, 1, 7, 1000, 65535, 65536, 65537, 300000):
        gens = [m.random.Generator(getattr(m.random, bg)(5)) for m in (fnp, np)]
        for shape in ((n,), (n, 1) if n else (0, 3), (), None):
            cells += 1
            got = [(norm(g.random(shape)), norm(g.standard_normal(shape))) for g in gens]
            if got[0] != got[1]:
                bad.append(f"{bg} n={n} shape={shape}")
            for order in ("C", "F"):
                cells += 1
                outs = [np.empty((max(n // 100, 1), 7), order=order) for _ in gens]
                same = [g.random(out=o) is o and g.standard_normal(out=o) is o for g, o in zip(gens, outs)]
                if outs[0].tobytes() != outs[1].tobytes() or same != [True, True]:
                    bad.append(f"{bg} n={n} out order={order}")
            cells += 1
            zero_d = [np.empty(()) for _ in gens]
            for g, o in zip(gens, zero_d):
                g.random(out=o)
            if zero_d[0].tobytes() != zero_d[1].tobytes():
                bad.append(f"{bg} n={n} 0-d out")
    states = [m.random.RandomState(5) for m in (fnp, np)]
    for n in (0, 1, 1000, 70000):
        cells += 1
        got = [(norm(r.random_sample(n)), norm(r.rand(3, n)), norm(r.standard_normal((2, n))),
                norm(r.random_sample(())), norm(r.standard_normal(())), norm(r.random_sample()))
               for r in states]
        if got[0] != got[1]:
            bad.append(f"{bg} legacy n={n}")
result = (cells, bad)
"#,
        )?;
        assert!(
            cells >= 600,
            "the direct-fill sweep covered only {cells} cells"
        );
        assert!(bad.is_empty(), "random fills diverge from numpy: {bad:#?}");
        Ok(())
    });
}

/// Legacy `permutation` / `choice` on a LIST or TUPLE population, and `choice` with `p=`, run
/// natively (numpy's own `asarray` first step; its weight checks, cdf and `searchsorted`):
/// delegated, each call re-synced the MT19937 state through a numpy RandomState for ~75 us. Every
/// cell compares the result AND the next five draws, so a native route that draws a different
/// number of variates fails. Negative cases: weights numpy refuses (NaN, negative, wrong size, a
/// sum off by more than its atol, 2-D, strings) must raise numpy's error, and float32 weights
/// (numpy's atol in float32) and weights without replacement stay numpy's.
#[test]
fn legacy_permutation_and_choice_on_lists_and_weights_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            if isinstance(v, np.ndarray) and v.dtype == object:
                got = ("obj", v.shape, repr(v.tolist()))
            else:
                a = np.asarray(v)
                got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:90])
    after = np.asarray(state.random_sample(5)).tobytes()
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for seed in (0, 7, 12345):
        cells += 1
        if outcome(fnp.random.RandomState(seed), call) != outcome(np.random.RandomState(seed), call):
            bad.append(f"{label} seed={seed}")
L = [3, 1, 4, 1, 5, 9, 2, 6]
for label, x in (("list int", L), ("tuple", tuple(L)), ("list float", [0.5, 1.5, -2.0, 3.25]),
                 ("list str", ["a", "bb", "ccc", "d"]), ("nested", [[1, 2], [3, 4], [5, 6]]),
                 ("objects", [1, "a", None, 2.5]), ("one", [42]), ("empty", []), ("ragged", [[1], [2, 3]]),
                 ("bools", [True, False, True]), ("big", list(range(1000)))):
    check(f"permutation {label}", lambda s, x=x: s.permutation(x))
    check(f"choice {label}", lambda s, x=x: s.choice(x))
    check(f"choice size 5 {label}", lambda s, x=x: s.choice(x, 5))
    check(f"choice size (2,2) {label}", lambda s, x=x: s.choice(x, (2, 2)))
    check(f"choice size () {label}", lambda s, x=x: s.choice(x, ()))
    check(f"choice noreplace {label}", lambda s, x=x: s.choice(x, 2, replace=False))
w8 = [0.1, 0.2, 0.05, 0.15, 0.1, 0.2, 0.1, 0.1]
for label, p in (("list", w8), ("array", np.array(w8)), ("int array", np.array([0, 0, 1, 0, 0, 0, 0, 0])),
                 ("nan", [np.nan] + w8[1:]), ("negative", [-0.1, 0.3] + w8[2:]), ("short", w8[:7]),
                 ("sum 0.9", [0.9 / 8] * 8), ("float32", np.array(w8, dtype=np.float32)),
                 ("float32 off", np.array([0.125] * 7 + [0.1251], dtype=np.float32)),
                 ("2-D", np.array(w8).reshape(2, 4)), ("str", ["a"] * 8), ("tiny off", [0.125] * 7 + [0.125 + 1e-9])):
    for size in (None, 5, (3, 2), ()):
        check(f"choice p={label} size={size}", lambda s, p=p, size=size: s.choice(L, size, p=p))
        check(f"choice int pop p={label} size={size}", lambda s, p=p, size=size: s.choice(8, size, p=p))
    check(f"choice p={label} noreplace", lambda s, p=p: s.choice(L, 3, replace=False, p=p))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 522,
            "the list / weights sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy permutation / choice diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// A delegated call (array parameters, `choice` with `p=` and no replacement,
/// `multivariate_normal`) runs on a numpy RandomState / Generator and hands the state back. Every
/// step of a mixed native / delegated sequence compares the result AND the full state - key, pos and
/// the cached Gaussian, which odd `standard_normal` counts leave half-used so it must cross the
/// hand-off both ways. A hand-off that dropped the cache, or wrote the key back wrong, fails here.
#[test]
fn delegated_draws_hand_the_full_state_back_and_forth() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
arr3 = np.array([0.5, 1.5, 2.5])
steps = [
    ("normal arr", lambda s: s.normal(arr3, 1.0)),
    ("standard_normal 1", lambda s: s.standard_normal()),
    ("normal arr again", lambda s: s.normal(np.zeros(3), arr3)),
    ("standard_normal 3", lambda s: s.standard_normal(3)),
    ("lognormal list", lambda s: s.lognormal([0.0, 1.0], 0.5)),
    ("gamma arr", lambda s: s.gamma(arr3, 2.0)),
    ("standard_t arr", lambda s: s.standard_t(arr3)),
    ("binomial arr", lambda s: s.binomial([3, 5, 7], 0.4)),
    ("poisson arr", lambda s: s.poisson(arr3)),
    ("uniform arr", lambda s: s.uniform(arr3, 3.0)),
    ("random_sample", lambda s: s.random_sample(2)),
    ("choice p noreplace", lambda s: s.choice(5, 2, replace=False, p=[0.1, 0.2, 0.3, 0.2, 0.2])),
    ("multivariate_normal", lambda s: s.multivariate_normal([0, 0], [[1, 0], [0, 1]])),
    ("standard_normal 1 again", lambda s: s.standard_normal()),
]
for seed in (0, 3, 99, 2024):
    states = [fnp.random.RandomState(seed), np.random.RandomState(seed)]
    for label, call in steps:
        cells += 1
        got = []
        for s in states:
            v = np.asarray(call(s))
            st = s.get_state()
            got.append((v.dtype.str, v.shape, v.tobytes(), np.asarray(st[1]).tobytes(), st[2], st[3], st[4]))
        if got[0] != got[1]:
            bad.append(f"seed {seed} {label}")
for seed in (1, 5):
    gens = [fnp.random.Generator(fnp.random.MT19937(seed)), np.random.Generator(np.random.MT19937(seed))]
    for label, call in (("G normal arr", lambda g: g.normal(arr3, 1.0)), ("G gamma arr", lambda g: g.gamma(arr3)),
                        ("G random", lambda g: g.random(3)), ("G poisson arr", lambda g: g.poisson(arr3))):
        cells += 1
        got = [(np.asarray(call(g)).tobytes(), np.asarray(g.bit_generator.state["state"]["key"]).tobytes())
               for g in gens]
        if got[0] != got[1]:
            bad.append(f"gen seed {seed} {label}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 64, "the state hand-off sweep drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "delegated draws lose state across the hand-off: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy normal / lognormal / exponential / standard_gamma / gamma / uniform / poisson / binomial
/// with ARRAY parameters broadcast natively up to 2,048 output elements (numpy's `cont` / `disc`
/// broadcast loop: one draw per output element in C order). Every cell compares the result, the
/// next three draws and the cached Gaussian. Parameter forms: lists, every dtype numpy safely
/// casts (and float16 / uint64), 2-D, F-order, strided, 0-d beside arrays, empty, a column that
/// broadcasts, sizes that match, extend or contradict the broadcast. Negative cases numpy must
/// keep: complex / matrix / object parameters, -0.0 and negative scales, NaN or huge `lam`, `p`
/// outside [0, 1], negative or float `n`, non-finite uniform ranges (even into an empty output),
/// and outputs either side of the 2,048 cap.
#[test]
fn legacy_distributions_broadcast_array_parameters_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state()
    after = (np.asarray(state.random_sample(3)).tobytes(), st[3], st[4])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for seed in (0, 11):
        cells += 1
        if outcome(fnp.random.RandomState(seed), call) != outcome(np.random.RandomState(seed), call):
            bad.append(f"{label} seed={seed}")
v3 = np.array([0.5, 1.5, 2.5])
col = np.array([[1.0], [2.0]])
forms = {
    "list": [0.5, 1.5, 2.5], "int list": [1, 2, 3], "bool list": [True, False, True],
    "f64": v3, "f32": v3.astype(np.float32), "f16": v3.astype(np.float16), "i64": np.array([1, 2, 3]),
    "u64": np.array([1, 2, 3], dtype=np.uint64), "2-D": np.arange(1, 7.0).reshape(2, 3),
    "F": np.asfortranarray(np.arange(1, 7.0).reshape(2, 3)), "strided": np.arange(1, 13.0)[::2],
    "0-d": np.array(1.5), "empty": np.array([]), "col": col,
    "complex": np.array([1 + 1j, 2 + 0j]), "matrix": np.matrix([[1.0, 2.0]]), "object": np.array([1.0, None], dtype=object),
}
bad_scale = {"neg": [1.0, -1.0], "negzero": [1.0, -0.0], "nan": [1.0, np.nan], "inf": [1.0, np.inf]}
sizes = (None, 3, (2, 3), (4, 2, 3), (5,), ())
for name, form in forms.items():
    for size in sizes:
        check(f"normal loc={name} size={size}", lambda s, f=form, z=size: s.normal(f, 2.0, z))
        check(f"normal scale={name} size={size}", lambda s, f=form, z=size: s.normal(0.5, f, z))
        check(f"normal both={name},col size={size}", lambda s, f=form, z=size: s.normal(f, col, z))
        check(f"lognormal sigma={name} size={size}", lambda s, f=form, z=size: s.lognormal(0.1, f, z))
        check(f"exponential {name} size={size}", lambda s, f=form, z=size: s.exponential(f, z))
        check(f"standard_gamma {name} size={size}", lambda s, f=form, z=size: s.standard_gamma(f, z))
        check(f"gamma {name} size={size}", lambda s, f=form, z=size: s.gamma(f, 2.0, z))
        check(f"uniform low={name} size={size}", lambda s, f=form, z=size: s.uniform(f, 10.0, z))
        check(f"uniform high={name} size={size}", lambda s, f=form, z=size: s.uniform(-1.0, f, z))
        check(f"poisson {name} size={size}", lambda s, f=form, z=size: s.poisson(f, z))
        check(f"binomial n={name} size={size}", lambda s, f=form, z=size: s.binomial(f, 0.3, z))
        check(f"binomial p={name} size={size}", lambda s, f=form, z=size: s.binomial(10, np.asarray(f) / 10 if name not in ("complex", "matrix", "object") else f, z))
for name, values in bad_scale.items():
    check(f"normal bad {name}", lambda s, v=values: s.normal(0.0, v))
    check(f"exponential bad {name}", lambda s, v=values: s.exponential(v))
    check(f"gamma shape bad {name}", lambda s, v=values: s.gamma(v, 1.0))
    check(f"gamma scale bad {name}", lambda s, v=values: s.gamma(1.0, v))
    check(f"lognormal bad {name}", lambda s, v=values: s.lognormal(0.0, v))
    check(f"standard_gamma bad {name}", lambda s, v=values: s.standard_gamma(v))
    check(f"uniform bad {name}", lambda s, v=values: s.uniform(0.0, v))
    check(f"poisson bad {name}", lambda s, v=values: s.poisson(v))
    check(f"binomial p bad {name}", lambda s, v=values: s.binomial(5, v))
check("poisson huge", lambda s: s.poisson([1.0, 1e18]))
check("poisson big", lambda s: s.poisson([1e14, 5.0]))
check("binomial n negative", lambda s: s.binomial([3, -1], 0.5))
check("binomial n float", lambda s: s.binomial([3.0, 2.0], 0.5))
check("binomial p over", lambda s: s.binomial(5, [0.5, 1.5]))
check("uniform inf", lambda s: s.uniform([0.0, -np.inf], [1.0, np.inf]))
check("uniform inf size 0", lambda s: s.uniform([0.0, -np.inf], [1.0, np.inf], size=(0, 2)))
check("normal size 0", lambda s: s.normal([0.0, 1.0], 1.0, size=(0, 2)))
check("normal mismatch", lambda s: s.normal([0.0, 1.0, 2.0], 1.0, size=(2,)))
check("gauss cache", lambda s: (s.standard_normal(), s.normal(v3, 1.0), s.standard_normal())[1])
check("kwargs", lambda s: s.normal(loc=v3, scale=[1.0, 2.0, 3.0], size=(2, 3)))
check("binomial kwargs", lambda s: s.binomial(n=[1, 5, 9], p=0.4, size=(2, 3)))
check("poisson kwargs", lambda s: s.poisson(lam=v3, size=(2, 3)))
for n in (2047, 2048, 2049):
    edge = np.linspace(0.1, 3.0, n)
    check(f"normal cap {n}", lambda s, e=edge: s.normal(e, 1.0))
    check(f"uniform cap {n}", lambda s, e=edge: s.uniform(e, 5.0))
    check(f"binomial cap {n}", lambda s, n=n: s.binomial(np.arange(n) % 9, 0.4))
    check(f"poisson cap size {n}", lambda s, n=n: s.poisson([1.0, 2.0], size=(n, 2)))
check("normal outer 64x64", lambda s: s.normal(np.zeros((64, 1)), np.ones(64) + 0.5))
check("uniform outer bounds 3000", lambda s: s.uniform(np.zeros((3000, 1)), np.ones((1, 2)) + 1))
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 2574, "the broadcast sweep drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "legacy array-parameter draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy `randint` with ARRAY bounds and the default int64 result, drawn natively up to 2,048
/// output elements: one masked bounded draw per element, every branch of numpy's
/// `random_bounded_uint64` (a span of 1 draws nothing, 2^32 takes `next_uint32` whole, wider spans
/// the 64-bit masked loop), negative bounds, `high=None`, broadcasting and `size`. Each cell
/// compares the result and the next three draws. Negative cases numpy must keep: `low >= high`
/// (even into an empty output), bounds it does not safely cast (uint64, float), int32 / uint8 /
/// bool results (buffered draws), contradicting sizes, outputs past the cap.
#[test]
fn legacy_randint_broadcasts_array_bounds_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = np.asarray(state.random_sample(3)).tobytes()
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for seed in (0, 5, 77):
        cells += 1
        if outcome(fnp.random.RandomState(seed), call) != outcome(np.random.RandomState(seed), call):
            bad.append(f"{label} seed={seed}")
i3 = np.array([5, 10, 20])
big = 2 ** 62
bounds = {
    "list": [5, 10, 20], "i64": i3, "i8": i3.astype(np.int8), "u32": i3.astype(np.uint32), "bool": np.array([True, True]),
    "u64": i3.astype(np.uint64), "f64": i3.astype(np.float64), "2-D": np.arange(1, 7).reshape(2, 3) * 3,
    "F": np.asfortranarray(np.arange(1, 7).reshape(2, 3) * 3), "0-d": np.array(7), "col": np.array([[4], [9]]),
    "span 1": [1, 1, 1], "span 2^32": [2 ** 32] * 3, "span 2^32+1": [2 ** 32 + 1] * 2, "huge": [big, big - 1],
    "negative": [-3, -1], "empty": np.array([], dtype=np.int64),
}
sizes = (None, 3, (2, 3), (4, 2, 3), (5,), ())
for name, b in bounds.items():
    for size in sizes:
        check(f"randint(0, {name}) size={size}", lambda s, b=b, z=size: s.randint(0, b, z))
        check(f"randint({name}) size={size}", lambda s, b=b, z=size: s.randint(b, size=z))
        check(f"randint(-{name}, {name}) size={size}", lambda s, b=b, z=size: s.randint(-np.asarray(b) if name not in ("u32", "u64", "bool") else 0, b, z))
        check(f"randint(-2^62, {name}) size={size}", lambda s, b=b, z=size: s.randint(-big, b, z))
for dt in (int, np.int64, "int64", np.int32, np.uint8, bool, None):
    check(f"randint dtype={dt}", lambda s, dt=dt: s.randint(0, i3, dtype=dt))
check("low >= high", lambda s: s.randint([5, 3], [5, 9]))
check("low >= high size 0", lambda s: s.randint([5, 3], [5, 9], size=(0, 2)))
check("low > high col", lambda s: s.randint(np.array([[10], [1]]), [5, 9]))
check("mismatch", lambda s: s.randint(0, [5, 6, 7], size=(2,)))
check("kwargs", lambda s: s.randint(low=0, high=i3, size=(2, 3)))
check("full int64 range", lambda s: s.randint(-2 ** 63, [2 ** 63 - 1, 5]))
for n in (2047, 2048, 2049):
    check(f"cap {n}", lambda s, n=n: s.randint(0, np.arange(1, n + 1)))
    check(f"cap size {n}", lambda s, n=n: s.randint(0, [3, 7], size=(n, 2)))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1281,
            "the randint broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy randint with array bounds diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The Generator's `normal` / `exponential` / `uniform` / `poisson` with ARRAY parameters, drawn
/// natively over every bit generator: numpy's conversion (lists, ints, float32, 0-d, empty,
/// columns), `size` against the parameters' broadcast, one draw per output element in C order.
/// Each cell compares the result, the next draws and the bit generator's state. Negative cases
/// numpy must keep: complex and object parameters, a negative / -0.0 / NaN scale or lam, an
/// inverted or infinite uniform range, lam past numpy's ceiling, contradicting sizes.
#[test]
fn generator_distributions_broadcast_array_parameters_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        cells += 1
        ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call)
        theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call)
        if ours != theirs:
            bad.append(f"{label} {bg}")
v3 = np.array([0.5, 1.5, 2.5])
col = np.array([[1.0], [2.0]])
forms = {
    "list": [0.5, 1.5, 2.5], "int list": [1, 2, 3], "f32": v3.astype(np.float32), "i64": np.array([1, 2, 3]),
    "2-D": np.arange(1, 7.0).reshape(2, 3), "F": np.asfortranarray(np.arange(1, 7.0).reshape(2, 3)),
    "strided": np.arange(1, 13.0)[::2], "0-d": np.array(1.5), "empty": np.array([]), "col": col,
    "complex": np.array([1 + 1j, 2 + 0j]), "object": np.array([1.0, None], dtype=object),
}
for name, form in forms.items():
    for size in (None, 3, (2, 3), (4, 2, 3), ()):
        check(f"normal loc={name} size={size}", lambda g, f=form, z=size: g.normal(f, 2.0, z))
        check(f"normal scale={name} size={size}", lambda g, f=form, z=size: g.normal(0.5, f, z))
        check(f"exponential {name} size={size}", lambda g, f=form, z=size: g.exponential(f, z))
        check(f"uniform low={name} size={size}", lambda g, f=form, z=size: g.uniform(f, 10.0, z))
        check(f"uniform high={name} size={size}", lambda g, f=form, z=size: g.uniform(-1.0, f, z))
        check(f"poisson {name} size={size}", lambda g, f=form, z=size: g.poisson(f, z))
for name, values in {"neg": [1.0, -1.0], "negzero": [1.0, -0.0], "nan": [1.0, np.nan], "inf": [1.0, np.inf]}.items():
    check(f"normal bad {name}", lambda g, v=values: g.normal(0.0, v))
    check(f"exponential bad {name}", lambda g, v=values: g.exponential(v))
    check(f"poisson bad {name}", lambda g, v=values: g.poisson(v))
    check(f"uniform high bad {name}", lambda g, v=values: g.uniform(0.0, v))
check("uniform high < low", lambda g: g.uniform([0.0, 5.0], [1.0, 2.0]))
check("uniform -0.0 range", lambda g: g.uniform([0.0, 0.0], [1.0, -0.0]))
check("uniform zero range", lambda g: g.uniform([1.0, 2.0], [1.0, 2.0]))
check("poisson huge", lambda g: g.poisson([1.0, 1e18]))
check("poisson big", lambda g: g.poisson([1e14, 30.0]))
check("normal mismatch", lambda g: g.normal([0.0, 1.0, 2.0], 1.0, size=(2,)))
check("normal size 0", lambda g: g.normal([0.0, 1.0], 1.0, size=(0, 2)))
check("kwargs", lambda g: g.normal(loc=v3, scale=[1.0, 2.0, 3.0], size=(2, 3)))
for n in (2048, 2049):
    check(f"past the legacy cap {n}", lambda g, n=n: g.normal(np.linspace(0, 1, n), 1.0))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1930,
            "the Generator broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator draws with array parameters diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The Generator's draws straight into numpy's output: size-only `normal` / `exponential` /
/// `uniform` / `poisson` either side of the 1,024-element direct fill (poisson's three
/// algorithms), and array parameters across the 4,096-element draw chunks in every layout the
/// in-place read walks - own, repeated, broadcast column / row / 3-D, strided, reversed, F-ordered,
/// a column of a matrix, a transposed view, a zero-stride `broadcast_to` view, and a packed
/// structured field (unaligned, so copied). Each cell compares the result, its C-contiguity, the
/// next draws and the bit generator's state. Negative cases: numpy's parameter errors at sizes
/// the fill would take (its messages included), and a bad parameter in the LAST chunk.
#[test]
fn generator_draws_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        cells += 1
        ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call)
        theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call)
        if ours != theirs:
            bad.append(f"{label} {bg}")
for size in (None, (), 1023, 1024, 4097, 70000, (2, 3, 700), (0, 5000)):
    check(f"normal size={size}", lambda g, z=size: g.normal(0.5, 2.0, z))
    check(f"exponential size={size}", lambda g, z=size: g.exponential(3.0, z))
    check(f"uniform size={size}", lambda g, z=size: g.uniform(-1.0, 3.0, z))
    for lam in (0.0, 3.5, 25.0):
        check(f"poisson {lam} size={size}", lambda g, z=size, lam=lam: g.poisson(lam, z))
for label, call in {
    "normal scale<0 big": lambda g: g.normal(0.0, -1.0, 5000),
    "normal scale -0.0 big": lambda g: g.normal(0.0, -0.0, 5000),
    "normal scale nan big": lambda g: g.normal(0.0, np.nan, 5000),
    "exponential scale<0 big": lambda g: g.exponential(-2.0, 5000),
    "poisson lam<0 big": lambda g: g.poisson(-1.0, 5000),
    "poisson lam huge big": lambda g: g.poisson(1e20, 5000),
    "poisson lam nan big": lambda g: g.poisson(np.nan, 5000),
    "uniform inf big": lambda g: g.uniform(0.0, np.inf, 5000),
    "uniform high<low big": lambda g: g.uniform(3.0, 1.0, 5000),
    "uniform equal big": lambda g: g.uniform(2.0, 2.0, 5000),
}.items():
    check(label, call)
for n in (4095, 4096, 4097, 10000):
    a = np.linspace(0.5, 3.0, n)
    k = n // 100
    forms = {
        "own": a, "strided": np.linspace(0.5, 3.0, 2 * n)[::2], "reversed": a[::-1],
        "F": np.asfortranarray(np.linspace(0.5, 3.0, k * 100).reshape(k, 100)),
        "int": np.arange(n) % 7, "f32": a.astype(np.float32), "list": list(a[:50]) * (n // 50),
        "neg2d": np.linspace(0.5, 3.0, k * 100).reshape(k, 100)[::-1, ::-1],
        "column": np.linspace(0.5, 3.0, 3 * n).reshape(n, 3)[:, 1],
        "T3d": np.linspace(0.5, 3.0, k * 100).reshape(4, 25, k).transpose(2, 0, 1),
        "zero-stride": np.broadcast_to(np.linspace(0.5, 3.0, k)[:, None], (k, 100)),
        "packed": (lambda s: (s.__setitem__("a", a), s["a"])[1])(np.zeros(n, dtype=[("a", "f8"), ("b", "i1")])),
    }
    for name, form in forms.items():
        check(f"normal(loc={name} {n})", lambda g, f=form: g.normal(f, 1.0))
        check(f"normal(scale={name} {n})", lambda g, f=form: g.normal(0.0, f))
        check(f"exponential({name} {n})", lambda g, f=form: g.exponential(f))
        check(f"uniform(low={name} {n})", lambda g, f=form: g.uniform(f, 10.0))
        check(f"uniform(high={name} {n})", lambda g, f=form: g.uniform(0.0, f))
        check(f"poisson({name} {n})", lambda g, f=form: g.poisson(f))
    col = np.linspace(0.5, 3.0, k)[:, None]
    row = np.linspace(1.0, 2.0, 1000)
    check(f"normal col size ({k},1000)", lambda g, c=col, k=k: g.normal(c, 1.0, (k, 1000)))
    check(f"normal row size ({k},1000)", lambda g, r=row, k=k: g.normal(r, 1.0, (k, 1000)))
    check(f"normal col x row {k}", lambda g, c=col, r=row: g.normal(c, r))
    check(f"uniform col x row {k}", lambda g, c=col, r=row: g.uniform(c, c + r))
    check(f"uniform both own {n}", lambda g, a=a: g.uniform(a, a + 1.0))
    check(f"uniform low own high col {k}", lambda g, c=col, r=row: g.uniform(r - 5.0, c, (k, 1000)))
    check(f"exponential 3-D {k}", lambda g, k=k: g.exponential(np.linspace(1, 2, 10)[:, None, None], (10, k, 50)))
    check(f"poisson row size ({k},1000)", lambda g, r=row, k=k: g.poisson(r * 20.0, (k, 1000)))
    late = a.copy(); late[-1] = -1.0
    check(f"normal late negative {n}", lambda g, s=late: g.normal(0.0, s))
    check(f"poisson late negative {n}", lambda g, s=late: g.poisson(s))
    check(f"uniform late inverted {n}", lambda g, s=late: g.uniform(0.0, s))
    nan_late = a.copy(); nan_late[-1] = np.nan
    check(f"normal late nan {n}", lambda g, s=nan_late: g.normal(0.0, s))
    check(f"poisson late nan {n}", lambda g, s=nan_late: g.poisson(s))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1990,
            "the Generator direct-fill sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator draws into numpy's output diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// `Generator.integers` filling numpy's output in place for int64 / int32 / uint32 / uint64
/// results: every span class of numpy's `random_bounded_uint64` (none, 32-bit Lemire, a raw
/// 32-bit word, 64-bit Lemire, the full int64 range), both `endpoint`s, the dtype spellings,
/// sizes either side of the 1,024-element direct fill, each call made fresh and after an odd
/// 32-bit draw (a pending half-word the fill must consume first). Each cell compares the result,
/// its contiguity, the next draws and the bit generator's state. Negative cases: empty and
/// inverted ranges (also into a zero-size output), bounds outside int64 / int32 / uint32.
#[test]
fn generator_integers_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call, prelude):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                gen.integers(0, 3)
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.integers(0, 1000, 3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        for prelude in (False, True):
            cells += 1
            ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call, prelude)
            theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call, prelude)
            if ours != theirs:
                bad.append(f"{label} {bg} prelude={prelude}")
bounds = {
    "0..10": (0, 10), "-5..5": (-5, 5), "span 2^32-2": (0, 2 ** 32 - 1), "span 2^32-1": (0, 2 ** 32),
    "span 2^32": (0, 2 ** 32 + 1), "wide": (-2 ** 62, 2 ** 62), "full": (-2 ** 63, 2 ** 63 - 1), "one": (5, 6),
}
for name, (low, high) in bounds.items():
    for endpoint in (False, True):
        for size in (None, (), 5, 1023, 1024, 4097, 70000, (2, 3, 700), (0, 5)):
            check(f"integers({name}, endpoint={endpoint}) size={size}",
                  lambda g, lo=low, hi=high, e=endpoint, z=size: g.integers(lo, hi, z, endpoint=e))
for dt in ("omitted", np.int64, "int64", int, "i8", np.int32, np.uint64):
    for size in (None, 3000):
        if dt == "omitted":
            check(f"integers dtype omitted size={size}", lambda g, z=size: g.integers(0, 100, z))
        else:
            check(f"integers dtype={dt} size={size}", lambda g, z=size, dt=dt: g.integers(0, 100, z, dtype=dt))
for dt, dt_bounds in {
    np.int32: [(0, 100), (-5, 5), (-2 ** 31, 2 ** 31 - 1), (7, 8)],
    np.uint32: [(0, 100), (0, 2 ** 32 - 1), (5, 2 ** 31)],
    np.uint64: [(0, 100), (0, 2 ** 32), (0, 2 ** 63 - 1), (2 ** 40, 2 ** 41)],
}.items():
    for low, high in dt_bounds:
        for endpoint in (False, True):
            for size in ((), 5, 1024, 4097, 70000):
                check(f"integers({low}, {high}, endpoint={endpoint}, dtype={dt.__name__}) size={size}",
                      lambda g, lo=low, hi=high, e=endpoint, z=size, dt=dt: g.integers(lo, hi, z, dtype=dt, endpoint=e))
check("int32 high out of range", lambda g: g.integers(0, 2 ** 31 + 1, 3000, dtype=np.int32))
check("uint32 negative low", lambda g: g.integers(-1, 5, 3000, dtype=np.uint32))
check("high omitted", lambda g: g.integers(10, size=3000))
check("high None", lambda g: g.integers(10, None, 3000))
check("kwargs", lambda g: g.integers(low=-3, high=3, size=(50, 60)))
check("empty range big", lambda g: g.integers(5, 5, 3000))
check("inverted big", lambda g: g.integers(5, 3, 3000))
check("inverted zero-size", lambda g: g.integers(5, 3, (0, 3)))
check("high <= 0 big", lambda g: g.integers(0, size=3000))
check("endpoint inverted big", lambda g: g.integers(5, 4, 3000, endpoint=True))
check("endpoint equal big", lambda g: g.integers(5, 5, 3000, endpoint=True))
check("low out of int64", lambda g: g.integers(-2 ** 63 - 1, 0, 3000))
check("high out of int64", lambda g: g.integers(0, 2 ** 63 + 1, 3000))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 2810,
            "the Generator integers sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator.integers diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy RandomState size-only draws filling numpy's output in place: random_sample / rand,
/// standard_normal / randn / normal / lognormal (the Gaussian cache carried across the fill),
/// standard_exponential / exponential, standard_gamma (every branch of numpy's legacy kernel) /
/// gamma, uniform, and randint's masked draws for int64 / int32 / uint32 / uint64 results, either
/// side of the 1,024-element direct fill, on MT19937 seeds and a PCG64-backed RandomState, each
/// call fresh and after one cached Gaussian. Each cell compares the result, its contiguity, the
/// next draws and the Gaussian cache. Negative cases: numpy's CONS_NON_NEGATIVE messages for
/// -0.0 / negative parameters (NaN passes), uniform's OverflowError, empty / inverted / out-of-
/// range randint bounds, and the buffered 8 / 16-bit and bool randint results numpy keeps.
#[test]
fn legacy_draws_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"], np.asarray(state.randint(0, 1000, 3)).tobytes())
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (
        ("seed 0", lambda m: m.random.RandomState(0)),
        ("seed 11", lambda m: m.random.RandomState(11)),
        ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))),
    )
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            ours = outcome(lambda: make(fnp), call, prelude)
            theirs = outcome(lambda: make(np), call, prelude)
            if ours != theirs:
                bad.append(f"{label} {name} prelude={prelude}")
for size in (None, (), 5, 1023, 1024, 4097, 70000, (2, 3, 700), (0, 5)):
    check(f"random_sample {size}", lambda r, z=size: r.random_sample(z))
    check(f"standard_normal {size}", lambda r, z=size: r.standard_normal(z))
    check(f"normal {size}", lambda r, z=size: r.normal(0.5, 2.0, z))
    check(f"lognormal {size}", lambda r, z=size: r.lognormal(0.2, 0.5, z))
    check(f"standard_exponential {size}", lambda r, z=size: r.standard_exponential(z))
    check(f"exponential {size}", lambda r, z=size: r.exponential(3.0, z))
    check(f"uniform {size}", lambda r, z=size: r.uniform(-1.0, 3.0, z))
    for shape in (0.0, 0.4, 1.0, 2.5, np.inf):
        check(f"standard_gamma {shape} {size}", lambda r, z=size, s=shape: r.standard_gamma(s, z))
    check(f"gamma {size}", lambda r, z=size: r.gamma(2.0, 1.5, z))
    for low, high in ((0, 10), (-5, 5), (0, 2 ** 32), (0, 2 ** 32 + 1), (-2 ** 62, 2 ** 62), (7, 8)):
        check(f"randint({low}, {high}) {size}", lambda r, z=size, lo=low, hi=high: r.randint(lo, hi, z))
for dims in ((), (5,), (40, 30), (3, 0)):
    check(f"rand {dims}", lambda r, d=dims: r.rand(*d))
    check(f"randn {dims}", lambda r, d=dims: r.randn(*d))
for dt in (int, np.int64, "int64", np.int32, np.uint32, np.uint64, "l", np.int8, np.uint16, bool):
    for size in (None, 3000):
        check(f"randint dtype={dt} {size}", lambda r, z=size, dt=dt: r.randint(0, 100, z, dtype=dt))
check("randint uint32 full", lambda r: r.randint(0, 2 ** 32, 3000, dtype=np.uint32))
check("randint int32 full", lambda r: r.randint(-2 ** 31, 2 ** 31, 3000, dtype=np.int32))
check("randint uint64 wide", lambda r: r.randint(0, 2 ** 63, 3000, dtype=np.uint64))
check("randint high None", lambda r: r.randint(10, size=3000))
check("randint empty range", lambda r: r.randint(5, 5, 3000))
check("randint zero-size inverted", lambda r: r.randint(5, 3, (0, 2)))
check("randint int32 out of range", lambda r: r.randint(0, 2 ** 31 + 1, 3000, dtype=np.int32))
for label, call in {
    "normal scale<0": lambda r: r.normal(0.0, -1.0, 5000), "normal scale -0.0": lambda r: r.normal(0.0, -0.0, 5000),
    "normal scale nan": lambda r: r.normal(0.0, np.nan, 5000), "lognormal sigma<0": lambda r: r.lognormal(0.0, -1.0, 5000),
    "lognormal sigma -0.0": lambda r: r.lognormal(0.0, -0.0, 5000), "exponential -0.0": lambda r: r.exponential(-0.0, 5000),
    "exponential nan": lambda r: r.exponential(np.nan, 5000), "standard_gamma -0.0": lambda r: r.standard_gamma(-0.0, 5000),
    "standard_gamma nan": lambda r: r.standard_gamma(np.nan, 5000), "gamma scale -0.0": lambda r: r.gamma(1.0, -0.0, 5000),
    "gamma shape -1": lambda r: r.gamma(-1.0, 1.0, 5000), "uniform inf": lambda r: r.uniform(0.0, np.inf, 5000),
    "uniform inverted": lambda r: r.uniform(3.0, 1.0, 5000), "uniform overflow": lambda r: r.uniform(-1e308, 1e308, 5000),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1320,
            "the legacy direct-fill sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy draws into numpy's output diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// `standard_gamma` / `gamma` with an infinite or NaN shape on both APIs. numpy runs its last
/// (Marsaglia-Tsang) branch for them, redrawing until a draw passes the squeeze and leaving with
/// `b * V` (inf / NaN), so the stream advances by as many draws as that takes; fnp returned the
/// shape after exactly one Gaussian and one double, desynchronising every later draw. Finite
/// shapes either side of 1 and a huge one are the controls.
#[test]
fn gamma_with_an_infinite_or_nan_shape_draws_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = np.asarray(state.random(3) if hasattr(state, "integers") else state.random_sample(3)).tobytes()
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = [(bg, lambda m, bg=bg: m.random.Generator(getattr(m.random, bg)(9))) for bg in ("PCG64", "MT19937", "Philox")]
    makers += [("RandomState 0", lambda m: m.random.RandomState(0)), ("RandomState PCG64", lambda m: m.random.RandomState(m.random.PCG64(9)))]
    for name, make in makers:
        cells += 1
        if outcome(make(fnp), call) != outcome(make(np), call):
            bad.append(f"{label} {name}")
for shape in (np.inf, np.nan, 1e300, 2.5, 0.4):
    for size in (None, 5, 1023, 4097):
        check(f"standard_gamma({shape}) {size}", lambda s, sh=shape, z=size: s.standard_gamma(sh, z))
        check(f"gamma({shape}, 2.0) {size}", lambda s, sh=shape, z=size: s.gamma(sh, 2.0, z))
        check(f"gamma({shape}, 0.0) {size}", lambda s, sh=shape, z=size: s.gamma(sh, 0.0, z))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 300,
            "the non-finite gamma sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "gamma with a non-finite shape diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy RandomState normal / lognormal / exponential / standard_gamma / gamma / uniform /
/// poisson with ARRAY parameters past the former 2,048-element cap, filled a chunk at a time: the
/// 4,096-element chunk edges, every layout the in-place parameter read walks (own, strided,
/// reversed, F-ordered, negative-stride 2-D, a matrix column, a zero-stride `broadcast_to` view,
/// a packed structured field), ints / float32 / lists, column x row broadcasts, on an MT19937 seed
/// and a PCG64-backed RandomState, fresh and after one cached Gaussian. Each cell compares the
/// result, its contiguity, the next draws and the Gaussian cache. Negative cases: a negative / NaN
/// parameter or an infinite range in the LAST element (numpy raises before any draw), and
/// binomial / randint (still capped) past the cap.
#[test]
fn legacy_distributions_broadcast_past_the_cap_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))))
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            if outcome(lambda: make(fnp), call, prelude) != outcome(lambda: make(np), call, prelude):
                bad.append(f"{label} {name} prelude={prelude}")
for n in (2049, 4095, 4096, 4097, 10000):
    a = np.linspace(0.5, 3.0, n)
    k = n // 100
    forms = {
        "own": a, "strided": np.linspace(0.5, 3.0, 2 * n)[::2], "reversed": a[::-1],
        "F": np.asfortranarray(np.linspace(0.5, 3.0, k * 100).reshape(k, 100)),
        "int": np.arange(n) % 7 + 1, "f32": a.astype(np.float32), "list": list(a[:50]) * (n // 50),
        "neg2d": np.linspace(0.5, 3.0, k * 100).reshape(k, 100)[::-1, ::-1],
        "column": np.linspace(0.5, 3.0, 3 * n).reshape(n, 3)[:, 1],
        "zero-stride": np.broadcast_to(np.linspace(0.5, 3.0, k)[:, None], (k, 100)),
        "packed": (lambda s: (s.__setitem__("a", a), s["a"])[1])(np.zeros(n, dtype=[("a", "f8"), ("b", "i1")])),
    }
    for name, form in forms.items():
        check(f"normal(loc={name} {n})", lambda r, f=form: r.normal(f, 1.0))
        check(f"normal(scale={name} {n})", lambda r, f=form: r.normal(0.0, f))
        check(f"lognormal(sigma={name} {n})", lambda r, f=form: r.lognormal(0.1, f))
        check(f"exponential({name} {n})", lambda r, f=form: r.exponential(f))
        check(f"standard_gamma({name} {n})", lambda r, f=form: r.standard_gamma(f))
        check(f"gamma({name} {n})", lambda r, f=form: r.gamma(f, 2.0))
        check(f"uniform(low={name} {n})", lambda r, f=form: r.uniform(f, 10.0))
        check(f"uniform(high={name} {n})", lambda r, f=form: r.uniform(0.0, f))
        check(f"poisson({name} {n})", lambda r, f=form: r.poisson(f))
    col = np.linspace(0.5, 3.0, k)[:, None]
    row = np.linspace(1.0, 2.0, 1000)
    check(f"normal col size ({k},1000)", lambda r, c=col, k=k: r.normal(c, 1.0, (k, 1000)))
    check(f"normal col x row {k}", lambda r, c=col, ro=row: r.normal(c, ro))
    check(f"uniform col x row {k}", lambda r, c=col, ro=row: r.uniform(c, c + ro))
    check(f"gamma col x row {k}", lambda r, c=col, ro=row: r.gamma(c, ro))
    check(f"poisson row size ({k},1000)", lambda r, ro=row, k=k: r.poisson(ro * 20.0, (k, 1000)))
    late = a.copy(); late[-1] = -1.0
    check(f"normal late negative {n}", lambda r, s=late: r.normal(0.0, s))
    check(f"poisson late negative {n}", lambda r, s=late: r.poisson(s))
    check(f"gamma late negative {n}", lambda r, s=late: r.gamma(s, 1.0))
    nan_late = a.copy(); nan_late[-1] = np.nan
    check(f"normal late nan {n}", lambda r, s=nan_late: r.normal(0.0, s))
    check(f"poisson late nan {n}", lambda r, s=nan_late: r.poisson(s))
    check(f"uniform late inf {n}", lambda r, s=np.where(np.arange(n) == n - 1, np.inf, a): r.uniform(0.0, s))
    check(f"binomial ints {n}", lambda r, n=n: r.binomial(np.arange(n) % 20, 0.3))
    check(f"randint arr {n}", lambda r, n=n: r.randint(0, np.arange(1, n + 1)))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 2240,
            "the legacy uncapped broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy draws with array parameters past the cap diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy RandomState binomial and poisson filling numpy's output with monomorphic draws:
/// binomial over every branch of `legacy_random_binomial` (n or p zero still drawing the
/// inversion's uniform, p at 1, the legacy inversion and BTPE either side of p = 0.5, a 2^40 n),
/// poisson's multiplicative and PTRS methods, sizes either side of the 1,024-element direct fill,
/// binomial with array n / p / both up to and past the 2,048-element cap, on MT19937 seeds and a
/// PCG64-backed RandomState, fresh and after one cached Gaussian. Each cell compares the result,
/// its contiguity, the next draws and the Gaussian cache. Negative cases: numpy's errors for a
/// negative n, p outside [0, 1] or NaN, a negative or too-large lam.
#[test]
fn legacy_binomial_and_poisson_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (("seed 0", lambda m: m.random.RandomState(0)), ("seed 11", lambda m: m.random.RandomState(11)),
              ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))))
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            if outcome(lambda: make(fnp), call, prelude) != outcome(lambda: make(np), call, prelude):
                bad.append(f"{label} {name} prelude={prelude}")
for size in (None, (), 5, 1023, 1024, 4097, (2, 3, 700), (0, 5)):
    for n, p in ((0, 0.3), (10, 0.0), (10, 0.3), (10, 1.0), (100, 0.5), (100, 0.7), (1000, 0.4), (1000, 0.95), (2 ** 40, 0.2)):
        check(f"binomial({n}, {p}) {size}", lambda r, z=size, n=n, p=p: r.binomial(n, p, z))
    for lam in (0.0, 3.5, 25.0, 1e5):
        check(f"poisson({lam}) {size}", lambda r, z=size, lam=lam: r.poisson(lam, z))
check("binomial n<0", lambda r: r.binomial(-1, 0.5, 3000))
check("binomial p>1", lambda r: r.binomial(10, 1.5, 3000))
check("binomial p nan", lambda r: r.binomial(10, np.nan, 3000))
check("poisson lam<0", lambda r: r.poisson(-1.0, 3000))
check("poisson lam huge", lambda r: r.poisson(1e20, 3000))
for n in (5, 2048, 2049):
    check(f"binomial arr n {n}", lambda r, n=n: r.binomial(np.arange(n) % 50, 0.3))
    check(f"binomial arr p {n}", lambda r, n=n: r.binomial(40, np.linspace(0, 1, n)))
    check(f"binomial arr both {n}", lambda r, n=n: r.binomial(np.arange(n) % 500, np.linspace(0.1, 0.9, n)))
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 708,
            "the legacy binomial / poisson sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy binomial / poisson diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The legacy RandomState's long tail filling numpy's output with monomorphic draws: weibull
/// (a = 0 included), rayleigh, pareto, power, laplace, triangular (mode at left too), logistic,
/// gumbel, chisquare and standard_t (df below and above 1), f, standard_cauchy and wald, at sizes
/// either side of the 1,024-element direct fill, on MT19937 seeds and a PCG64-backed RandomState,
/// fresh and after one cached Gaussian. Each cell compares the result, its contiguity, the next
/// draws and the Gaussian cache. Negative cases: numpy's messages for each parameter outside its
/// constraint at fill sizes, -0.0 and NaN included.
#[test]
fn legacy_tail_distributions_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (("seed 0", lambda m: m.random.RandomState(0)), ("seed 11", lambda m: m.random.RandomState(11)),
              ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))))
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            if outcome(lambda: make(fnp), call, prelude) != outcome(lambda: make(np), call, prelude):
                bad.append(f"{label} {name} prelude={prelude}")
for size in (None, (), 5, 1023, 1024, 4097, 70000, (2, 3, 700), (0, 5)):
    for a in (0.0, 0.5, 2.0):
        check(f"weibull({a}) {size}", lambda r, z=size, a=a: r.weibull(a, z))
    check(f"rayleigh {size}", lambda r, z=size: r.rayleigh(2.0, z))
    check(f"pareto {size}", lambda r, z=size: r.pareto(3.0, z))
    check(f"power {size}", lambda r, z=size: r.power(2.5, z))
    check(f"laplace {size}", lambda r, z=size: r.laplace(0.5, 2.0, z))
    check(f"triangular {size}", lambda r, z=size: r.triangular(-1.0, 0.25, 2.0, z))
    check(f"triangular mode=left {size}", lambda r, z=size: r.triangular(0.0, 0.0, 1.0, z))
    check(f"logistic {size}", lambda r, z=size: r.logistic(0.5, 2.0, z))
    check(f"gumbel {size}", lambda r, z=size: r.gumbel(0.5, 2.0, z))
    for df in (0.5, 3.0, 10.0):
        check(f"chisquare({df}) {size}", lambda r, z=size, df=df: r.chisquare(df, z))
        check(f"standard_t({df}) {size}", lambda r, z=size, df=df: r.standard_t(df, z))
    check(f"f {size}", lambda r, z=size: r.f(3.0, 7.0, z))
    check(f"standard_cauchy {size}", lambda r, z=size: r.standard_cauchy(z))
    check(f"wald {size}", lambda r, z=size: r.wald(1.5, 2.0, z))
for label, call in {
    "weibull -1": lambda r: r.weibull(-1.0, 5000), "weibull -0.0": lambda r: r.weibull(-0.0, 5000),
    "rayleigh -1": lambda r: r.rayleigh(-1.0, 5000), "pareto 0": lambda r: r.pareto(0.0, 5000), "power 0": lambda r: r.power(0.0, 5000),
    "laplace -1": lambda r: r.laplace(0.0, -1.0, 5000), "triangular 1,0,2": lambda r: r.triangular(1.0, 0.0, 2.0, 5000),
    "triangular 1,1,1": lambda r: r.triangular(1.0, 1.0, 1.0, 5000), "logistic -1": lambda r: r.logistic(0.0, -1.0, 5000),
    "gumbel -1": lambda r: r.gumbel(0.0, -1.0, 5000), "chisquare 0": lambda r: r.chisquare(0.0, 5000),
    "standard_t 0": lambda r: r.standard_t(0.0, 5000), "f 0": lambda r: r.f(0.0, 1.0, 5000), "wald 0": lambda r: r.wald(0.0, 1.0, 5000),
    "chisquare nan": lambda r: r.chisquare(np.nan, 5000), "rayleigh nan": lambda r: r.rayleigh(np.nan, 5000),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1176,
            "the legacy long-tail sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy long-tail distributions diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The Generator's binomial / negative_binomial / vonmises / wald / noncentral_chisquare /
/// noncentral_f filling numpy's output with monomorphic draws, over every bit generator and sizes
/// either side of the 1,024-element direct fill: binomial over inversion and BTPE either side of
/// p = 0.5 and a 2^40 n, vonmises over every kappa regime (NaN, uniform below 1e-8, Taylor below
/// 1e-5, Best-Fisher, wrapped normal above 1e6) and non-finite or huge mu, the noncentral kernels
/// over df either side of 1 with a zero and a NaN nonc. Each cell compares the result, its
/// contiguity, the next draws and the bit generator's state. Negative cases: a binomial n of 2^63
/// or more (numpy's int64 OverflowError - fnp drew from a u64), `negative_binomial(inf, 1)` (numpy
/// draws zeros - fnp raised), and numpy's parameter errors.
#[test]
fn generator_discrete_and_circular_draws_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        cells += 1
        if outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call) != outcome(np.random.Generator(getattr(np.random, bg)(9)), call):
            bad.append(f"{label} {bg}")
for size in (None, (), 5, 1023, 1024, 4097, (2, 3, 700), (0, 5)):
    for n, p in ((0, 0.3), (10, 0.0), (10, 0.3), (10, 1.0), (100, 0.5), (100, 0.7), (1000, 0.95), (2 ** 40, 0.2)):
        check(f"binomial({n}, {p}) {size}", lambda g, z=size, n=n, p=p: g.binomial(n, p, z))
    for n, p in ((5, 0.3), (0.5, 0.9), (1e6, 0.5), (3, 1.0)):
        check(f"negative_binomial({n}, {p}) {size}", lambda g, z=size, n=n, p=p: g.negative_binomial(n, p, z))
    for kappa in (np.nan, 0.0, 1e-9, 1e-6, 1.0, 50.0, 1e7):
        check(f"vonmises(0.5, {kappa}) {size}", lambda g, z=size, k=kappa: g.vonmises(0.5, k, z))
    check(f"wald {size}", lambda g, z=size: g.wald(1.5, 2.0, z))
    for df, nonc in ((3.0, 2.0), (0.5, 2.0), (3.0, 0.0), (0.5, 0.0), (3.0, np.nan), (0.5, np.nan)):
        check(f"noncentral_chisquare({df}, {nonc}) {size}", lambda g, z=size, df=df, nc=nonc: g.noncentral_chisquare(df, nc, z))
        check(f"noncentral_f({df}, 7, {nonc}) {size}", lambda g, z=size, df=df, nc=nonc: g.noncentral_f(df, 7.0, nc, z))
for mu in (-np.inf, np.inf, np.nan, -7.0, 20.0, -1e17, 3e300):
    for kappa in (1e-9, 1.0, 1e7):
        check(f"vonmises({mu}, {kappa})", lambda g, mu=mu, k=kappa: g.vonmises(mu, k, 2000))
for label, call in {
    "binomial n=2**63": lambda g: g.binomial(2 ** 63, 0.5, 3000), "binomial n=2**64-1 p=0": lambda g: g.binomial(2 ** 64 - 1, 0.0, 3000),
    "binomial n=2**63-1": lambda g: g.binomial(2 ** 63 - 1, 0.5, 3000), "binomial n=-1": lambda g: g.binomial(-1, 0.5, 3000),
    "binomial p=1.5": lambda g: g.binomial(10, 1.5, 3000), "binomial p nan": lambda g: g.binomial(10, np.nan, 3000),
    "negative_binomial inf 1": lambda g: g.negative_binomial(np.inf, 1.0, 3000), "negative_binomial n=0": lambda g: g.negative_binomial(0.0, 0.5, 3000),
    "negative_binomial p=0": lambda g: g.negative_binomial(5.0, 0.0, 3000), "negative_binomial huge": lambda g: g.negative_binomial(2.0 ** 62, 0.1, 3000),
    "vonmises kappa<0": lambda g: g.vonmises(0.0, -1.0, 3000), "vonmises kappa -0.0": lambda g: g.vonmises(0.0, -0.0, 3000),
    "wald mean 0": lambda g: g.wald(0.0, 1.0, 3000), "wald scale -0.0": lambda g: g.wald(1.0, -0.0, 3000),
    "noncentral_chisquare df 0": lambda g: g.noncentral_chisquare(0.0, 1.0, 3000), "noncentral_chisquare nonc<0": lambda g: g.noncentral_chisquare(1.0, -1.0, 3000),
    "noncentral_f dfden 0": lambda g: g.noncentral_f(1.0, 0.0, 1.0, 3000), "noncentral_f nonc -0.0": lambda g: g.noncentral_f(1.0, 1.0, -0.0, 3000),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1475,
            "the Generator discrete / circular sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator discrete / circular draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The legacy RandomState's vonmises / noncentral_chisquare / noncentral_f / negative_binomial /
/// hypergeometric filling numpy's output with monomorphic draws: vonmises over every kappa regime
/// and large mu, the noncentral kernels over df either side of 1 with a zero nonc, hypergeometric
/// over HYP (sample <= 10, whole populations included, where the loop's floor reaches 1 by
/// the remaining-items bound) and HRUA either side of good == bad, at sizes either side of the
/// 1,024-element direct fill, on MT19937 seeds and a PCG64-backed RandomState, fresh and after
/// one cached Gaussian. Each cell compares the result, its contiguity, the next draws and the
/// Gaussian cache. Negative cases: numpy's errors (and NaN / infinite parameters, numpy's).
#[test]
fn legacy_discrete_and_circular_draws_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (("seed 0", lambda m: m.random.RandomState(0)), ("seed 11", lambda m: m.random.RandomState(11)),
              ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))))
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            if outcome(lambda: make(fnp), call, prelude) != outcome(lambda: make(np), call, prelude):
                bad.append(f"{label} {name} prelude={prelude}")
for size in (None, (), 5, 1023, 1024, 4097, (2, 3, 700), (0, 5)):
    for kappa in (0.0, 1e-9, 1e-6, 1.0, 50.0, 1e7):
        check(f"vonmises(0.5, {kappa}) {size}", lambda r, z=size, k=kappa: r.vonmises(0.5, k, z))
    for df, nonc in ((3.0, 2.0), (0.5, 2.0), (3.0, 0.0), (0.5, 0.0)):
        check(f"noncentral_chisquare({df}, {nonc}) {size}", lambda r, z=size, df=df, nc=nonc: r.noncentral_chisquare(df, nc, z))
        check(f"noncentral_f({df}, 7, {nonc}) {size}", lambda r, z=size, df=df, nc=nonc: r.noncentral_f(df, 7.0, nc, z))
    for n, p in ((5, 0.3), (0.5, 0.9), (1e6, 0.5), (3, 1.0)):
        check(f"negative_binomial({n}, {p}) {size}", lambda r, z=size, n=n, p=p: r.negative_binomial(n, p, z))
    for good, bad_, sample in ((20, 30, 10), (30, 20, 10), (3, 4, 7), (4, 3, 7), (1, 1, 2), (20, 30, 11), (300, 200, 400), (0, 5, 3), (5, 0, 5)):
        check(f"hypergeometric({good}, {bad_}, {sample}) {size}", lambda r, z=size, a=good, b=bad_, s=sample: r.hypergeometric(a, b, s, z))
for mu in (-7.0, 20.0, -1e17, 3e300):
    for kappa in (1e-9, 1.0, 1e7):
        check(f"vonmises({mu}, {kappa})", lambda r, mu=mu, k=kappa: r.vonmises(mu, k, 2000))
for label, call in {
    "vonmises kappa<0": lambda r: r.vonmises(0.0, -1.0, 3000), "vonmises kappa -0.0": lambda r: r.vonmises(0.0, -0.0, 3000),
    "vonmises kappa nan": lambda r: r.vonmises(0.0, np.nan, 3000), "vonmises mu inf": lambda r: r.vonmises(np.inf, 1.0, 3000),
    "noncentral_chisquare df 0": lambda r: r.noncentral_chisquare(0.0, 1.0, 3000), "noncentral_chisquare nonc<0": lambda r: r.noncentral_chisquare(1.0, -1.0, 3000),
    "noncentral_chisquare nonc nan": lambda r: r.noncentral_chisquare(0.5, np.nan, 3000),
    "noncentral_f dfden 0": lambda r: r.noncentral_f(1.0, 0.0, 1.0, 3000), "noncentral_f nonc -0.0": lambda r: r.noncentral_f(1.0, 1.0, -0.0, 3000),
    "negative_binomial n=0": lambda r: r.negative_binomial(0.0, 0.5, 3000), "negative_binomial p=0": lambda r: r.negative_binomial(5.0, 0.0, 3000),
    "negative_binomial p>1": lambda r: r.negative_binomial(5.0, 1.5, 3000),
    "hypergeometric nsample>pop": lambda r: r.hypergeometric(2, 3, 6, 3000), "hypergeometric ngood<0": lambda r: r.hypergeometric(-1, 3, 1, 3000),
    "hypergeometric nsample 0": lambda r: r.hypergeometric(2, 3, 0, 3000),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1458,
            "the legacy discrete / circular sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy discrete / circular draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Binomial with n past 2^53, where numpy's BTPE converts and wraps in its own order: `n + 1`
/// and the squeeze's `-k * k` in int64 (wrapping at n = 2^63 - 1 and k above ~3.04e9), `z` and `w`
/// converting n, m and y before subtracting, `n - m` and `y - m` subtracting first. fnp did
/// each the other way, which moved accept / reject decisions and slid the stream: before the fix
/// 2^60 + 3, 2^62, 3 * 2^61 and 2^63 - 1 diverged on both APIs. Generator on three bit
/// generators and legacy RandomState on two seeds, 20,000 draws plus the next draws each.
#[test]
fn binomial_with_n_past_2_53_draws_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def gen_outcome(gen, n, p):
    try:
        a = np.asarray(gen.binomial(n, p, 20000))
        got = (a.dtype.str, a.tobytes())
    except Exception as exc:
        got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, np.asarray(gen.random(3)).tobytes()
def legacy_outcome(state, n, p):
    try:
        a = np.asarray(state.binomial(n, p, 20000))
        got = (a.dtype.str, a.tobytes())
    except Exception as exc:
        got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, np.asarray(state.random_sample(3)).tobytes()
for n in (2 ** 53 + 1, 2 ** 60 + 3, 2 ** 62, 2 ** 63 - 1, 3 * 2 ** 61):
    for p in (0.5, 0.3, 0.7, 1e-17):
        for bg in ("PCG64", "MT19937", "SFC64"):
            cells += 1
            if gen_outcome(fnp.random.Generator(getattr(fnp.random, bg)(5)), n, p) != gen_outcome(np.random.Generator(getattr(np.random, bg)(5)), n, p):
                bad.append(f"Generator binomial({n}, {p}) {bg}")
        for seed in (0, 7):
            cells += 1
            if legacy_outcome(fnp.random.RandomState(seed), n, p) != legacy_outcome(np.random.RandomState(seed), n, p):
                bad.append(f"RandomState binomial({n}, {p}) seed {seed}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 100,
            "the huge-n binomial sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "binomial past 2^53 diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// multinomial and dirichlet on both APIs filling numpy's output: pvals / alpha as a list, a
/// tuple, a float64 or float32 ndarray, Python ints and bools (the list and tuple read natively,
/// where numpy.ndim and numpy.asarray cost 2.2x numpy's whole call), n from 0 to 2^40, rows either
/// side of the 1,024-element direct fill and zero rows, pvals whose count runs out early, a single
/// category, and dirichlet's zero alpha entries and small-alpha stick-breaking (numpy's). Each cell
/// compares the result, the next draws and the state (Generator) or Gaussian cache (legacy).
/// Negative cases: pvals summing past 1, negative, NaN, empty, 2-D, nested or non-numeric; an
/// array n; negative / NaN / empty / 2-D / all-zero alpha.
#[test]
fn multinomial_and_dirichlet_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def snap(v):
    a = np.asarray(v)
    return (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
def gen_outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            got = snap(call(gen))
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state), sorted({str(w.message)[:60] for w in caught})
def legacy_outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            got = snap(call(state))
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    return got, np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"], sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "MT19937", "SFC64"):
        cells += 1
        if gen_outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call) != gen_outcome(np.random.Generator(getattr(np.random, bg)(9)), call):
            bad.append(f"Generator {label} {bg}")
    for name, make in (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9)))):
        for prelude in (False, True):
            cells += 1
            if legacy_outcome(lambda: make(fnp), call, prelude) != legacy_outcome(lambda: make(np), call, prelude):
                bad.append(f"RandomState {label} {name} prelude={prelude}")
containers = {
    "list": lambda v: list(v), "tuple": lambda v: tuple(v), "ndarray": lambda v: np.asarray(v, dtype=np.float64),
    "float32": lambda v: np.asarray(v, dtype=np.float32),
}
for size in (None, 5, (2, 3), 205, 206, (0,), (2, 0)):
    for cname, conv in containers.items():
        for n in (0, 10, 1000, 10 ** 6):
            check(f"multinomial({n}, {cname} [.2]*5) {size}", lambda s, z=size, n=n, c=conv: s.multinomial(n, c([0.2] * 5), z))
        check(f"multinomial(7, {cname} [0,1]) {size}", lambda s, z=size, c=conv: s.multinomial(7, c([0.0, 1.0]), z))
        check(f"multinomial(7, {cname} [1,0,0]) {size}", lambda s, z=size, c=conv: s.multinomial(7, c([1.0, 0.0, 0.0]), z))
        check(f"multinomial(9, {cname} [1]) {size}", lambda s, z=size, c=conv: s.multinomial(9, c([1.0]), z))
        check(f"dirichlet({cname} [1,2,3]) {size}", lambda s, z=size, c=conv: s.dirichlet(c([1.0, 2.0, 3.0]), z))
        check(f"dirichlet({cname} [.5,0,2]) {size}", lambda s, z=size, c=conv: s.dirichlet(c([0.5, 0.0, 2.0]), z))
    check(f"multinomial ints [1,0] {size}", lambda s, z=size: s.multinomial(5, [1, 0], z))
    check(f"multinomial bools {size}", lambda s, z=size: s.multinomial(5, [False, True], z))
    check(f"multinomial 2**40 {size}", lambda s, z=size: s.multinomial(2 ** 40, [0.1, 0.2, 0.7], z))
    check(f"dirichlet small alpha {size}", lambda s, z=size: s.dirichlet([0.05, 0.02], z))
for label, call in {
    "multinomial sum just above 1": lambda s: s.multinomial(10, [0.5, 0.5 + 5e-13, 0.0], 3000),
    "multinomial sum above 1": lambda s: s.multinomial(10, [0.6, 0.6, 0.0], 3000),
    "multinomial negative p": lambda s: s.multinomial(10, [-0.1, 1.1], 3000),
    "multinomial nan p": lambda s: s.multinomial(10, [np.nan, 1.0], 3000),
    "multinomial n<0": lambda s: s.multinomial(-1, [0.5, 0.5], 3000),
    "multinomial empty": lambda s: s.multinomial(10, [], 3),
    "multinomial 2-D": lambda s: s.multinomial(10, [[0.5, 0.5], [0.2, 0.8]], 3),
    "multinomial nested list": lambda s: s.multinomial(10, [[0.5, 0.5]], 3),
    "multinomial str item": lambda s: s.multinomial(10, ["0.5", 0.5], 3),
    "multinomial array n": lambda s: s.multinomial([3, 5], [0.5, 0.5]),
    "dirichlet negative": lambda s: s.dirichlet([1.0, -1.0], 3000),
    "dirichlet nan": lambda s: s.dirichlet([1.0, np.nan], 3000),
    "dirichlet empty": lambda s: s.dirichlet([], 3),
    "dirichlet 2-D": lambda s: s.dirichlet([[1.0, 2.0]], 3),
    "dirichlet zero": lambda s: s.dirichlet([0.0, 0.0], 3),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 2065,
            "the multinomial / dirichlet sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "multinomial / dirichlet diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Legacy binomial and randint with array parameters past the old 2,048-element native cap,
/// filling numpy's output a chunk at a time with the int64 parameters read in place: array `n`,
/// array `p`, both, strided, (40, 1) x (1, 250) and `size` broadcasts, narrow and bool `n`, n and
/// bounds at 2^53 and past it, randint with array low / high / both and negative or 2^40 spans,
/// on MT19937 and PCG64-backed states, fresh and after one cached Gaussian. Each cell compares the
/// result, the next draws and the Gaussian cache. Negative cases: a negative `n`, `p` past 1 or
/// NaN, `low >= high` anywhere (numpy checks every pair before drawing), a `size` the parameters
/// do not broadcast to, float bounds, an int32 dtype.
#[test]
fn legacy_binomial_and_randint_broadcasts_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))))
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            if outcome(lambda: make(fnp), call, prelude) != outcome(lambda: make(np), call, prelude):
                bad.append(f"{label} {name} prelude={prelude}")
for n in (5, 2048, 2049, 4097, 10000):
    ns = np.arange(n) % 60
    ps = np.linspace(0.0, 1.0, n)
    check(f"binomial arr n {n}", lambda r, ns=ns: r.binomial(ns, 0.3))
    check(f"binomial arr p {n}", lambda r, ps=ps: r.binomial(45, ps))
    check(f"binomial both {n}", lambda r, ns=ns, ps=ps: r.binomial(ns * 20, ps))
    check(f"binomial strided n {n}", lambda r, ns=ns: r.binomial(np.repeat(ns, 2)[::2], 0.7))
    check(f"randint(0, arr) {n}", lambda r, ns=ns: r.randint(0, ns + 1))
    check(f"randint(arr, big) {n}", lambda r, ns=ns: r.randint(ns - 100, 2 ** 40))
    check(f"randint(arr) {n}", lambda r, ns=ns: r.randint(ns + 1))
    check(f"randint(-arr, arr) {n}", lambda r, ns=ns: r.randint(-ns - 1, ns + 1, dtype=np.int64))
    check(f"randint strided {n}", lambda r, ns=ns: r.randint(0, np.repeat(ns + 3, 3)[::3]))
for label, call in {
    "binomial (40,1) x (1,250)": lambda r: r.binomial(np.arange(40).reshape(40, 1) * 3, np.linspace(0.1, 0.9, 250).reshape(1, 250)),
    "binomial size (3,4000)": lambda r: r.binomial(np.arange(4000) % 7, 0.4, size=(3, 4000)),
    "binomial n uint32": lambda r: r.binomial(np.arange(5000, dtype=np.uint32) % 30, 0.5),
    "binomial n int8": lambda r: r.binomial(np.arange(5000, dtype=np.int8) % 30, 0.5),
    "binomial n bool": lambda r: r.binomial(np.arange(5000) % 2 == 0, 0.5),
    "binomial n 2**53": lambda r: r.binomial(np.full(3000, 2 ** 53), 0.5),
    "binomial n 2**53+1": lambda r: r.binomial(np.full(3000, 2 ** 53 + 1), 0.5),
    "binomial n<0": lambda r: r.binomial(np.arange(3000) - 1, 0.5),
    "binomial p>1": lambda r: r.binomial(np.arange(3000), np.linspace(0, 1.01, 3000)),
    "binomial p nan": lambda r: r.binomial(10, np.where(np.arange(3000) == 7, np.nan, 0.5)),
    "binomial size mismatch": lambda r: r.binomial(np.arange(3000), 0.5, size=(2, 3)),
    "binomial empty": lambda r: r.binomial(np.zeros(0, dtype=int), 0.5),
    "randint (60,1) x (1,100)": lambda r: r.randint(np.arange(60).reshape(60, 1), np.arange(100, 200).reshape(1, 100)),
    "randint size (2,5000)": lambda r: r.randint(0, np.arange(1, 5001), size=(2, 5000)),
    "randint low uint32": lambda r: r.randint(np.arange(5000, dtype=np.uint32), 10 ** 6),
    "randint bounds 2**53": lambda r: r.randint(np.zeros(3000, dtype=np.int64), 2 ** 53),
    "randint bounds 2**53+1": lambda r: r.randint(np.zeros(3000, dtype=np.int64), 2 ** 53 + 1),
    "randint low -2**53-1": lambda r: r.randint(np.full(3000, -2 ** 53 - 1), 5),
    "randint low>=high": lambda r: r.randint(np.arange(3000), np.arange(3000)),
    "randint low>=high one": lambda r: r.randint(np.arange(3000), np.where(np.arange(3000) == 2999, 0, 10 ** 6)),
    "randint empty out": lambda r: r.randint(np.zeros(0, dtype=np.int64), 5),
    "randint size mismatch": lambda r: r.randint(0, np.arange(1, 3001), size=(2, 3)),
    "randint float bounds": lambda r: r.randint(np.zeros(3000), 5.0),
    "randint int32 dtype": lambda r: r.randint(0, np.arange(1, 3001), dtype=np.int32),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 276,
            "the legacy integer broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy binomial / randint broadcasts diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// RandomState's continuous and discrete distributions with array parameters drawn natively (they
/// went to numpy through the state round trip: 4.5-9.7x numpy at 100 elements): every legacy
/// kernel per element (beta both branches, chisquare, f, noncentral_chisquare either side of
/// df = 1, noncentral_f, standard_t, vonmises with a kappa under 1e-8, pareto, weibull with a zero
/// shape, power, rayleigh, laplace, gumbel, logistic, wald, triangular, negative_binomial,
/// geometric, zipf, logseries) at sizes either side of a 4,096 chunk, broadcast and `size` shapes,
/// strided and F-ordered parameters, with and without a cached gauss. The scalar beta with tiny
/// `a, b` and the scalar zipf with `a` near 1 diverged from numpy's legacy kernels before this.
/// Negative cases (numpy's route and messages): a parameter out of range in one slot, NaN and inf
/// parameters, a non-broadcastable `size`, complex parameters. Each cell compares the result, the
/// next draws and the cached gauss.
#[test]
fn legacy_continuous_and_discrete_broadcasts_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(make, call, prelude):
    state = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if prelude:
                state.standard_normal()
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), st["has_gauss"], st["gauss"])
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    makers = (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))))
    for name, make in makers:
        for prelude in (False, True):
            cells += 1
            if outcome(lambda: make(fnp), call, prelude) != outcome(lambda: make(np), call, prelude):
                bad.append(f"{label} {name} prelude={prelude}")
for n in (5, 100, 4097):
    pos = np.linspace(0.3, 6.0, n)
    small = np.linspace(0.02, 0.9, n)
    unit = np.linspace(0.05, 1.0, n)
    check(f"beta(arr,2) {n}", lambda r, a=pos: r.beta(a, 2.0))
    check(f"beta(small,small) {n}", lambda r, a=small: r.beta(a, a[::-1].copy()))
    check(f"chisquare(arr) {n}", lambda r, a=pos: r.chisquare(a))
    check(f"f(arr,arr) {n}", lambda r, a=pos: r.f(a, a[::-1].copy()))
    check(f"noncentral_chisquare(arr,arr) {n}", lambda r, a=pos: r.noncentral_chisquare(a, a / 3.0))
    check(f"noncentral_chisquare(small df) {n}", lambda r, a=small: r.noncentral_chisquare(a, 2.0))
    check(f"noncentral_f(arr,7,arr) {n}", lambda r, a=pos: r.noncentral_f(a, 7.0, a / 2.0))
    check(f"standard_t(arr) {n}", lambda r, a=pos: r.standard_t(a))
    check(f"vonmises(arr,arr) {n}", lambda r, a=pos: r.vonmises(a - 3.0, a * 10.0))
    check(f"vonmises(0,tiny kappa) {n}", lambda r, a=small: r.vonmises(0.0, a * 1e-9))
    check(f"pareto(arr) {n}", lambda r, a=pos: r.pareto(a))
    check(f"weibull(arr incl 0) {n}", lambda r, a=pos: r.weibull(np.where(np.arange(len(a)) % 7 == 0, 0.0, a)))
    check(f"power(arr) {n}", lambda r, a=pos: r.power(a))
    check(f"rayleigh(arr) {n}", lambda r, a=pos: r.rayleigh(a))
    check(f"laplace(arr,arr) {n}", lambda r, a=pos: r.laplace(a, a / 2.0))
    check(f"gumbel(arr,2) {n}", lambda r, a=pos: r.gumbel(a, 2.0))
    check(f"logistic(0,arr) {n}", lambda r, a=pos: r.logistic(0.0, a))
    check(f"wald(arr,arr) {n}", lambda r, a=pos: r.wald(a, a[::-1].copy()))
    check(f"triangular(arr,arr,arr) {n}", lambda r, a=pos: r.triangular(a - 1.0, a, a + 2.0))
    check(f"triangular(0,arr,6) {n}", lambda r, a=pos: r.triangular(0.0, a, 6.0))
    check(f"negative_binomial(arr,arr) {n}", lambda r, a=pos, u=unit: r.negative_binomial(a, u))
    check(f"geometric(arr) {n}", lambda r, u=unit: r.geometric(u))
    check(f"zipf(arr) {n}", lambda r, a=pos: r.zipf(a + 1.05))
    check(f"logseries(arr) {n}", lambda r, u=unit: r.logseries(u * 0.98))
for label, call in {
    "beta (40,1) x (1,30)": lambda r: r.beta(np.linspace(0.5, 3, 40).reshape(40, 1), np.linspace(0.2, 2, 30).reshape(1, 30)),
    "beta size (3,500)": lambda r: r.beta(np.linspace(0.5, 3, 500), 1.5, size=(3, 500)),
    "weibull strided": lambda r: r.weibull(np.linspace(0.5, 3, 1000)[::3]),
    "gumbel F-order": lambda r: r.gumbel(np.asfortranarray(np.linspace(0, 3, 600).reshape(20, 30)), 1.0),
    "zipf scalar 1.1": lambda r: r.zipf(1.1, 3000), "zipf scalar 1.5": lambda r: r.zipf(1.5, 3000), "zipf scalar 2": lambda r: r.zipf(2.0, 3000),
    "zipf arr 1.1": lambda r: r.zipf(np.full(500, 1.1)),
    "beta scalar 1e-200": lambda r: r.beta(1e-200, 1e-200, 300), "beta scalar 1e-310": lambda r: r.beta(1e-310, 1e-310, 300),
    "beta scalar 3e-104,1e-104": lambda r: r.beta(3e-104, 1e-104, 300), "beta arr tiny": lambda r: r.beta(np.full(200, 1e-200), 1e-200),
    "geometric scalar .5": lambda r: r.geometric(0.5, 3000), "logseries scalar .9": lambda r: r.logseries(0.9, 3000),
    "beta arr a<=0": lambda r: r.beta(np.array([1.0, 0.0]), 2.0), "beta arr nan": lambda r: r.beta(np.array([1.0, np.nan]), 2.0),
    "beta arr inf": lambda r: r.beta(np.array([1.0, np.inf]), 2.0), "chisquare arr -1": lambda r: r.chisquare(np.array([1.0, -1.0])),
    "weibull arr -0.0": lambda r: r.weibull(np.array([1.0, -0.0])), "weibull arr nan": lambda r: r.weibull(np.array([1.0, np.nan])),
    "vonmises kappa<0": lambda r: r.vonmises(0.0, np.array([1.0, -1.0])), "vonmises mu nan": lambda r: r.vonmises(np.array([0.0, np.nan]), 1.0),
    "laplace scale<0": lambda r: r.laplace(0.0, np.array([1.0, -1.0])), "wald mean 0": lambda r: r.wald(np.array([1.0, 0.0]), 1.0),
    "triangular left>mode": lambda r: r.triangular(np.array([0.0, 2.0]), 1.0, 3.0), "triangular left==right": lambda r: r.triangular(np.array([0.0, 3.0]), 3.0, 3.0),
    "triangular empty out": lambda r: r.triangular(np.array([5.0]), 1.0, 3.0, size=(0,)),
    "negative_binomial p=0": lambda r: r.negative_binomial(5.0, np.array([0.5, 0.0])), "negative_binomial n<=0": lambda r: r.negative_binomial(np.array([5.0, 0.0]), 0.5),
    "geometric p>1": lambda r: r.geometric(np.array([0.5, 1.5])), "geometric p nan": lambda r: r.geometric(np.array([0.5, np.nan])),
    "zipf a<=1": lambda r: r.zipf(np.array([2.0, 1.0])), "logseries p=1": lambda r: r.logseries(np.array([0.5, 1.0])),
    "size mismatch": lambda r: r.pareto(np.linspace(1, 3, 10), size=(2, 3)), "complex param": lambda r: r.pareto(np.array([1 + 1j, 2])),
    "keyword args": lambda r: r.noncentral_f(dfnum=np.linspace(1, 3, 50), dfden=7.0, nonc=np.linspace(0, 2, 50)),
    "list param": lambda r: r.standard_t([1.0, 2.0, 3.0]),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 436,
            "the legacy distribution broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy distribution broadcasts diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The legacy inverse formula has observable rounding at small p, including C's signed
/// indefinite result once log(1-p) rounds to zero. Check both scalar and array-parameter
/// routes, crossing the fill chunk boundary, without losing the following RNG stream.
#[test]
fn legacy_geometric_small_probabilities_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def drawn(m, seed, p, form):
    r = m.random.RandomState(seed)
    if form == "scalar":
        value = r.geometric(p)
    elif form == "bulk":
        value = r.geometric(p, (3, 3000))
    else:
        value = r.geometric(np.full((3, 3000), p))
    a = np.asarray(value)
    return type(value).__name__, a.dtype.str, a.shape, a.tobytes(), r.random_sample(3).tobytes()
for seed in (0, 42, 12345):
    for p in (1e-7, 1e-10, 1e-17, np.nextafter(1/3, 0), 1/3, 1.0):
        for form in ("scalar", "bulk", "array"):
            cells += 1
            if drawn(fnp, seed, p, form) != drawn(np, seed, p, form):
                bad.append(f"seed={seed} p={p} {form}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 54, "the legacy geometric probe drifted");
        assert!(
            bad.is_empty(),
            "legacy geometric differs from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// UD-GEOMETRIC-SEARCH-STALL: a restored MT19937 state can draw the largest uniform and
/// leave geometric's rounded CDF permanently below it. Do not invoke NumPy on those cells:
/// fnp stops at the first stalled term, retaining exactly one uniform per output. All
/// terminating boundary cells still compare with NumPy, including the next three uniforms.
#[test]
fn geometric_search_stall_answers_where_numpy_never_returns() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def make(m, kind, word):
    key = np.random.RandomState(0).get_state()[1].copy()
    # Tempering this word yields 0xffffffff; two such raw words yield 1 - 2**-53.
    key[:8] = word
    if kind == "legacy":
        r = m.random.RandomState(0)
        r.set_state(("MT19937", key, 0, 0, 0.0))
        return r
    bg = m.random.MT19937(0)
    bg.state = {"bit_generator": "MT19937", "state": {"key": key, "pos": 0}}
    return m.random.Generator(bg)
def uniforms(r, kind, n):
    return r.random_sample(n) if kind == "legacy" else r.random(n)
def drawn(m, kind, word, p, form):
    r = make(m, kind, word)
    if form == "scalar":
        value = r.geometric(p)
    elif form == "bulk":
        value = r.geometric(p, (2, 2))
    else:
        value = r.geometric(np.full((2, 2), p))
    a = np.asarray(value)
    return a.dtype.str, a.shape, a.tobytes(), uniforms(r, kind, 3).tobytes()
for kind in ("legacy", "modern"):
    for word, u in ((0x12dd9bb3, 1 - 2**-53), (0, 0.0)):
        cells += 1
        for m in (fnp, np):
            if not np.array_equal(uniforms(make(m, kind, word), kind, 4), np.full(4, u)):
                bad.append(f"{kind} state does not draw {u}")
        for p in (1/3, 0.5, 0.75, 0.9, 1.0):
            for form in ("scalar", "bulk", "array"):
                cells += 1
                if drawn(fnp, kind, word, p, form) != drawn(np, kind, word, p, form):
                    bad.append(f"{kind} u={u} p={p} {form}")
    for p, count in ((0.33333666666666667, 91), (0.38687720490923644, 76)):
        for form in ("scalar", "bulk", "array"):
            cells += 1
            shape, n = ((), 1) if form == "scalar" else ((2, 2), 4)
            expected = np.full(shape, count, dtype=np.int64)
            r = make(np, kind, 0x12dd9bb3)
            uniforms(r, kind, n)
            after = uniforms(r, kind, 3).tobytes()
            got = drawn(fnp, kind, 0x12dd9bb3, p, form)
            if got != (expected.dtype.str, shape, expected.tobytes(), after):
                bad.append(f"{kind} stalled p={p} {form}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 76, "the geometric search-stall probe drifted");
        assert!(
            bad.is_empty(),
            "geometric boundary handling is wrong: {bad:#?}"
        );
        Ok(())
    });
}

/// UD-LEGACY-ZIPF-LARGE-A: from `a = 1025` numpy's `legacy_random_zipf` never returns (`b =
/// 2**(a - 1)` overflows, every candidate is 1 and its acceptance test is NaN), so numpy is not
/// called there. fnp answers 1 without a draw, as numpy's modern `random_zipf` does for the same
/// `a`; the probe checks that against the Generator, and that RandomState still matches numpy's
/// legacy kernel just below the boundary (1024.5, where `b` is finite).
#[test]
fn legacy_zipf_past_a_1025_answers_one_where_numpy_never_returns() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def drawn(make, call):
    state = make()
    return np.asarray(call(state)).tobytes(), state.random_sample(3).tobytes()
for a in (1025.0, 1100.0, 1e300, np.inf):
    for size in (1, 5000):
        cells += 1
        ours = drawn(lambda: fnp.random.RandomState(4), lambda r: r.zipf(a, size))
        fresh = fnp.random.RandomState(4)
        expected = (np.ones(size, dtype=np.int64).tobytes(), fresh.random_sample(3).tobytes())
        modern = np.random.Generator(np.random.PCG64(4)).zipf(a, size)
        if ours != expected or not (modern == 1).all():
            bad.append(f"zipf({a}, {size})")
    cells += 1
    params = np.full(300, a)
    if not (np.asarray(fnp.random.RandomState(4).zipf(params)) == 1).all():
        bad.append(f"zipf(array of {a})")
for a in (1000.0, 1024.0, 1024.5):
    cells += 1
    ours = drawn(lambda: fnp.random.RandomState(4), lambda r: r.zipf(a, 2000))
    theirs = drawn(lambda: np.random.RandomState(4), lambda r: r.zipf(a, 2000))
    if ours != theirs:
        bad.append(f"zipf({a}) below the boundary")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 15, "the large-a zipf probe drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "legacy zipf around a = 1025 is wrong: {bad:#?}"
        );
        Ok(())
    });
}

/// Generator's continuous and discrete distributions with array parameters drawn natively (they
/// went to numpy's Generator through the state round trip: 1.25-2.49x numpy at 100 elements):
/// every modern kernel per element (standard_gamma at shape 0 and 1, gamma, beta's Johnk and
/// gamma branches, chisquare, f, noncentral_chisquare either side of df = 1 and at nonc = 0,
/// noncentral_f, standard_t, vonmises with kappa under 1e-8, under 1e-5 and over 1e6, pareto,
/// weibull with a zero shape, power, rayleigh, lognormal, laplace, gumbel, logistic with a zero
/// scale, wald, triangular, negative_binomial, geometric either side of p = 1/3, zipf, logseries
/// at p = 0, binomial with an array n, p or both) at sizes either side of a 4,096 chunk over
/// every bit generator, with broadcast and `size` shapes, strided and F-ordered parameters.
/// Negative cases (numpy's route and messages): a parameter out of range in one slot, NaN and
/// inf parameters, negative_binomial's Poisson bound, a float or negative binomial `n`, a
/// float32 dtype or `out=` on standard_gamma, a non-broadcastable `size`, complex parameters.
/// Each cell compares the result, the next draws and the bit generator's state.
#[test]
fn generator_continuous_and_discrete_broadcasts_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call, bgs=("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64")):
    global cells
    for bg in bgs:
        cells += 1
        ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call)
        theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call)
        if ours != theirs:
            bad.append(f"{label} {bg}")
for n in (5, 100, 4097):
    pos = np.linspace(0.3, 6.0, n)
    small = np.linspace(0.02, 0.9, n)
    unit = np.linspace(0.05, 1.0, n)
    ints = np.arange(n) % 60
    check(f"standard_gamma(arr incl 0, 1) {n}", lambda r, a=pos: r.standard_gamma(np.where(np.arange(len(a)) % 5 == 0, 0.0, np.where(np.arange(len(a)) % 5 == 1, 1.0, a))))
    check(f"gamma(small,arr) {n}", lambda r, a=pos, s=small: r.gamma(s, a))
    check(f"beta(arr,2) {n}", lambda r, a=pos: r.beta(a, 2.0))
    check(f"beta(small,small) {n}", lambda r, a=small: r.beta(a, a[::-1].copy()))
    check(f"chisquare(arr) {n}", lambda r, a=pos: r.chisquare(a))
    check(f"f(arr,arr) {n}", lambda r, a=pos: r.f(a, a[::-1].copy()))
    check(f"noncentral_chisquare(arr,arr) {n}", lambda r, a=pos: r.noncentral_chisquare(a, a / 3.0))
    check(f"noncentral_chisquare(small df, nonc incl 0) {n}", lambda r, a=small: r.noncentral_chisquare(a, np.where(np.arange(len(a)) % 4 == 0, 0.0, 2.0)))
    check(f"noncentral_f(arr,7,arr) {n}", lambda r, a=pos: r.noncentral_f(a, 7.0, a / 2.0))
    check(f"standard_t(arr) {n}", lambda r, a=pos: r.standard_t(a))
    check(f"vonmises(arr,arr) {n}", lambda r, a=pos: r.vonmises(a - 3.0, a * 10.0))
    check(f"vonmises(0, mixed kappa) {n}", lambda r, a=small: r.vonmises(1.0, np.choose(np.arange(len(a)) % 4, [a * 1e-9, a * 1e-6, a * 1e7, a * 3.0])))
    check(f"pareto(arr) {n}", lambda r, a=pos: r.pareto(a))
    check(f"weibull(arr incl 0) {n}", lambda r, a=pos: r.weibull(np.where(np.arange(len(a)) % 7 == 0, 0.0, a)))
    check(f"power(arr) {n}", lambda r, a=pos: r.power(a))
    check(f"rayleigh(arr) {n}", lambda r, a=pos: r.rayleigh(a))
    check(f"lognormal(arr,arr) {n}", lambda r, a=pos: r.lognormal(a - 3.0, a / 4.0))
    check(f"laplace(arr,arr) {n}", lambda r, a=pos: r.laplace(a, a / 2.0))
    check(f"gumbel(arr,2) {n}", lambda r, a=pos: r.gumbel(a, 2.0))
    check(f"logistic(0,arr incl 0) {n}", lambda r, a=pos: r.logistic(0.0, np.where(np.arange(len(a)) % 9 == 0, 0.0, a)))
    check(f"wald(arr,arr) {n}", lambda r, a=pos: r.wald(a, a[::-1].copy()))
    check(f"triangular(arr,arr,arr) {n}", lambda r, a=pos: r.triangular(a - 1.0, a, a + 2.0))
    check(f"triangular(0,arr,6) {n}", lambda r, a=pos: r.triangular(0.0, a, 6.0))
    check(f"negative_binomial(arr,arr) {n}", lambda r, a=pos, u=unit: r.negative_binomial(a, u))
    check(f"geometric(arr) {n}", lambda r, u=unit: r.geometric(u))
    check(f"zipf(arr) {n}", lambda r, a=pos: r.zipf(a + 1.05))
    check(f"logseries(arr incl 0) {n}", lambda r, u=unit: r.logseries(np.where(np.arange(len(u)) % 6 == 0, 0.0, u * 0.98)))
    check(f"binomial(arr n,.3) {n}", lambda r, k=ints: r.binomial(k, 0.3))
    check(f"binomial(45,arr p) {n}", lambda r, u=unit: r.binomial(45, u))
    check(f"binomial(both) {n}", lambda r, k=ints, u=unit: r.binomial(k * 20, u))
for label, call in {
    "beta (40,1) x (1,30)": lambda r: r.beta(np.linspace(0.5, 3, 40).reshape(40, 1), np.linspace(0.2, 2, 30).reshape(1, 30)),
    "beta size (3,500)": lambda r: r.beta(np.linspace(0.5, 3, 500), 1.5, size=(3, 500)),
    "weibull strided": lambda r: r.weibull(np.linspace(0.5, 3, 1000)[::3]),
    "gumbel F-order": lambda r: r.gumbel(np.asfortranarray(np.linspace(0, 3, 600).reshape(20, 30)), 1.0),
    "beta arr tiny": lambda r: r.beta(np.full(200, 1e-200), 1e-200), "beta arr underflow": lambda r: r.beta(np.full(200, 1e-3), 1e-3),
    "zipf arr 1.1": lambda r: r.zipf(np.full(500, 1.1)), "zipf arr large": lambda r: r.zipf(np.array([2.0, 1100.0, np.inf])),
    "standard_gamma f32": lambda r: r.standard_gamma(np.linspace(0.5, 3, 50), dtype=np.float32),
    "standard_gamma out": lambda r: r.standard_gamma(np.linspace(0.5, 3, 50), out=np.empty(50)),
    "standard_gamma dtype f64": lambda r: r.standard_gamma(np.linspace(0.5, 3, 50), dtype=np.float64),
    "binomial n uint32": lambda r: r.binomial(np.arange(500, dtype=np.uint32) % 30, 0.5),
    "binomial n float": lambda r: r.binomial(np.arange(500.0) % 30, 0.5),
    "binomial n<0": lambda r: r.binomial(np.arange(300) - 1, 0.5), "binomial p>1": lambda r: r.binomial(10, np.linspace(0, 1.01, 300)),
    "binomial size (3,400)": lambda r: r.binomial(np.arange(400) % 7, 0.4, size=(3, 400)),
    "negbin lam bound": lambda r: r.negative_binomial(np.array([5.0, 2.0 ** 40]), 0.1),
    "negbin lam bound pair": lambda r: r.negative_binomial(np.array([[5.0], [1e9]]), np.array([0.999, 1e-9])),
    "negbin p=1": lambda r: r.negative_binomial(np.array([5.0, 3.0]), 1.0),
    "beta arr a<=0": lambda r: r.beta(np.array([1.0, 0.0]), 2.0), "beta arr nan": lambda r: r.beta(np.array([1.0, np.nan]), 2.0),
    "beta arr inf": lambda r: r.beta(np.array([1.0, np.inf]), 2.0), "chisquare arr -1": lambda r: r.chisquare(np.array([1.0, -1.0])),
    "gamma shape -0.0": lambda r: r.gamma(np.array([1.0, -0.0]), 1.0), "weibull arr nan": lambda r: r.weibull(np.array([1.0, np.nan])),
    "vonmises kappa<0": lambda r: r.vonmises(0.0, np.array([1.0, -1.0])), "vonmises kappa nan": lambda r: r.vonmises(0.0, np.array([1.0, np.nan])),
    "vonmises kappa inf": lambda r: r.vonmises(0.0, np.array([1.0, np.inf])),
    "laplace scale<0": lambda r: r.laplace(0.0, np.array([1.0, -1.0])), "wald mean 0": lambda r: r.wald(np.array([1.0, 0.0]), 1.0),
    "triangular left>mode": lambda r: r.triangular(np.array([0.0, 2.0]), 1.0, 3.0), "triangular left==right": lambda r: r.triangular(np.array([0.0, 3.0]), 3.0, 3.0),
    "triangular empty out": lambda r: r.triangular(np.array([5.0]), 1.0, 3.0, size=(0,)),
    "negative_binomial p=0": lambda r: r.negative_binomial(5.0, np.array([0.5, 0.0])), "negative_binomial n<=0": lambda r: r.negative_binomial(np.array([5.0, 0.0]), 0.5),
    "geometric p>1": lambda r: r.geometric(np.array([0.5, 1.5])), "geometric p nan": lambda r: r.geometric(np.array([0.5, np.nan])),
    "zipf a<=1": lambda r: r.zipf(np.array([2.0, 1.0])), "logseries p=1": lambda r: r.logseries(np.array([0.5, 1.0])),
    "size mismatch": lambda r: r.pareto(np.linspace(1, 3, 10), size=(2, 3)), "complex param": lambda r: r.pareto(np.array([1 + 1j, 2])),
    "keyword args": lambda r: r.noncentral_f(dfnum=np.linspace(1, 3, 50), dfden=7.0, nonc=np.linspace(0, 2, 50)),
    "list param": lambda r: r.standard_t([1.0, 2.0, 3.0]), "0-d array": lambda r: r.chisquare(np.array(3.0)),
    "empty param": lambda r: r.gamma(np.array([]), 2.0),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 675,
            "the Generator distribution broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator distribution broadcasts diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// hypergeometric with array counts drawn natively in both APIs (numpy's route through the state
/// round trip: Generator 1.24-1.44x and RandomState 2.18-3.45x numpy at 100 elements): the modern
/// kernel's sampling and HRUA paths (HRUA only for 10 <= nsample <= total - 10) and the legacy
/// kernel's HYP and HRUA paths (HRUA above 10), zero ngood or nbad, counts at the 10**9 - 1 cap,
/// broadcast and `size` shapes, strided, narrow-int, uint32 and bool counts, over every bit
/// generator and two RandomState seeds. Negative cases (numpy's route and messages): float and
/// uint64 counts (numpy's TypeError), a negative count in one slot, `ngood + nbad < nsample`,
/// ngood or nbad at 10**9 (Generator only), an int64-overflowing total, legacy `nsample = 0`, a
/// non-broadcastable `size`. Each cell compares the result and the next draws.
#[test]
fn hypergeometric_array_counts_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call, draws):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, draws(state), sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        cells += 1
        draws = lambda g: (np.asarray(g.random(3)).tobytes(), repr(g.bit_generator.state))
        ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call, draws)
        theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call, draws)
        if ours != theirs:
            bad.append(f"Generator {label} {bg}")
    for name, make in (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9)))):
        cells += 1
        draws = lambda r: (np.asarray(r.random_sample(3)).tobytes(), r.get_state(legacy=False)["has_gauss"])
        ours = outcome(make(fnp), call, draws)
        theirs = outcome(make(np), call, draws)
        if ours != theirs:
            bad.append(f"RandomState {label} {name}")
for n in (5, 100, 4097):
    k = np.arange(n)
    check(f"small samples {n}", lambda r, k=k: r.hypergeometric(k % 40 + 1, 30, k % 9 + 1))
    check(f"hrua samples {n}", lambda r, k=k: r.hypergeometric(k % 400 + 20, 300, k % 50 + 11))
    check(f"near-total samples {n}", lambda r, k=k: r.hypergeometric(k % 40 + 10, 20, k % 40 + 25))
    check(f"mixed {n}", lambda r, k=k: r.hypergeometric(k % 1000, k % 700 + 5, k % 300 + 1))
    check(f"zero good or bad {n}", lambda r, k=k: r.hypergeometric(np.where(k % 3 == 0, 0, 50), np.where(k % 3 == 1, 0, 50), 7))
    check(f"big counts {n}", lambda r, k=k: r.hypergeometric(999_999_999 - k, 999_999_999 - 2 * k, k % 5000 + 1))
for label, call in {
    "broadcast (40,1) x (1,30)": lambda r: r.hypergeometric(np.arange(40).reshape(40, 1) + 30, np.arange(30).reshape(1, 30) + 10, 12),
    "size (3,400)": lambda r: r.hypergeometric(np.arange(400) % 50 + 20, 25, 15, size=(3, 400)),
    "strided": lambda r: r.hypergeometric(np.arange(3000)[::3] % 70 + 30, 40, 20),
    "uint32 counts": lambda r: r.hypergeometric(np.arange(300, dtype=np.uint32) % 60 + 20, np.uint32(40), 12),
    "int8 counts": lambda r: r.hypergeometric(np.arange(300, dtype=np.int8) % 60 + 20, 40, 12),
    "bool nsample": lambda r: r.hypergeometric(np.arange(300) % 60 + 20, 40, np.arange(300) % 2 == 0),
    "nsample 0": lambda r: r.hypergeometric(np.arange(300) % 60 + 20, 40, 0),
    "nsample 0 arr": lambda r: r.hypergeometric(50, 40, np.arange(300) % 7),
    "float counts": lambda r: r.hypergeometric(np.arange(300.0) + 20, 40, 12),
    "uint64 counts": lambda r: r.hypergeometric(np.arange(300, dtype=np.uint64) + 20, 40, 12),
    "negative ngood": lambda r: r.hypergeometric(np.array([20, -1]), 40, 12),
    "negative nbad": lambda r: r.hypergeometric(20, np.array([40, -1]), 12),
    "negative nsample": lambda r: r.hypergeometric(20, 40, np.array([12, -1])),
    "total < nsample": lambda r: r.hypergeometric(np.array([20, 2]), 3, 12),
    "ngood 1e9": lambda r: r.hypergeometric(np.array([20, 10 ** 9]), 40, 12),
    "nbad 1e9": lambda r: r.hypergeometric(20, np.array([40, 10 ** 9]), 12),
    "overflowing total": lambda r: r.hypergeometric(np.array([2 ** 62, 20]), np.array([2 ** 62, 40]), 12),
    "size mismatch": lambda r: r.hypergeometric(np.arange(10) + 20, 40, 12, size=(2, 3)),
    "empty": lambda r: r.hypergeometric(np.zeros(0, dtype=np.int64), 40, 12),
    "0-d arrays": lambda r: r.hypergeometric(np.array(20), np.array(40), np.array(12)),
    "list counts": lambda r: r.hypergeometric([20, 30, 40], 40, 12),
    "keywords": lambda r: r.hypergeometric(ngood=np.arange(50) + 20, nbad=40, nsample=12, size=None),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 280,
            "the hypergeometric broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "hypergeometric with array counts diverges from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// 8-bit, 16-bit and bool integer draws in both APIs, natively: numpy splits each 32-bit word
/// into four, two or thirty-two values (a buffer fresh for every call), masked for RandomState
/// and bool, Lemire for Generator's 8 and 16 bits. Legacy `randint` with these dtypes was numpy's
/// route (13.6-14.7x numpy at 10 values) and Generator's bool too (3.4x). Sizes around each word
/// boundary, one-value, small, near-full and full ranges, `endpoint`, size=None (a Python bool
/// for every bool spelling), and the bit generator's `uint32` buffer state after each call, with
/// and without a prior 32-bit draw. Negative cases (numpy's messages): low or high out of the
/// dtype's bounds, an empty range at every size, array bounds and a big-endian dtype (numpy's
/// route). Each cell compares the result, the next draws and the state.
#[test]
fn narrow_and_bool_integer_draws_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call, draws):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, draws(state), sorted({str(w.message)[:60] for w in caught})
def check(label, call, apis=("G", "L")):
    global cells
    if "G" in apis:
        for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
            cells += 1
            draws = lambda g: (np.asarray(g.random(3)).tobytes(), repr(g.bit_generator.state))
            ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call, draws)
            theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call, draws)
            if ours != theirs:
                bad.append(f"G {label} {bg}")
    if "L" in apis:
        for name, make in (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9)))):
            for prelude in (False, True):
                cells += 1
                def draws(r):
                    st = r.get_state(legacy=False)
                    return np.asarray(r.random_sample(3)).tobytes(), repr(st)
                def run(m, call=call, make=make, prelude=prelude):
                    state = make(m)
                    if prelude:
                        state.randint(0, 2 ** 31, dtype=np.uint32)
                    return state
                ours = outcome(run(fnp), call, draws)
                theirs = outcome(run(np), call, draws)
                if ours != theirs:
                    bad.append(f"L {label} {name} prelude={prelude}")
def draw(r, low, high, size, dtype, endpoint=False):
    if hasattr(r, "integers"):
        return r.integers(low, high, size, dtype=dtype, endpoint=endpoint)
    return r.randint(low, high + 1 if endpoint else high, size, dtype=dtype)
ranges = {
    "int8": [(-3, 4), (-128, 127), (-128, 128), (0, 1), (5, 6), (-100, 90)],
    "uint8": [(0, 7), (0, 255), (0, 256), (3, 4), (10, 200), (0, 129)],
    "int16": [(-3, 4), (-32768, 32767), (-32768, 32768), (7, 8), (-1000, 30000)],
    "uint16": [(0, 7), (0, 65535), (0, 65536), (9, 10), (100, 40000)],
    "bool": [(0, 2), (0, 1), (1, 2)],
}
for dtype, spans in ranges.items():
    for low, high in spans:
        for size in (None, 1, 3, 4, 5, 31, 32, 33, 100, 4097):
            check(f"{dtype} [{low},{high}) size={size}", lambda r, l=low, h=high, z=size, d=dtype: draw(r, l, h, z, d))
        check(f"{dtype} [{low},{high}) endpoint", lambda r, l=low, h=high, d=dtype: r.integers(l, h - 1, 37, dtype=d, endpoint=True), apis=("G",))
for spelling in (bool, np.bool_, "bool", "?"):
    check(f"bool spelling {spelling!r}", lambda r, s=spelling: draw(r, 0, 2, None, s))
    check(f"bool spelling {spelling!r} arr", lambda r, s=spelling: draw(r, 0, 2, 9, s))
for label, call in {
    "uint8 single arg": lambda r: (r.integers(200, size=50, dtype=np.uint8) if hasattr(r, "integers") else r.randint(200, size=50, dtype=np.uint8)),
    "size (3,5) int16": lambda r: draw(r, -5, 5, (3, 5), np.int16), "size 0 uint8": lambda r: draw(r, 5, 0, 0, np.uint8),
    "size (0,3) bool": lambda r: draw(r, 0, 2, (0, 3), bool),
    "uint8 low<0": lambda r: draw(r, -1, 5, 10, np.uint8), "uint8 high>256": lambda r: draw(r, 0, 257, 10, np.uint8),
    "int8 low<-128": lambda r: draw(r, -129, 5, 10, np.int8), "int16 high": lambda r: draw(r, 0, 40000, 10, np.int16),
    "bool high 3": lambda r: draw(r, 0, 3, 10, bool), "bool low -1": lambda r: draw(r, -1, 1, 10, bool),
    "uint8 empty range": lambda r: draw(r, 5, 5, 10, np.uint8), "bool empty range": lambda r: draw(r, 1, 1, 10, bool),
    "int16 empty range scalar": lambda r: draw(r, 3, 3, None, np.int16),
    "uint8 array bounds": lambda r: draw(r, np.arange(5), 10, None, np.uint8),
    "uint8 dtype string": lambda r: draw(r, 0, 10, 20, "u1"), "int16 dtype string": lambda r: draw(r, 0, 10, 20, "i2"),
    "big-endian int16": lambda r: draw(r, 0, 10, 20, ">i2"),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 2600,
            "the narrow-integer draw sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "8-bit, 16-bit or bool integer draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// `randint` / `integers` with ARRAY bounds for every integer dtype but uint64, natively
/// (`_rand_int64_broadcast` and the narrower `_rand_*_broadcast`): one draw per element in C order,
/// masked for RandomState and Lemire for the Generator, and for 8 / 16 bits and bool one 32-bit
/// word buffer that numpy carries across EVERY element of the call - so the sizes run past the
/// 4,096-element chunk the native fill works in, and each element's span is drawn from no-draw (1),
/// power-of-two, full-range and odd widths. A buffer restarted per chunk, or per element, gives
/// other values. Bounds as arrays, as a scalar low, as the single argument, broadcast against each
/// other and against `size`, and as int8 / uint16 / bool arrays; `endpoint` for the Generator.
/// Negative cases are numpy's: a bound outside the dtype, an empty range anywhere, float bounds and
/// uint64 (numpy's route), a zero size with bad bounds (an empty array) and a size the bounds do not
/// broadcast to. Each cell compares the result, the next draws and the state.
#[test]
fn array_bound_integer_draws_of_every_dtype_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call, draws):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, draws(state), sorted({str(w.message)[:60] for w in caught})
def check(label, call, apis=("G", "L")):
    global cells
    if "G" in apis:
        for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
            cells += 1
            draws = lambda g: (np.asarray(g.random(3)).tobytes(), repr(g.bit_generator.state))
            ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call, draws)
            theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call, draws)
            if ours != theirs:
                bad.append(f"G {label} {bg}")
    if "L" in apis:
        for name, make in (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9)))):
            for prelude in (False, True):
                cells += 1
                def draws(r):
                    st = r.get_state(legacy=False)
                    return np.asarray(r.random_sample(3)).tobytes(), repr(st)
                def run(m, make=make, prelude=prelude):
                    state = make(m)
                    if prelude:
                        state.randint(0, 2 ** 31, dtype=np.uint32)
                    return state
                ours = outcome(run(fnp), call, draws)
                theirs = outcome(run(np), call, draws)
                if ours != theirs:
                    bad.append(f"L {label} {name} prelude={prelude}")
def draw(r, low, high, size, dtype):
    if hasattr(r, "integers"):
        return r.integers(low, high, size, dtype=dtype)
    return r.randint(low, high, size, dtype=dtype)
def single(r, high, dtype):
    if hasattr(r, "integers"):
        return r.integers(high, dtype=dtype)
    return r.randint(high, dtype=dtype)
limits = {"int64": (-2**63, 2**63), "int32": (-2**31, 2**31), "uint32": (0, 2**32),
          "int16": (-2**15, 2**15), "uint16": (0, 2**16), "int8": (-128, 128), "uint8": (0, 256),
          "bool": (0, 2)}
spans = [1, 2, 3, 7, 8, 100, 255, 256, 257, 4097, 65535, 65536, 2**31, 2**32, 2**40]
def bounds_for(dtype, n, seed):
    lb, ub = limits[dtype]
    g = np.random.default_rng(seed)
    low, high = [], []
    for i in range(n):
        span = min(spans[int(g.integers(len(spans)))], ub - lb)
        first, last = (-2**40, 2**40) if dtype == "int64" else (lb, ub - span)
        low.append(int(g.integers(first, last + 1)))
        high.append(low[-1] + span)
    return np.array(low, dtype=np.int64), np.array(high, dtype=np.int64)
for dtype, (lb, ub) in limits.items():
    for n in (1, 5, 33, 4097, 9000):
        low, high = bounds_for(dtype, n, n)
        check(f"{dtype} n={n} arrays", lambda r, l=low, h=high, d=dtype: draw(r, l, h, None, d))
        check(f"{dtype} n={n} scalar low", lambda r, l=int(low.min()), h=high, d=dtype: draw(r, l, h, None, d))
        check(f"{dtype} n={n} single", lambda r, h=np.maximum(high, 1), d=dtype: single(r, h, d))
        check(f"{dtype} n={n} endpoint", lambda r, l=low, h=high - 1, d=dtype: r.integers(l, h, dtype=d, endpoint=True), apis=("G",))
    low, high = bounds_for(dtype, 12, 3)
    check(f"{dtype} (3,1) x (4,)", lambda r, l=low[:3].reshape(3, 1), h=np.maximum(high[:4], low[:3].max() + 1), d=dtype: draw(r, l, h, None, d))
    check(f"{dtype} size (2,3,4)", lambda r, l=low[:4], h=high[:4], d=dtype: draw(r, l, h, (2, 3, 4), d))
    if dtype != "int64":
        check(f"{dtype} low below", lambda r, l=np.r_[low[:4], lb - 1], h=np.r_[high[:4], lb + 1], d=dtype: draw(r, l, h, None, d))
        check(f"{dtype} high above", lambda r, l=low[:5], h=np.r_[high[:4], ub + 1], d=dtype: draw(r, l, h, None, d))
        check(f"{dtype} closed high at ub", lambda r, l=low[:4], h=np.r_[high[:3], ub], d=dtype: r.integers(l, h, dtype=d, endpoint=True), apis=("G",))
    check(f"{dtype} empty range", lambda r, l=low[:5], h=np.r_[high[:4], low[4]], d=dtype: draw(r, l, h, None, d))
    check(f"{dtype} float bounds", lambda r, l=low[:5].astype(float), h=high[:5].astype(float), d=dtype: draw(r, l, h, None, d))
    check(f"{dtype} size 0 bad bounds", lambda r, l=low[:4], h=low[:4], d=dtype: draw(r, l, h, 0, d))
    check(f"{dtype} size not broadcast", lambda r, l=low[:4], h=high[:4], d=dtype: draw(r, l, h, (5,), d))
for label, call in {
    "int8 bound arrays": lambda r: draw(r, np.array([-5, 0, 3], np.int8), np.array([0, 9, 100], np.int8), None, np.int16),
    "uint16 bound arrays": lambda r: draw(r, 0, np.array([1, 2, 300, 65535], np.uint16), None, np.uint16),
    "bool bound arrays": lambda r: draw(r, np.array([False, True, False]), np.array([True, True, True]) + 1, None, bool),
    "uint64 dtype": lambda r: draw(r, np.arange(4), 10, None, np.uint64),
    "dtype string i2": lambda r: draw(r, np.arange(6), 70, None, "i2"),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1918,
            "the array-bound integer draw sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "array-bound integer draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Three routes that ran numpy's sampler on a synced state, natively:
/// - Generator `choice` on an array with replacement and no `p`: numpy's indices are
///   `integers(0, pop, shape)`, taken along `axis`.
/// - Legacy `choice(..., replace=False, p=p)`: numpy's unique-index loop. Uniforms are redrawn for
///   the missing count, found entries are zeroed, and new indices are kept in order of first
///   appearance, so skewed and zero-holding `p` and a size equal to the non-zero count all take
///   several rounds.
/// - Generator `multinomial` with an array `n`: one row per element of `broadcast(n, size)`.
///
/// Each cell compares the result, the next draws and the state, against numpy's errors too
/// ("Fewer non-zero entries in p than size", bad sums, negative or float `n`, a size `n` does not
/// broadcast with).
#[test]
fn choice_and_multinomial_routes_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(state, call, draws):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(state)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.tobytes() if a.dtype != object else repr(v))
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, draws(state), sorted({str(w.message)[:60] for w in caught})
def check(label, call, apis):
    global cells
    if "G" in apis:
        for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
            cells += 1
            draws = lambda g: (np.asarray(g.random(3)).tobytes(), repr(g.bit_generator.state))
            ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call, draws)
            theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), call, draws)
            if ours != theirs:
                bad.append(f"G {label} {bg}")
    if "L" in apis:
        for name, make in (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9)))):
            cells += 1
            def draws(r):
                st = r.get_state(legacy=False)
                return np.asarray(r.random_sample(3)).tobytes(), repr(st)
            ours = outcome(make(fnp), call, draws)
            theirs = outcome(make(np), call, draws)
            if ours != theirs:
                bad.append(f"L {label} {name}")
floats = np.arange(1000.0) * 0.5
grid = np.arange(60).reshape(6, 10)
for size in (None, 1, 10, 10000, (3, 4), 0, (2, 0)):
    check(f"choice floats size={size}", lambda r, z=size: r.choice(floats, z), "G")
    check(f"choice grid axis0 size={size}", lambda r, z=size: r.choice(grid, z), "G")
    check(f"choice grid axis1 size={size}", lambda r, z=size: r.choice(grid, z, axis=1), "G")
check("choice list", lambda r: r.choice([3, 1, 4, 1, 5], 7), "G")
check("choice objects", lambda r: r.choice(np.array(["a", None, 3], dtype=object), 5), "G")
check("choice empty no samples", lambda r: r.choice(np.array([]), 0), "G")
check("choice empty samples", lambda r: r.choice(np.array([]), 3), "G")
g = np.random.default_rng(5)
weights = {
    "uniform": np.full(50, 1 / 50),
    "skewed": (lambda w: w / w.sum())(np.geomspace(1, 1e-6, 50)),
    "zeros": (lambda w: w / w.sum())(np.where(np.arange(50) % 3 == 0, 0.0, g.random(50))),
    "one heavy": (lambda w: w / w.sum())(np.r_[1e6, np.ones(49)]),
}
for wname, p in weights.items():
    nonzero = int(np.count_nonzero(p))
    for size in (None, 1, 5, 20, (2, 3), nonzero, 0):
        check(f"no-replace {wname} int size={size}", lambda r, p=p, z=size: r.choice(50, z, replace=False, p=p), "L")
    check(f"no-replace {wname} array", lambda r, p=p: r.choice(np.arange(100.0, 150.0), 12, replace=False, p=p), "L")
    check(f"no-replace {wname} list p", lambda r, p=p: r.choice(50, 8, replace=False, p=list(p)), "L")
check("no-replace too many nonzero", lambda r: r.choice(50, 40, replace=False, p=weights["zeros"]), "L")
check("no-replace bad sum", lambda r: r.choice(5, 2, replace=False, p=[0.5, 0.5, 0.5, 0.0, 0.0]), "L")
check("no-replace negative p", lambda r: r.choice(3, 2, replace=False, p=[1.5, -0.5, 0.0]), "L")
check("no-replace float32 p", lambda r: r.choice(4, 2, replace=False, p=np.full(4, 0.25, np.float32)), "L")
check("no-replace larger than pop", lambda r: r.choice(4, 5, replace=False, p=np.full(4, 0.25)), "L")
pv = [0.2, 0.3, 0.5]
for label, call in {
    "n (5,)": lambda r: r.multinomial(np.array([0, 1, 5, 20, 1000]), pv),
    "n list": lambda r: r.multinomial([5, 10] * 5, pv),
    "n (3,1) size (3,4)": lambda r: r.multinomial(np.array([[2], [7], [40]]), pv, size=(3, 4)),
    "n (4,) size (2,4)": lambda r: r.multinomial(np.arange(4) * 9, pv, size=(2, 4)),
    "n (4,) size (5,)": lambda r: r.multinomial(np.arange(4), pv, size=5),
    "n empty": lambda r: r.multinomial(np.array([], dtype=np.int64), pv),
    "n with zero pvals": lambda r: r.multinomial(np.array([10, 30, 50]), [0.0, 0.5, 0.0, 0.5]),
    "n big last": lambda r: r.multinomial(np.array([100, 2000]), [0.01, 0.01, 0.98]),
    "n single pval": lambda r: r.multinomial(np.array([3, 4]), [1.0]),
    "n int8": lambda r: r.multinomial(np.array([3, 4], np.int8), pv),
    "n negative": lambda r: r.multinomial(np.array([3, -1]), pv),
    "n float": lambda r: r.multinomial(np.array([3.0, 4.0]), pv),
    "n bad pvals": lambda r: r.multinomial(np.array([3, 4]), [0.6, 0.6, 0.1]),
    "n np int scalar": lambda r: r.multinomial(np.int64(7), pv, size=3),
    # n must broadcast INTO size: each of these broadcasts to a larger shape, numpy's ValueError
    # (its test_broadcast_size_error).
    "n (2,) size (2,1)": lambda r: r.multinomial([2, 2], [0.3, 0.7], size=(2, 1)),
    "n (4,) size (4,1)": lambda r: r.multinomial(np.arange(4), pv, size=(4, 1)),
    "n (3,1) size (3,)": lambda r: r.multinomial(np.array([[2], [7], [40]]), pv, size=3),
}.items():
    check(f"multinomial {label}", call, "G")
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 292,
            "the choice / multinomial route sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "choice / multinomial routes diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The Python type of a size=None integer draw. numpy returns a builtin type only for the
/// builtins themselves (`dtype in (bool, int)`: a Python bool / int) and a numpy scalar for every
/// other spelling of the same dtype (np.bool, 'bool', '?', np.dtype(bool), np.int64, 'i8'). The
/// bool route returned a Python bool for all of them (numpy's own test_respect_dtype_singleton,
/// under the drop-in harness). Each cell compares the qualified type, the value and the next
/// draws; size=() and size=1 arrays are the array-result controls.
#[test]
fn scalar_integer_draws_return_numpys_type_for_each_dtype_spelling() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def outcome(state, call, draws):
    try:
        v = call(state)
        a = np.asarray(v)
        got = (type(v).__module__, type(v).__name__, a.dtype.str, a.shape, a.tobytes())
    except Exception as exc:
        got = ("raise", type(exc).__name__, str(exc)[:100])
    return got, draws(state)
spellings = {
    "bool": bool, "np.bool": np.bool, "'bool'": "bool", "'?'": "?", "dtype(bool)": np.dtype(bool),
    "int": int, "np.int64": np.int64, "'i8'": "i8", "np.uint8": np.uint8,
}
g_draws = lambda g: (np.asarray(g.random(2)).tobytes(), repr(g.bit_generator.state))
l_draws = lambda r: np.asarray(r.random_sample(2)).tobytes()
for label, dt in spellings.items():
    hi = 2 if np.dtype(dt) == np.dtype(bool) else 100
    for size in (None, (), 1):
        for endpoint in (False, True):
            cells += 1
            call = lambda g, dt=dt, z=size, e=endpoint, hi=hi: g.integers(0, hi - e, size=z, dtype=dt, endpoint=e)
            if outcome(fnp.random.default_rng(3), call, g_draws) != outcome(np.random.default_rng(3), call, g_draws):
                bad.append(f"G integers {label} size={size} endpoint={endpoint}")
        cells += 1
        call = lambda r, dt=dt, z=size, hi=hi: r.randint(0, hi, size=z, dtype=dt)
        if outcome(fnp.random.RandomState(3), call, l_draws) != outcome(np.random.RandomState(3), call, l_draws):
            bad.append(f"L randint {label} size={size}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 81, "the scalar dtype sweep drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "scalar integer draws differ from numpy's type or value: {bad:#?}"
        );
        Ok(())
    });
}

/// Generator's float draws into `out=` arrays of every dtype: random, standard_normal,
/// standard_exponential and standard_gamma under each `dtype=` spelling (omitted, the types,
/// codes and names) into float64, float32, int64, float16, complex, bool, 2-D, F-order and
/// longdouble outputs. A matching array is filled (in memory order for F-order); any other raises
/// numpy's "Supplied output array has the wrong type" message. The out array's dtype is now
/// matched by kind and item size before its pure-Python `dtype.name` is read for the message.
/// Each cell compares the result or error and the next draws.
#[test]
fn random_float_out_arrays_of_every_dtype_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def outcome(m, call):
    g = m.random.Generator(m.random.PCG64(3))
    try:
        v = call(m, g)
        a = np.asarray(v)
        got = (a.dtype.str, a.shape, a.tobytes())
    except Exception as exc:
        got = ("raise", type(exc).__name__, str(exc)[:120])
    return got, np.asarray(g.random(2)).tobytes()
outs = {"f64": lambda: np.empty(7), "f32": lambda: np.empty(7, np.float32), "i64": lambda: np.empty(7, np.int64),
        "f16": lambda: np.empty(7, np.float16), "c128": lambda: np.empty(7, np.complex128), "bool": lambda: np.empty(7, bool),
        "f64 2-D": lambda: np.empty((2, 3)), "f32 F": lambda: np.asfortranarray(np.empty((2, 3), np.float32)),
        "longdouble": lambda: np.empty(7, np.longdouble)}
for method in ("random", "standard_normal", "standard_exponential"):
    for dt in (None, np.float64, np.float32, "f4", "float64"):
        for label, make in outs.items():
            cells += 1
            def call(m, g, method=method, dt=dt, make=make):
                kw = {} if dt is None else {"dtype": dt}
                return getattr(g, method)(out=make(), **kw)
            if outcome(fnp, call) != outcome(np, call):
                bad.append(f"{method} dtype={dt} out={label}")
for dt in (None, np.float32):
    for label, make in outs.items():
        cells += 1
        def call(m, g, dt=dt, make=make):
            kw = {} if dt is None else {"dtype": dt}
            return g.standard_gamma(2.0, out=make(), **kw)
        if outcome(fnp, call) != outcome(np, call):
            bad.append(f"standard_gamma dtype={dt} out={label}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 153, "the out= dtype sweep drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "random float draws into out= arrays diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Generator's float32 samplers natively (they were numpy's route: 6.4-16.9x numpy at size=None
/// and 10 values): standard_normal and standard_exponential (ziggurat and inverse CDF) on numpy's
/// float32 ziggurat tables, and standard_gamma at shapes 0, below 1, 1 and above, over every bit
/// generator with and without a prior 32-bit draw (the `next_uint32` buffer), at size=None (a
/// Python float), 0-d, small and 20,000 draws (the tail and wedge branches). Negative cases
/// (numpy's route and messages): non-float32 `out=`, size mismatch, strided `out`, negative /
/// -0.0 / NaN / infinite / overflowing shapes, array shapes, a non-str method. Each cell compares
/// the result, the next draws and the bit generator's state.
#[test]
fn float32_standard_draws_match_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        for prelude in (False, True):
            cells += 1
            def run(m, bg=bg, prelude=prelude):
                g = m.random.Generator(getattr(m.random, bg)(9))
                if prelude:
                    g.integers(0, 2 ** 31, dtype=np.uint32)
                return g
            if outcome(run(fnp), call) != outcome(run(np), call):
                bad.append(f"{label} {bg} prelude={prelude}")
f32 = np.float32
for size in (None, (), 1, 3, 7, (3, 4), 1000, 20000):
    check(f"standard_normal size={size}", lambda g, z=size: g.standard_normal(z, dtype=f32))
    check(f"standard_exponential zig size={size}", lambda g, z=size: g.standard_exponential(z, dtype=f32))
    check(f"standard_exponential inv size={size}", lambda g, z=size: g.standard_exponential(z, dtype=f32, method="inv"))
    for shape in (0.0, 0.001, 0.3, 0.999, 1.0, 1.5, 7.0, 100.0):
        check(f"standard_gamma({shape}) size={size}", lambda g, z=size, s=shape: g.standard_gamma(s, z, dtype=f32))
for label, call in {
    "normal dtype str": lambda g: g.standard_normal(50, dtype="float32"), "normal dtype f4": lambda g: g.standard_normal(50, dtype="f4"),
    "normal positional dtype": lambda g: g.standard_normal(50, np.float32),
    "exp method None": lambda g: g.standard_exponential(50, dtype=f32, method=None),
    "exp method other": lambda g: g.standard_exponential(50, dtype=f32, method="other"),
    "exp method bytes": lambda g: g.standard_exponential(50, dtype=f32, method=b"zig"),
    "normal out f32": lambda g: g.standard_normal(dtype=f32, out=np.empty(40, f32)),
    "normal out f32 F": lambda g: g.standard_normal(dtype=f32, out=np.asfortranarray(np.empty((5, 8), f32))),
    "normal out f64 wrong": lambda g: g.standard_normal(dtype=f32, out=np.empty(40)),
    "normal out size mismatch": lambda g: g.standard_normal(10, dtype=f32, out=np.empty(40, f32)),
    "normal out strided": lambda g: g.standard_normal(dtype=f32, out=np.empty(80, f32)[::2]),
    "exp out f32": lambda g: g.standard_exponential(dtype=f32, out=np.empty(40, f32)),
    "gamma out f32": lambda g: g.standard_gamma(2.0, dtype=f32, out=np.empty(40, f32)),
    "gamma out F": lambda g: g.standard_gamma(2.0, dtype=f32, out=np.asfortranarray(np.empty((5, 8), f32))),
    "gamma shape -1": lambda g: g.standard_gamma(-1.0, 5, dtype=f32), "gamma shape -0.0": lambda g: g.standard_gamma(-0.0, 5, dtype=f32),
    "gamma shape nan": lambda g: g.standard_gamma(np.nan, 5, dtype=f32), "gamma shape inf": lambda g: g.standard_gamma(np.inf, 5, dtype=f32),
    "gamma shape 1e39": lambda g: g.standard_gamma(1e39, 5, dtype=f32), "gamma shape int": lambda g: g.standard_gamma(3, 5, dtype=f32),
    "gamma shape array": lambda g: g.standard_gamma(np.linspace(0.5, 3, 20), dtype=f32),
    "gamma shape tiny": lambda g: g.standard_gamma(1e-40, 5, dtype=f32),
    "gamma shape near 1": lambda g: g.standard_gamma(1.0000000001, 50, dtype=f32),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 1110, "the float32 draw sweep drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "float32 standard draws diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Generator.permuted as numpy runs it: `x.copy(order='K')` (or `out` checked and copied into),
/// then a Fisher-Yates shuffle of each slice along `axis` in place, the slices in C order of
/// the other coordinates, or with no axis one shuffle of every element in memory order. Six
/// dtypes over 1-D, strided, reversed, C, F, transposed, sliced and 3-D layouts at every axis;
/// strings, structured, datetime, object, list, empty and 0-d inputs; `out=` arrays of each
/// layout and a wider dtype. Negative cases (numpy's route and messages): an unsafe-cast,
/// mis-shaped, read-only or non-array `out`, a tuple / float / bool / out-of-range axis. Each cell
/// compares the result's bytes, dtype, shape and C / F layout, whether it IS `out`, that x is
/// untouched, `out`'s contents, the next draws and the bit generator's state. The former route
/// (an index shuffle gathered with `take`) failed 558 of these 1,299 cells: every result
/// C-ordered where numpy keeps x's layout, and with no axis an F-ordered x shuffled in C order.
#[test]
fn permuted_shuffles_in_place_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, make_x, axis, make_out):
    x = make_x()
    x_before = x.copy() if isinstance(x, np.ndarray) else None
    out = make_out() if make_out else None
    kw = {} if axis == "omit" else {"axis": axis}
    if make_out:
        kw["out"] = out
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = gen.permuted(x, **kw)
            a = np.asarray(v)
            raw = a.tobytes() if a.dtype.kind != "O" else repr(a.tolist())
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.flags.f_contiguous, raw, v is out)
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:80])
    x_same = x_before is None or (np.asarray(x).tobytes() == x_before.tobytes() if x_before.dtype.kind != "O" else True)
    out_state = None
    if isinstance(out, np.ndarray):
        out_state = out.tobytes() if out.dtype.kind != "O" else repr(out.tolist())
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, x_same, out_state, after, sorted({str(w.message)[:60] for w in caught})
def check(label, make_x, axis="omit", make_out=None, bgs=("PCG64", "MT19937", "SFC64")):
    global cells
    for bg in bgs:
        cells += 1
        ours = outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), make_x, axis, make_out)
        theirs = outcome(np.random.Generator(getattr(np.random, bg)(9)), make_x, axis, make_out)
        if ours != theirs:
            bad.append(f"{label} axis={axis} {bg}")
base = np.arange(60)
layouts = {
    "1-D": lambda d: base.astype(d),
    "1-D strided": lambda d: base.astype(d)[::3],
    "1-D reversed": lambda d: base.astype(d)[::-1],
    "2-D C": lambda d: base.astype(d).reshape(6, 10),
    "2-D F": lambda d: np.asfortranarray(base.astype(d).reshape(6, 10)),
    "2-D T": lambda d: base.astype(d).reshape(6, 10).T,
    "2-D cols": lambda d: base.astype(d).reshape(6, 10)[:, ::2],
    "3-D C": lambda d: base.astype(d).reshape(3, 4, 5),
    "3-D F": lambda d: np.asfortranarray(base.astype(d).reshape(3, 4, 5)),
    "3-D swapped": lambda d: base.astype(d).reshape(3, 4, 5).swapaxes(0, 2),
}
for dtype in (np.float64, np.int32, np.uint8, bool, np.complex128, np.float16):
    for name, make in layouts.items():
        ndim = make(dtype).ndim
        for axis in ["omit", None] + list(range(-ndim, ndim)):
            check(f"{np.dtype(dtype).name} {name}", lambda m=make, d=dtype: m(d), axis)
for label, make_x in {
    "S5": lambda: np.array([b"ab", b"cd", b"efg", b"h", b"ijklm"] * 4).reshape(4, 5),
    "U3": lambda: np.array(["ab", "cd", "efg", "h", "ijk"] * 4).reshape(4, 5),
    "structured": lambda: np.array([(i, float(i)) for i in range(12)], dtype=[("a", "i4"), ("b", "f8")]).reshape(3, 4),
    "datetime": lambda: np.arange(12).astype("M8[D]").reshape(3, 4),
    "object": lambda: np.array([1, "a", 2.0, None, 3, 4] * 2, dtype=object).reshape(3, 4),
    "list": lambda: [[1, 2, 3], [4, 5, 6]],
    "empty": lambda: np.zeros((0, 4)), "empty axis": lambda: np.zeros((3, 0)),
    "0-d": lambda: np.array(5.0), "big": lambda: np.arange(200000.0).reshape(400, 500),
}.items():
    for axis in ("omit", 0, 1, -1):
        check(label, make_x, axis)
x2 = lambda: np.arange(24.0).reshape(4, 6)
for label, make_out in {
    "out C": lambda: np.zeros((4, 6)), "out F": lambda: np.asfortranarray(np.zeros((4, 6))),
    "out strided": lambda: np.zeros((4, 12))[:, ::2], "out int (unsafe)": lambda: np.zeros((4, 6), np.int64),
    "out wrong shape": lambda: np.zeros((6, 4)), "out readonly": lambda: np.broadcast_to(np.zeros(6), (4, 6)),
    "out list": lambda: [[0.0] * 6] * 4, "out f32 (unsafe)": lambda: np.zeros((4, 6), np.float32),
    "out complex": lambda: np.zeros((4, 6), np.complex128),
}.items():
    for axis in ("omit", 0, 1):
        check(label, x2, axis, make_out)
for label, axis in {"axis tuple": (1,), "axis float": 1.0, "axis np.int64": np.int64(1), "axis 2": 2, "axis -3": -3, "axis bool": True}.items():
    check(label, x2, axis)
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 1299, "the permuted sweep drifted: {cells} cells");
        assert!(bad.is_empty(), "permuted diverges from numpy: {bad:#?}");
        Ok(())
    });
}

/// RandomState.shuffle / permutation / choice(replace=False) as numpy's legacy code runs them:
/// a 1-D array's elements and a C-contiguous array's rows swapped in place, `permutation(int)`
/// as a shuffled `arange`, a 1-D array permuted as a shuffled copy (or itself when empty), seven
/// dtypes over ten layouts, strings / structured / datetime / object / list / nested list / tuple
/// / str inputs, the integer forms of `permutation`, and `choice` without replacement. Each cell
/// compares the result, whether it IS x, x afterwards, the next draws and the full state over
/// three bit generators. Negative cases with numpy's state: an empty array returns before any
/// draw (this drew one per row of a (5, 0) array); a tuple or str draws once before numpy's
/// item assignment raises (the delegate kept the state from before the call when numpy raised);
/// a read-only or 0-d array.
#[test]
fn legacy_shuffle_and_permutation_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def snapshot(v):
    if isinstance(v, np.ndarray):
        raw = v.tobytes() if v.dtype.kind != "O" else repr(v.tolist())
        return ("ndarray", v.dtype.str, v.shape, v.flags.c_contiguous, raw)
    return (type(v).__name__, repr(v))
def outcome(make_state, op, make_x):
    state = make_state()
    x = make_x()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = op(state, x)
            got = (snapshot(v), v is x, snapshot(x) if isinstance(x, np.ndarray) else repr(x))
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:80])
    st = state.get_state(legacy=False)
    after = (np.asarray(state.random_sample(3)).tobytes(), repr(st))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, op, make_x):
    global cells
    for name, make in (("seed 0", lambda m: m.random.RandomState(0)), ("PCG64", lambda m: m.random.RandomState(m.random.PCG64(9))), ("SFC64", lambda m: m.random.RandomState(m.random.SFC64(3)))):
        cells += 1
        if outcome(lambda: make(fnp), op, make_x) != outcome(lambda: make(np), op, make_x):
            bad.append(f"{label} {name}")
shuffle = lambda r, x: r.shuffle(x)
permutation = lambda r, x: r.permutation(x)
base = np.arange(60)
inputs = {
    "1-D": lambda d: base.astype(d), "1-D strided": lambda d: base.astype(d)[::3], "1-D reversed": lambda d: base.astype(d)[::-1],
    "2-D C": lambda d: base.astype(d).reshape(6, 10), "2-D F": lambda d: np.asfortranarray(base.astype(d).reshape(6, 10)),
    "2-D T": lambda d: base.astype(d).reshape(6, 10).T, "2-D cols": lambda d: base.astype(d).reshape(6, 10)[:, ::2],
    "3-D C": lambda d: base.astype(d).reshape(3, 4, 5), "big 1-D": lambda d: np.arange(100000).astype(d),
    "big 2-D": lambda d: np.arange(200000).astype(d).reshape(1000, 200),
}
for dtype in (np.float64, np.int64, np.int32, np.uint8, bool, np.complex128, np.float16):
    for name, make in inputs.items():
        check(f"shuffle {np.dtype(dtype).name} {name}", shuffle, lambda m=make, d=dtype: m(d))
        check(f"permutation {np.dtype(dtype).name} {name}", permutation, lambda m=make, d=dtype: m(d))
others = {
    "S5": lambda: np.array([b"ab", b"cd", b"efg", b"h", b"ijklm"] * 4),
    "U3 2-D": lambda: np.array(["ab", "cd", "efg", "h", "ijk"] * 4).reshape(4, 5),
    "structured": lambda: np.array([(i, float(i)) for i in range(12)], dtype=[("a", "i4"), ("b", "f8")]),
    "datetime": lambda: np.arange(12).astype("M8[D]"),
    "object": lambda: np.array([1, "a", 2.0, None, 3, 4], dtype=object),
    "object 2-D": lambda: np.array([1, "a", 2.0, None, 3, 4], dtype=object).reshape(3, 2),
    "empty": lambda: np.zeros(0), "empty rows (5,0)": lambda: np.zeros((5, 0)), "empty (0,5)": lambda: np.zeros((0, 5)),
    "single": lambda: np.array([7.0]), "0-d": lambda: np.array(5.0), "read-only": lambda: np.broadcast_to(np.arange(5.0), (5,)),
    "list": lambda: [1, 2, 3, 4, 5], "nested list": lambda: [[1, 2], [3, 4], [5, 6]], "tuple": lambda: (1, 2, 3),
    "str": lambda: "abcde",
}
for label, make_x in others.items():
    check(f"shuffle {label}", shuffle, make_x)
    check(f"permutation {label}", permutation, make_x)
for label, value in {"int 0": 0, "int 1": 1, "int 10": 10, "int 100000": 100000, "int -3": -3, "bool": True, "np.int64": np.int64(7), "np.uint8": np.uint8(9), "float": 5.0}.items():
    check(f"permutation {label}", permutation, lambda v=value: v)
for label, op in {
    "choice noreplace": lambda r, x: r.choice(1000, 50, replace=False),
    "choice noreplace big": lambda r, x: r.choice(100000, 10000, replace=False),
    "choice noreplace all": lambda r, x: r.choice(20, 20, replace=False),
    "choice noreplace size None": lambda r, x: r.choice(20, replace=False),
    "choice noreplace 2-D size": lambda r, x: r.choice(100, (3, 4), replace=False),
    "choice noreplace array": lambda r, x: r.choice(np.arange(50.0) * 2, 10, replace=False),
    "choice noreplace too many": lambda r, x: r.choice(5, 10, replace=False),
}.items():
    check(label, op, lambda: None)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 564,
            "the legacy shuffle sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "legacy shuffle / permutation diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Generator.integers with array bounds and an int64 result drawn natively (it went to numpy
/// through the state round trip: 2.1-2.7x numpy at 100 elements): array low, high, both, high
/// omitted, `endpoint` (equal bounds included, a zero span), strided and broadcast-shaped bounds,
/// `size`, spans either side of 2^32 (the 32- and 64-bit Lemire paths), the full int64 range with
/// `endpoint`, narrow and bool bounds, `dtype=int`, over every bit generator. Each cell compares
/// the result, the next draws and the bit generator's state. Negative cases (numpy's route and
/// errors): `low >= high` anywhere, uint64 / float / object bounds, int32 or uint8 dtypes, a `size`
/// the bounds do not broadcast to, lists and 0-d arrays.
#[test]
fn generator_integers_broadcast_fills_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        cells += 1
        if outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call) != outcome(np.random.Generator(getattr(np.random, bg)(9)), call):
            bad.append(f"{label} {bg}")
I64MIN, I64MAX = -2 ** 63, 2 ** 63 - 1
for n in (5, 2048, 4097, 10000):
    ns = np.arange(n) % 60
    check(f"integers(0, arr) {n}", lambda g, ns=ns: g.integers(0, ns + 1))
    check(f"integers(arr, 2**40) {n}", lambda g, ns=ns: g.integers(ns - 100, 2 ** 40))
    check(f"integers(arr) {n}", lambda g, ns=ns: g.integers(ns + 1))
    check(f"integers(-arr, arr, endpoint) {n}", lambda g, ns=ns: g.integers(-ns, ns, endpoint=True))
    check(f"integers(arr, arr) endpoint equal {n}", lambda g, ns=ns: g.integers(ns, ns, endpoint=True))
    check(f"integers strided {n}", lambda g, ns=ns: g.integers(0, np.repeat(ns + 3, 3)[::3]))
    check(f"integers dtype int {n}", lambda g, ns=ns: g.integers(0, ns + 1, dtype=int))
    check(f"integers dtype int64 {n}", lambda g, ns=ns: g.integers(0, ns + 1, dtype=np.int64))
for label, call in {
    "(60,1) x (1,100)": lambda g: g.integers(np.arange(60).reshape(60, 1), np.arange(100, 200).reshape(1, 100)),
    "size (2,5000)": lambda g: g.integers(0, np.arange(1, 5001), size=(2, 5000)),
    "span 2**32-1": lambda g: g.integers(np.zeros(3000, dtype=np.int64), 2 ** 32 - 1, endpoint=True),
    "span 2**32": lambda g: g.integers(np.zeros(3000, dtype=np.int64), 2 ** 32, endpoint=True),
    "span 2**32+1": lambda g: g.integers(np.zeros(3000, dtype=np.int64), 2 ** 32 + 1),
    "full int64 endpoint": lambda g: g.integers(np.full(3000, I64MIN), I64MAX, endpoint=True),
    "0..2**63-1": lambda g: g.integers(np.zeros(3000, dtype=np.int64), I64MAX),
    "low int8": lambda g: g.integers(np.arange(3000, dtype=np.int8) % 100, 1000),
    "low uint32": lambda g: g.integers(np.arange(3000, dtype=np.uint32), 10 ** 6),
    "low bool": lambda g: g.integers(np.arange(3000) % 2 == 0, 5),
    "low uint64": lambda g: g.integers(np.arange(3000, dtype=np.uint64), 10 ** 6),
    "low float": lambda g: g.integers(np.zeros(3000), 5),
    "low>=high": lambda g: g.integers(np.arange(3000), np.arange(3000)),
    "low>high endpoint": lambda g: g.integers(np.arange(1, 3001), np.arange(3000), endpoint=True),
    "low>=high one": lambda g: g.integers(np.arange(3000), np.where(np.arange(3000) == 2999, 0, 10 ** 6)),
    "empty": lambda g: g.integers(np.zeros(0, dtype=np.int64), 5),
    "size mismatch": lambda g: g.integers(0, np.arange(1, 3001), size=(2, 3)),
    "dtype int32 arrays": lambda g: g.integers(0, np.arange(1, 3001), dtype=np.int32),
    "dtype uint8 arrays": lambda g: g.integers(0, np.arange(1, 3001) % 200 + 1, dtype=np.uint8),
    "high above int64": lambda g: g.integers(0, np.array([2 ** 63], dtype=object)),
    "list bounds": lambda g: g.integers([0, 5, 10], [3, 9, 20]),
    "0-d arrays": lambda g: g.integers(np.array(3), np.array(9)),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 270,
            "the Generator integers broadcast sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator integers broadcasts diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// The Generator's standard_exponential (ziggurat and inverse CDF) / standard_gamma / gamma /
/// chisquare / lognormal / rayleigh / pareto / power / weibull filling numpy's output in place,
/// over every bit generator, sizes either side of the 1,024-element direct fill, `out=` arrays in C
/// and F order, gamma with a zero shape and an infinite or NaN scale (numpy's `scale * 0` - the
/// negative x86 NaN for infinity, which fnp used to return positive), non-finite shapes, and
/// weibull's a = 0. Each cell compares the result, its contiguity, the next draws and the bit
/// generator's state. Negative cases: numpy's parameter messages ("shape < 0", "scale < 0",
/// "df <= 0", "sigma < 0", "a <= 0", "a < 0" - fnp raised one generic message) at fill sizes.
#[test]
fn generator_gamma_family_and_transforms_fill_numpys_output_like_numpy() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
import warnings
bad, cells = [], 0
def outcome(gen, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            v = call(gen)
            a = np.asarray(v)
            got = (type(v).__name__, a.dtype.str, a.shape, a.flags.c_contiguous, a.tobytes())
        except Exception as exc:
            got = ("raise", type(exc).__name__, str(exc)[:100])
    after = (np.asarray(gen.random(3)).tobytes(), repr(gen.bit_generator.state))
    return got, after, sorted({str(w.message)[:60] for w in caught})
def check(label, call):
    global cells
    for bg in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
        cells += 1
        if outcome(fnp.random.Generator(getattr(fnp.random, bg)(9)), call) != outcome(np.random.Generator(getattr(np.random, bg)(9)), call):
            bad.append(f"{label} {bg}")
def out_call(name, dims, order, **kw):
    def call(g):
        out = np.empty(dims, order=order)
        r = getattr(g, name)(out=out, **kw)
        return (r is out, out.copy(order="K"))
    return call
for size in (None, (), 5, 1023, 1024, 4097, 70000, (2, 3, 700), (0, 5)):
    check(f"standard_exponential {size}", lambda g, z=size: g.standard_exponential(z))
    check(f"standard_exponential inv {size}", lambda g, z=size: g.standard_exponential(z, method="inv"))
    for shape in (0.0, 0.4, 1.0, 2.5, np.inf, np.nan):
        check(f"standard_gamma({shape}) {size}", lambda g, z=size, s=shape: g.standard_gamma(s, z))
    for shape, scale in ((2.0, 1.5), (0.4, 3.0), (0.0, np.inf), (0.0, np.nan), (0.0, 2.0), (1.0, 0.0), (np.inf, 2.0)):
        check(f"gamma({shape}, {scale}) {size}", lambda g, z=size, s=shape, c=scale: g.gamma(s, c, z))
    for df in (0.5, 3.0, 10.0):
        check(f"chisquare({df}) {size}", lambda g, z=size, df=df: g.chisquare(df, z))
    check(f"lognormal {size}", lambda g, z=size: g.lognormal(0.3, 0.7, z))
    check(f"rayleigh {size}", lambda g, z=size: g.rayleigh(2.0, z))
    check(f"pareto {size}", lambda g, z=size: g.pareto(3.0, z))
    check(f"power {size}", lambda g, z=size: g.power(2.5, z))
    for a in (0.0, 0.5, 2.0):
        check(f"weibull({a}) {size}", lambda g, z=size, a=a: g.weibull(a, z))
for method, kw in (("standard_exponential", {}), ("standard_exponential", {"method": "inv"}), ("standard_gamma", {"shape": 2.5})):
    for dims in ((5,), (40, 40), (100, 50)):
        for order in ("C", "F"):
            check(f"{method} {kw} out {dims} {order}", out_call(method, dims, order, **kw))
for label, call in {
    "standard_gamma -1": lambda g: g.standard_gamma(-1.0, 5000), "standard_gamma -0.0": lambda g: g.standard_gamma(-0.0, 5000),
    "gamma scale -1": lambda g: g.gamma(1.0, -1.0, 5000), "gamma shape -1": lambda g: g.gamma(-1.0, 1.0, 5000),
    "chisquare 0": lambda g: g.chisquare(0.0, 5000), "chisquare -1": lambda g: g.chisquare(-1.0, 5000),
    "lognormal sigma -1": lambda g: g.lognormal(0.0, -1.0, 5000), "rayleigh -1": lambda g: g.rayleigh(-1.0, 5000),
    "pareto 0": lambda g: g.pareto(0.0, 5000), "power 0": lambda g: g.power(0.0, 5000), "weibull -1": lambda g: g.weibull(-1.0, 5000),
    "lognormal sigma nan": lambda g: g.lognormal(0.0, np.nan, 5000), "rayleigh nan": lambda g: g.rayleigh(np.nan, 5000),
}.items():
    check(label, call)
result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 1280,
            "the Generator gamma-family sweep drifted: {cells} cells"
        );
        assert!(
            bad.is_empty(),
            "Generator gamma family / transforms diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Every Generator and RandomState distribution called with a parameter outside numpy's
/// constraint raises numpy's exception with numpy's own message: the `check_constraint` texts
/// ("p <= 0, p > 1 or p contains NaNs", "dfnum <= 0", "nonc < 0", "left > mode", "kappa < 0",
/// "a <= 1 or a is NaN", ...) and the per-distribution ones (hypergeometric's "ngood + nbad <
/// nsample", triangular's "left == right"). 22 of the Generator's raised fnp's one generic
/// "parameter is out of valid bounds" message.
#[test]
fn random_distribution_errors_carry_numpys_messages() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
calls = {
    "beta(-1,1)": lambda g: g.beta(-1.0, 1.0, 5), "beta(1,-1)": lambda g: g.beta(1.0, -1.0, 5), "beta(0,1)": lambda g: g.beta(0.0, 1.0, 5),
    "binomial(-1,.5)": lambda g: g.binomial(-1, 0.5, 5), "binomial(5,1.5)": lambda g: g.binomial(5, 1.5, 5), "binomial(5,nan)": lambda g: g.binomial(5, np.nan, 5),
    "chisquare(-1)": lambda g: g.chisquare(-1.0, 5), "dirichlet([-1,1])": lambda g: g.dirichlet([-1.0, 1.0], 5),
    "exponential(-1)": lambda g: g.exponential(-1.0, 5), "f(-1,1)": lambda g: g.f(-1.0, 1.0, 5), "f(1,0)": lambda g: g.f(1.0, 0.0, 5),
    "gamma(-1)": lambda g: g.gamma(-1.0, 1.0, 5), "geometric(0)": lambda g: g.geometric(0.0, 5), "geometric(1.5)": lambda g: g.geometric(1.5, 5),
    "gumbel(0,-1)": lambda g: g.gumbel(0.0, -1.0, 5), "hypergeometric(-1,5,3)": lambda g: g.hypergeometric(-1, 5, 3, 5),
    "hypergeometric(5,5,20)": lambda g: g.hypergeometric(5, 5, 20, 5), "hypergeometric(5,5,0)": lambda g: g.hypergeometric(5, 5, 0, 5),
    "laplace(0,-1)": lambda g: g.laplace(0.0, -1.0, 5), "logistic(0,-1)": lambda g: g.logistic(0.0, -1.0, 5),
    "lognormal(0,-1)": lambda g: g.lognormal(0.0, -1.0, 5), "logseries(1.5)": lambda g: g.logseries(1.5, 5), "logseries(-0.1)": lambda g: g.logseries(-0.1, 5),
    "negative_binomial(0,.5)": lambda g: g.negative_binomial(0.0, 0.5, 5), "negative_binomial(5,0)": lambda g: g.negative_binomial(5.0, 0.0, 5),
    "negative_binomial(5,1.5)": lambda g: g.negative_binomial(5.0, 1.5, 5),
    "noncentral_chisquare(0,1)": lambda g: g.noncentral_chisquare(0.0, 1.0, 5), "noncentral_chisquare(1,-1)": lambda g: g.noncentral_chisquare(1.0, -1.0, 5),
    "noncentral_f(0,1,1)": lambda g: g.noncentral_f(0.0, 1.0, 1.0, 5), "noncentral_f(1,1,-1)": lambda g: g.noncentral_f(1.0, 1.0, -1.0, 5),
    "normal(0,-1)": lambda g: g.normal(0.0, -1.0, 5), "pareto(-1)": lambda g: g.pareto(-1.0, 5), "poisson(-1)": lambda g: g.poisson(-1.0, 5),
    "power(-1)": lambda g: g.power(-1.0, 5), "rayleigh(-1)": lambda g: g.rayleigh(-1.0, 5), "standard_gamma(-1)": lambda g: g.standard_gamma(-1.0, 5),
    "standard_t(0)": lambda g: g.standard_t(0.0, 5), "standard_t(-1)": lambda g: g.standard_t(-1.0, 5),
    "triangular(1,0,2)": lambda g: g.triangular(1.0, 0.0, 2.0, 5), "triangular(0,3,2)": lambda g: g.triangular(0.0, 3.0, 2.0, 5),
    "triangular(1,1,1)": lambda g: g.triangular(1.0, 1.0, 1.0, 5), "uniform(0,inf)": lambda g: g.uniform(0.0, np.inf, 5),
    "vonmises(0,-1)": lambda g: g.vonmises(0.0, -1.0, 5), "wald(0,1)": lambda g: g.wald(0.0, 1.0, 5), "wald(1,0)": lambda g: g.wald(1.0, 0.0, 5),
    "weibull(-1)": lambda g: g.weibull(-1.0, 5), "zipf(1)": lambda g: g.zipf(1.0, 5), "zipf(nan)": lambda g: g.zipf(np.nan, 5),
    "multinomial(-1,[.5,.5])": lambda g: g.multinomial(-1, [0.5, 0.5], 5), "multinomial(5,[.7,.7])": lambda g: g.multinomial(5, [0.7, 0.7], 5),
}
def outcome(state, call):
    try:
        call(state)
        return "ok"
    except Exception as exc:
        return f"{type(exc).__name__}: {str(exc)[:80]}"
for api, make in (("Generator", lambda m: m.random.Generator(m.random.PCG64(1))), ("RandomState", lambda m: m.random.RandomState(1))):
    for label, call in calls.items():
        cells += 1
        ours, theirs = outcome(make(fnp), call), outcome(make(np), call)
        if ours != theirs:
            bad.append(f"{api} {label}: {ours} != {theirs}")
result = (cells, bad)
"#,
        )?;
        assert_eq!(cells, 100, "the message sweep drifted: {cells} cells");
        assert!(
            bad.is_empty(),
            "random distribution errors diverge from numpy: {bad:#?}"
        );
        Ok(())
    });
}

/// Evidence probe for `DIV-RANDOM-PYCLASS-INTEROP` in `docs/DIVERGENCES.md`:
/// `fnp_python.random.Generator`, `RandomState`, and bit generators are standalone PyO3
/// `#[pyclass]` types (not subclasses/instances of NumPy's RNG classes), do not expose a
/// NumPy `.capsule` (`PyCapsule`), and `fnp_python.random.seed()` updates FrankenNumPy's
/// internal `_rand` without mutating `numpy.random.mtrand._rand`. One-way consumption of a
/// NumPy bit generator by `fnp_python.random.Generator` remains supported.
#[test]
fn random_pyclass_interop_divergence_is_isolated_from_numpy_types() {
    with_fnp_and_numpy(|py, module, numpy| {
        let (cells, bad) = run_sweep(
            py,
            &module,
            &numpy,
            r#"
bad, cells = [], 0
def check(label, cond):
    global cells
    cells += 1
    if not cond:
        bad.append(label)

fnp_gen = fnp.random.default_rng(0)
fnp_rs = fnp.random.RandomState(0)
check("Generator is not numpy.random.Generator", not isinstance(fnp_gen, np.random.Generator))
check("RandomState is not numpy.random.RandomState", not isinstance(fnp_rs, np.random.RandomState))

for bg_name in ("PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"):
    bg = getattr(fnp.random, bg_name)(0)
    check(f"{bg_name} is not numpy.random.BitGenerator", not isinstance(bg, np.random.BitGenerator))
    check(f"{bg_name} exposes no capsule", not hasattr(bg, "capsule"))
    try:
        np.random.Generator(bg)
        check(f"numpy.random.Generator({bg_name}) raises AttributeError", False)
    except AttributeError as exc:
        check(f"numpy.random.Generator({bg_name}) mentions capsule", "capsule" in str(exc))

# One-way consumption works: fnp Generator accepts a NumPy BitGenerator and matches its draw.
check(
    "fnp Generator consumes numpy PCG64 bit-identically",
    fnp.random.Generator(np.random.PCG64(0)).random() == np.random.Generator(np.random.PCG64(0)).random(),
)

# fnp.random.seed() updates fnp's internal _rand without mutating numpy.random.mtrand._rand.
saved_np_state = np.random.get_state()
saved_fnp_state = fnp.random.get_state()
try:
    np.random.seed(20261214)
    np_state_before = np.random.get_state()
    expected_np_draw = np.random.random_sample(3).tobytes()
    np.random.set_state(np_state_before)

    fnp.random.seed(0)
    _ = fnp.random.random_sample(3)

    actual_np_draw = np.random.random_sample(3).tobytes()
    check("fnp.random.seed does not mutate numpy.random.mtrand._rand", actual_np_draw == expected_np_draw)
finally:
    np.random.set_state(saved_np_state)
    fnp.random.set_state(saved_fnp_state)

# Documented workaround: NumPy's own RNG constructors satisfy isinstance checks.
check("workaround default_rng satisfies isinstance", isinstance(np.random.default_rng(0), np.random.Generator))
check("workaround RandomState satisfies isinstance", isinstance(np.random.RandomState(0), np.random.RandomState))

result = (cells, bad)
"#,
        )?;
        assert_eq!(
            cells, 21,
            "random pyclass interop probe cell count drifted: {cells}"
        );
        assert!(
            bad.is_empty(),
            "random pyclass interop probe failed: {bad:#?}"
        );
        Ok(())
    });
}
