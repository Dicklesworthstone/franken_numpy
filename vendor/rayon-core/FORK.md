# FrankenNumPy's Rayon patch

The base is the crates.io release of `rayon-core` 1.13.0, upstream revision
`7af20d7692d5decbcb4adcaa079cd607e3e50814`. The upstream license files are
included here.

On Unix, the parent records pool ownership before initialization. A child
that inherits that state reports one thread to numeric dispatch and executes
Rayon joins inline. This also covers parallel iterators and slice sorts that
enter a join without an explicit thread-count gate. The child callback only
marks the inherited state. Cold forks initialize normally in each process.

When upgrading Rayon, review the scheduler calls used by its iterator and
sort implementations and run `parallel_kernels_survive_warm_parent_fork`.
The fallback covers the blocking kernel primitives used by FrankenNumPy.
General-purpose asynchronous Rayon jobs require a fresh process.
