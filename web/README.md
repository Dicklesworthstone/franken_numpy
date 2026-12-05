# franken-numpy.com

The website for FrankenNumPy: a home page in six chapters with live figures, and the README set as a book at `/docs/`, searchable with Pagefind. Most figures on the home page run FrankenNumPy's own crates in the browser, compiled to WebAssembly, and compare their answers with NumPy's. Each figure carries badges saying where its numbers come from.

## Build and preview

Run these in `web/` with Bun, and with the repository's pinned nightly Rust toolchain for the engine.

```sh
bun install --frozen-lockfile
bun run wasm     # engine/ -> engine/dist/fnp-web.wasm
bun run dev      # build, index, check, then serve out/ at http://localhost:4321
```

`bun run build` writes static pages to `out/`, indexes the docs with Pagefind, then runs `src/check.ts`. The check requires one `h1` per page, unique ids, every internal link and anchor resolving, and a share card on every page. Pages read without JavaScript; the figures need it.

## Where the numbers come from

Nothing on the page is typed in by hand. `src/data.ts` reads it all when the site is built:

| Source | What it gives the page |
| --- | --- |
| `crates/*` | Lines, `#[test]` counts, public functions, `forbid(unsafe_code)` and dependencies, per crate |
| `.beads/issues.jsonl`, `git` | Closed beads, commits, the build's commit |
| `artifacts/perf-scorecard-2026-10-08.json` | The speed scorecard |
| `artifacts/loss-map-2026-10-08-{pool,serial}.json` | The loss map |
| `artifacts/dropin-numpy-suite-2026-10-08.json` | NumPy's own test suite, run with fnp_python swapped in |
| `docs/DIVERGENCES.md` | The divergence ledger |
| `src/oracle/numpy.json` | NumPy's own answers, captured by `src/oracle/capture.py` |
| `src/oracle/tiers.json` | Which `numpy.__all__` names fnp_python answers with its own object, probed by `src/oracle/tiers.py` |
| `README.md` | The docs pages |

### The NumPy oracle

`src/oracle/capture.py` prints NumPy's answers for the figures: `numpy.__all__` and each name's kind, the promotion table, random draws for every bit generator, seed and distribution, `numpy.save` bytes, and what `numpy.load` does with ten crafted files. Run it on the oracle the project's CI pins (Linux x86-64, `numpy<2.5`):

```sh
ssh <linux-x86_64-host> python3 - < src/oracle/capture.py > src/oracle/numpy.json
```

`src/oracle/tiers.py` needs a build of fnp_python on `PYTHONPATH`:

```sh
cargo build -p fnp-python --release --features python-extension   # then copy the cdylib to fnp_python.so
PYTHONPATH=<dir> python src/oracle/tiers.py > src/oracle/tiers.json
```

## The engine

`engine/` is a crate of its own, outside the product workspace and its gates: `fnp-web`, a WASI command that reads one JSON request on stdin and writes one JSON reply on stdout. It calls fnp-ndarray, fnp-dtype, fnp-random and fnp-io unchanged (`broadcast`, `promote`, `rng`, `raw`, `npy_save`, `npy_load`). `src/client/wasi.ts` is the browser's side: just enough WASI preview1 to run it, with no network or disk access. `engine/build.sh` builds it for `wasm32-wasip1` and shrinks it with `wasm-opt` when installed.

## Layout

| Path | Holds |
| --- | --- |
| `src/home.ts`, `src/chapters/` | The home page: the hero, then one file per chapter |
| `src/figures/` | One module per figure, mounted when it nears the screen (`src/client/home.ts`) |
| `src/styles/` | One stylesheet per chapter, appended to `static/home.css` at build time |
| `src/docs.ts` | The README split at its `##` headings into pages, with its anchors resolved |
| `src/stills.ts` | The share cards and the touch icon, photographed in Chrome from a running preview |
| `static/` | The shared stylesheet and script, the docs stylesheet and the icon |

## Share cards

`media/share/` holds a 1200 × 630 card and a 1200 × 600 card for the home page and the docs. With a preview running:

```sh
bun run stills    # STILLS_URL=<origin> for another host
```

## Publish

`bun run deploy` builds the site and publishes it to the Cloudflare Worker in `wrangler.jsonc`. The Worker (`worker.js`) serves franken-numpy.com, redirects www to it, and gives `.wasm` files their content type. It also sets cache lifetimes: a year for found files under `/assets/`, `/data/` and `/wasm/`, whose names carry a content hash, and a week for the fonts. A 404 is never cached. Build the engine first (`bun run wasm`) if it has changed.
