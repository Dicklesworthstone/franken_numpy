/**
 * Every number the site states, read from the repository when the site is built: the crates
 * themselves, the checked-in measurement artifacts, the divergence ledger and NumPy's own
 * answers captured by src/oracle/capture.py. Nothing here is typed in by hand except the
 * dates of the artifacts it reads.
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";

export const root = resolve(import.meta.dir, "../..");
const read = (path: string) => readFileSync(join(root, path), "utf8");
const json = <T = any>(path: string): T => JSON.parse(read(path));

/* ---------- Release ---------- */
/** The `version` key of the `[workspace.package]` table, read within that table only. */
export const version = (() => {
  const table = read("Cargo.toml").split(/^\[workspace\.package\]\s*$/m)[1]?.split(/^\[/m)[0] ?? "";
  const found = table.match(/^version\s*=\s*"([^"]+)"/m)?.[1];
  if (!found) throw Error("Cargo.toml has no [workspace.package] version");
  return found;
})();
const git = (...args: string[]) =>
  new TextDecoder().decode(Bun.spawnSync(["git", "-C", root, ...args]).stdout).trim();
export const head = git("rev-parse", "--short=9", "HEAD");
export const headDate = git("log", "-1", "--format=%ad", "--date=short");
export const toolchain = read("rust-toolchain.toml").match(/channel\s*=\s*"([^"]+)"/)![1]!;

/* ---------- The crates ---------- */
function walk(dir: string, out: string[] = []) {
  if (!existsSync(dir)) return out;
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path, out);
    else if (name.endsWith(".rs")) out.push(path);
  }
  return out;
}
const count = (files: string[], re: RegExp) =>
  files.reduce((n, f) => n + (readFileSync(f, "utf8").match(re)?.length ?? 0), 0);
const lines = (files: string[]) => files.reduce((n, f) => n + readFileSync(f, "utf8").split("\n").length - 1, 0);

export interface Crate {
  name: string;
  lines: number;
  tests: number;
  pubFns: number;
  forbidsUnsafe: boolean;
  /** The fnp crates this crate's manifest depends on (none of them are dev-dependencies). */
  deps: string[];
  role: string;
}
/** The variants of fnp-dtype's `DType` enum; its promotion table pairs every one with every other. */
export const dtypeCount = (() => {
  const body = read("crates/fnp-dtype/src/lib.rs").match(/pub enum DType \{([^}]*)\}/)?.[1];
  const n = body?.split("\n").filter((l) => /^\s*[A-Z]\w*,\s*$/.test(l)).length ?? 0;
  if (!n) throw Error("crates/fnp-dtype/src/lib.rs has no `pub enum DType`");
  return n;
})();
const ROLES: Record<string, string> = {
  "fnp-dtype": `${dtypeCount} dtypes, the ${dtypeCount ** 2}-pair promotion table and the five casting rules`,
  "fnp-ndarray": "The Stride Calculus Engine: shapes, strides, broadcasting, reshape and views",
  "fnp-iter": "Transfer-loop selection, overlap-safe copies and the nditer state machine",
  "fnp-ufunc": "Elementwise ops, reductions, sorting, FFT, einsum, polynomials, strings, masked and datetime arrays",
  "fnp-linalg": "Solvers and decompositions in pure Rust: LU, QR, SVD, eig, Cholesky, lstsq, batched and complex",
  "fnp-random-core": "SeedSequence and PCG64DXSM with no dependencies at all",
  "fnp-random": "Five bit generators and NumPy's distribution algorithms, stream for stream",
  "fnp-io": ".npy and .npz reading and writing with hard bounds, text I/O and memmap",
  "fnp-runtime": "Strict and hardened modes, the decision engine and its evidence ledger",
  "fnp-conformance": "The NumPy oracle harness: differential, metamorphic, adversarial and witness suites",
  "fnp-python": "The PyO3 module, fnp_python: every name in numpy.__all__",
};
export const crateOrder = [
  "fnp-dtype",
  "fnp-ndarray",
  "fnp-iter",
  "fnp-ufunc",
  "fnp-linalg",
  "fnp-random-core",
  "fnp-random",
  "fnp-io",
  "fnp-runtime",
  "fnp-conformance",
  "fnp-python",
];
export const crateStats: Crate[] = crateOrder.map((name) => {
  const dir = join(root, "crates", name);
  const src = walk(join(dir, "src"));
  const tests = walk(join(dir, "tests"));
  const manifest = readFileSync(join(dir, "Cargo.toml"), "utf8");
  const deps = [...manifest.matchAll(/^(fnp-[a-z-]+)\s*=/gm)].map((m) => m[1]!).filter((d) => crateOrder.includes(d));
  const lib = readFileSync(join(dir, "src/lib.rs"), "utf8");
  return {
    name,
    lines: lines(src),
    tests: count([...src, ...tests], /^\s*#\[test\]/gm),
    pubFns: count(src, /^\s*pub fn /gm),
    forbidsUnsafe: /#!\[forbid\(unsafe_code\)\]/.test(lib),
    deps: [...new Set(deps)],
    role: ROLES[name] ?? "",
  };
});
export const code = {
  crates: crateStats.length,
  lines: crateStats.reduce((n, c) => n + c.lines, 0),
  tests: crateStats.reduce((n, c) => n + c.tests, 0),
  pubFns: crateStats.reduce((n, c) => n + c.pubFns, 0),
  safeCrates: crateStats.filter((c) => c.forbidsUnsafe).length,
  shards: readdirSync(join(root, "crates/fnp-python/tests")).filter((f) => /^conformance_.*\.rs$/.test(f)).length,
};

/**
 * fnp-python's unsafe blocks and items, counted as the hygiene test counts them (lines of
 * `crates/fnp-python/src/*.rs` that match its pattern), and the ceiling that test asserts.
 */
export const pyUnsafe = (() => {
  const hygiene = read("crates/fnp-conformance/tests/codebase_hygiene.rs");
  const ceiling = Number(hygiene.match(/unsafe_count\s*<=\s*(\d+)/)?.[1]);
  if (!ceiling) throw Error("codebase_hygiene.rs has no `unsafe_count <= N` ceiling");
  const dir = join(root, "crates/fnp-python/src");
  const files = readdirSync(dir).filter((f) => f.endsWith(".rs")).map((f) => join(dir, f));
  const pattern = /\bunsafe\s*(\{|fn|impl|trait|extern\b)/;
  const found = files.reduce((n, f) => n + readFileSync(f, "utf8").split("\n").filter((l) => pattern.test(l)).length, 0);
  if (found > ceiling) throw Error(`fnp-python has ${found} unsafe blocks and items, above the hygiene ceiling of ${ceiling}`);
  return { count: found, ceiling };
})();

/** The page's own engine: which product crates web/engine builds into WebAssembly, and its size. */
export const engine = (() => {
  const wasm = join(root, "web/engine/dist/fnp-web.wasm");
  const manifest = read("web/engine/Cargo.toml");
  const direct = [...manifest.matchAll(/^(fnp-[a-z-]+)\s*=/gm)].map((m) => m[1]!);
  // Every fnp crate the engine compiles in: the ones it names, and the ones those depend on.
  const all = new Set<string>();
  const visit = (name: string) => {
    if (all.has(name)) return;
    all.add(name);
    for (const d of crateStats.find((c) => c.name === name)?.deps ?? []) visit(d);
  };
  direct.forEach(visit);
  const crates = crateOrder.filter((c) => all.has(c));
  const bytes = existsSync(wasm) ? readFileSync(wasm) : new Uint8Array();
  return { crates, bytes: bytes.length, gzip: Bun.gzipSync(bytes, { level: 9 }).length };
})();

/** The CI gates as `.github/workflows/ci.yml` names its jobs, by number: G1 to G9. */
export const ciGates = (() => {
  const named = [...read(".github/workflows/ci.yml").matchAll(/^\s+name:\s*"(G\d+): ([^"]+)"/gm)].map((m) => [m[1]!, m[2]!] as const);
  const gates = new Map(named);
  if (gates.size !== 9) throw Error(`ci.yml names ${gates.size} gates, not nine`);
  return gates;
})();

/** The fixture cases CI gate G3 runs through the Rust engine (README, CI Gate Topology). */
export const g3Cases = json<unknown[]>("crates/fnp-conformance/fixtures/ufunc_input_cases.json").length;

/** Fuzz crates and their targets: every `[[bin]]` in a fuzz manifest is one target. */
export const fuzz = (() => {
  const manifests = [join(root, "fuzz/Cargo.toml"), ...crateOrder.map((c) => join(root, "crates", c, "fuzz/Cargo.toml"))].filter(existsSync);
  const targets = manifests.reduce((n, m) => n + (readFileSync(m, "utf8").match(/^\[\[bin\]\]/gm)?.length ?? 0), 0);
  return { crates: manifests.length, targets };
})();

/** `#[test]` functions in the files a glob names, from the repository root. */
function testsIn(pattern: string) {
  let n = 0;
  for (const f of new Bun.Glob(pattern).scanSync({ cwd: root })) n += readFileSync(join(root, f), "utf8").match(/^\s*#\[test\]/gm)?.length ?? 0;
  return n;
}
/**
 * The four layers of the README's conformance methodology, each counted from the files that hold it: the differential
 * layer as the fnp_python parity shards run against a live NumPy (crates/fnp-python/tests/conformance_*.rs), the
 * metamorphic layer as each crate's tests/metamorphic_*.rs, the adversarial layer as the fuzz targets, and the witness
 * layer as each crate's tests/golden_*.rs, the pinned outputs. The build stops if a layer's files have moved.
 */
export const conformanceLayers = (() => {
  const layers = {
    differential: testsIn("crates/fnp-python/tests/conformance_*.rs"),
    metamorphic: testsIn("crates/*/tests/metamorphic_*.rs"),
    adversarial: fuzz.targets,
    witness: testsIn("crates/*/tests/golden_*.rs"),
  };
  const empty = Object.entries(layers).filter(([, n]) => !n);
  if (empty.length) throw Error(`The ${empty.map(([k]) => k).join(", ")} conformance layer counted no tests: its files have moved`);
  return layers;
})();

/** The CPython versions the frankennumpy wheel declares, from pyproject.toml's classifiers: ["3.13", "3.14"]. */
export const pythons = (() => {
  const found = [...read("pyproject.toml").matchAll(/"Programming Language :: Python :: (3\.\d+)"/g)].map((m) => m[1]!);
  if (!found.length) throw Error("pyproject.toml declares no CPython 3.x version");
  return found;
})();

/* ---------- NumPy's own test suite with fnp_python swapped in ---------- */
interface DropinModule {
  module: string;
  aa_pass: number;
  aa_total: number;
  swap_pass: number;
  swap_total: number;
  divergences: string[];
}
const dropinRaw = json<{ modules: number; aa_pass: number; aa_failed: number; swap_pass: number; divergences: number; unowned: number; per_module: DropinModule[] }>(
  "artifacts/dropin-numpy-suite-2026-10-08.json",
);
export const dropin = {
  date: "2026-10-08",
  modules: dropinRaw.modules,
  numpyPass: dropinRaw.aa_pass,
  swapPass: dropinRaw.swap_pass,
  divergences: dropinRaw.divergences,
  unowned: dropinRaw.unowned,
  perModule: dropinRaw.per_module.map((m) => ({
    m: m.module.replace(/^numpy\./, ""),
    a: m.aa_pass,
    s: m.swap_pass,
    d: m.divergences.length,
  })),
};

/* ---------- Speed ---------- */
interface Cell {
  group: string;
  cell: string;
  fnp_over_numpy: number;
  q25: number;
  q75: number;
  null: number;
  numpy_us: number;
  fnp_us: number;
  speedup: number;
  equal: boolean;
  rounds: number;
}
const scorecard = json<{ headline: { provenance: any; cells: Cell[] }; headline_axis_cells: { cells: Cell[] } }>(
  "artifacts/perf-scorecard-2026-10-08.json",
);
export const perf = {
  date: "2026-10-08",
  host: scorecard.headline.provenance.host as string,
  numpy: scorecard.headline.provenance.numpy as string,
  rounds: scorecard.headline.provenance.rounds as number,
  cells: [...scorecard.headline.cells, ...scorecard.headline_axis_cells.cells].map((c) => ({
    group: c.group,
    cell: c.cell,
    speedup: c.speedup,
    ratio: c.fnp_over_numpy,
    q25: c.q25,
    q75: c.q75,
    nul: c.null,
    numpyUs: c.numpy_us,
    fnpUs: c.fnp_us,
    equal: c.equal,
    rounds: c.rounds,
  })),
};
export const best = perf.cells.reduce((a, b) => (b.speedup > a.speedup ? b : a));

/**
 * The whole jobs of docs/PERF_RELEASE_READINESS_SCORECARD.md, from its table of current citable results: each
 * workload as the table names it, its NumPy / FrankenNumPy ratio at each size (the bold figures before the
 * conservative one) and the sizes, each as the table writes it ("2.2M", "4,096").
 */
export const wholeJobs = (() => {
  const doc = "docs/PERF_RELEASE_READINESS_SCORECARD.md";
  const section = read(doc)
    .split(/^## /m)
    .find((s) => s.startsWith("Current citable whole-job"));
  if (!section) throw Error(`${doc} has no "Current citable whole-job" section`);
  const date = section.match(/re-measured (\d{4}-\d{2}-\d{2})/)?.[1];
  if (!date) throw Error(`${doc} does not say when its whole jobs were measured`);
  const jobs = section
    .split("\n")
    .filter((l) => /^\| /.test(l) && !/^\| Workload |^\|-/.test(l))
    .map((l) => {
      const [workload, ratio, sizes] = l.split("|").slice(1, 4).map((c) => c.trim());
      const ratios = (ratio ?? "").split("<br>")[0]!.replace(/\*/g, "").split("/").map((r) => Number(r.trim().replace(/x$/, "")));
      const at = (sizes ?? "").split(" / ").map((s) => s.trim().split(" ")[0]!);
      if (!workload || ratios.length < 2 || ratios.some((r) => !(r > 0)) || at.length !== ratios.length) throw Error(`${doc}: cannot read the row "${l}"`);
      return { workload, ratios, sizes: at };
    });
  // The thread count each library was held to, as the section's contract states it ("... threads = 4").
  const threads = Number(section.match(/threads = (\d+)/)?.[1]);
  if (!threads) throw Error(`${doc} does not say how many threads its whole jobs ran on`);
  return { date, jobs, threads };
})();

/* ---------- The divergence ledger ---------- */
export interface Divergence {
  id: string;
  disposition: string;
  surface: string;
  affected: string;
  numpy: string;
  strict: string;
  hardened: string;
}
export const divergences: Divergence[] = (() => {
  const text = read("docs/DIVERGENCES.md");
  const rows: Divergence[] = [];
  for (const line of text.split("\n")) {
    if (!/^\| (DIV|UD|PD)-/.test(line)) continue;
    const cells = line.split(" | ").map((c) => c.replace(/^\| ?|\s*\|$/g, "").trim());
    const [id, disposition, surface, affected, numpy, strict, hardened] = cells;
    rows.push({ id: id!, disposition: disposition!, surface: surface!, affected: affected!, numpy: numpy!, strict: strict!, hardened: hardened! });
  }
  return rows;
})();
export const ledgerDate = read("docs/DIVERGENCES.md").match(/\*\*Active rows: \d+\*\* \(as of ([\d-]+)\)/)?.[1] ?? "";

/**
 * The error a hardened guard raises, as its ledger row writes it (`raises Kind("message")`), with the row's
 * placeholders (OP, N, M, REASON, DETAIL) filled in for one call: `MemoryError: zeros: requested array of …`.
 * The build stops if the row is gone, has no such message, or names a placeholder `fill` leaves out.
 */
export function hardenedError(id: string, fill: Record<string, string>) {
  const row = divergences.find((d) => d.id === id);
  const said = row?.hardened.match(/raises (\w+)\("([^"]+)"\)/);
  if (!said) throw Error(`docs/DIVERGENCES.md has no "raises Error(\"…\")" for ${id}`);
  const message = said[2]!.replace(/\b(OP|N|M|REASON|DETAIL)\b/g, (key) => {
    const value = fill[key];
    if (value === undefined) throw Error(`${id}'s message needs a value for ${key}`);
    return value;
  });
  return `${said[1]}: ${message}`;
}

/**
 * A fact a ledger row states, read from one of its cells with a pattern whose first group is the fact: the admission
 * cap's default (`default (\d+) GiB` in the affected cell gives "4"). The build stops if the row or the fact is gone.
 */
export function ledgerFact(id: string, cell: keyof Divergence, pattern: RegExp) {
  const found = divergences.find((d) => d.id === id)?.[cell].match(pattern)?.[1];
  if (!found) throw Error(`docs/DIVERGENCES.md: ${id}'s ${cell} cell no longer matches ${pattern}`);
  return found;
}
/** The hardened admission cap's default, in GiB, as its ledger row states it. */
export const admissionCapGiB = Number(ledgerFact("DIV-HARDENED-ADMISSION-CAP", "affected", /default (\d+) GiB/));

/* ---------- NumPy's answers ---------- */
export const oracle = JSON.parse(readFileSync(join(import.meta.dir, "oracle/numpy.json"), "utf8")) as {
  captured_with: { numpy: string; python: string; machine: string; system: string };
  surface: { name: string; kind: string }[];
  promotion: { dtypes: string[]; table: string[][] };
  rng: { seeds: number[]; draws: number; bitgens: string[]; dists: Record<string, string>; series: Record<string, Record<string, string[]>> };
  npy_save: { descr: string; shape: number[]; fortran: boolean; values: number[]; hex: string }[];
  hostile: Record<string, { hex: string; numpy: { loaded: boolean; summary?: string; exception?: string; message?: string } }>;
  broadcast: { shapes: number[][]; shape: number[] | null; message: string | null; ufunc?: string | null }[];
  /** Preset matrices with numpy.linalg's answers, every float as its 16 hex digits. */
  linalg: { name: string; matrix: number[][]; b: number[]; det: string; inv: string[] | null; s: string[]; u: string[]; vt: string[]; eig: [string, string][]; solve: string[] }[];
  /** Preset signals, as bits, with numpy.fft.rfft of each. */
  fft: { name: string; signal: string[]; re: string[]; im: string[] }[];
  /** numpy.histogram of a million draws from PCG64DXSM(12345), per method. */
  hist: { dist: string; n: number; bins: number; range: [number, number]; counts: number[]; mean: string; std: string }[];
};

/**
 * Which of the 499 names fnp_python answers with its own object and which it passes
 * through from NumPy unchanged: probed from a build of fnp_python by src/oracle/tiers.py.
 */
const tiersFile = JSON.parse(readFileSync(join(import.meta.dir, "oracle/tiers.json"), "utf8")) as {
  probed_with: { commit: string; fnp_python: string; numpy: string };
  tiers: Record<string, "fnp" | "numpy">;
};
/** Where the tier probe ran: the fnp_python build's version and commit. */
export const tiersProbe = tiersFile.probed_with;
export const tiers: Record<string, "fnp" | "numpy"> = (() => {
  const all = tiersFile.tiers;
  const missing = oracle.surface.map((s) => s.name).filter((n) => !(n in all));
  if (missing.length) throw Error(`src/oracle/tiers.json lacks ${missing.join(", ")}: re-run src/oracle/tiers.py`);
  return all;
})();

/* ---------- The README, for the docs reader ---------- */
export const readme = read("README.md");
