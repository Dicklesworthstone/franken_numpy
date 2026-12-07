/**
 * NumPy's answers that this page carries, re-derived by FrankenNumPy's own crates in the reader's tab and compared
 * with NumPy's bit for bit. Every expected answer comes from src/oracle/numpy.json, recorded from NumPy by
 * src/oracle/capture.py on the oracle host and shipped with the page (build.ts writes it out as data files); every
 * reply comes from the engine (engine.ts `call`, in its worker). A check counts as the same only when the reply is
 * exactly NumPy's answer: the same 64 bits for every draw, the same dtype name, the same bytes of a file, the same bin
 * counts and the same bits of a mean, or the same verdict on a file.
 *
 * The list is the same at build time (home.ts counts it for the page's first frame) and in the tab (the hero's
 * console runs it). A figure takes `checks` and `runner`; the Exact chapter's "verify everything" grid
 * (figures/verify.ts) uses the same two, and shows the hero's run through `lastRun` when that run has finished.
 *
 * Left out, and why:
 * - von Mises and Laplace draws: they call `cos` and `log`, which come from WebAssembly's math library here rather
 *   than glibc's, so the last bits of a few draws differ in the tab though not in native builds (exact.ts says so).
 * - The two .npz archives of the hostile set: NumPy opens an archive lazily and reads no member until one is asked
 *   for, so its "loaded" is not a verdict on the members; fnp-io checks them up front by design.
 * - Linear algebra and FFTs, which agree with NumPy to about 15 digits rather than bit for bit.
 */
import { call, type Reply } from "./engine";

export type Kind = "rng" | "promotion" | "npy" | "hostile" | "hist";

/** The kinds in the order they run, with what the page calls them and the crate that answers. */
export const KINDS: Record<Kind, { name: string; one: string; crate: string }> = {
  rng: { name: "Random streams", one: "random stream", crate: "fnp-random" },
  promotion: { name: "Promotion pairs", one: "dtype pair", crate: "fnp-dtype" },
  npy: { name: ".npy files", one: ".npy file", crate: "fnp-io" },
  hostile: { name: "Hostile files", one: "file verdict", crate: "fnp-io" },
  hist: { name: "Histograms", one: "histogram of 1,000,000 draws", crate: "fnp-random" },
};
export const ORDER: Kind[] = ["rng", "promotion", "npy", "hostile", "hist"];

/** The oracle's answers, as the data files carry them (src/oracle/numpy.json). */
export interface Oracle {
  numpy: string;
  rng: { draws: number; bitgens: string[]; dists: Record<string, string>; series: Record<string, Record<string, string[]>> };
  promotion: { dtypes: string[]; table: string[][] };
  npy: { descr: string; shape: number[]; fortran: boolean; values: unknown[]; hex: string }[];
  hostile: Record<string, { hex: string; numpy: { loaded: boolean; summary?: string; exception?: string; message?: string } }>;
  hist: { dist: string; n: number; bins: number; range: [number, number]; counts: number[]; mean: string; std: string }[];
}

/** Where the page keeps them: build.ts's data files. `extra` holds the NumPy version, the promotion table and the histograms. */
export interface Sources {
  rng: string;
  npy: string;
  hostile: string;
  extra: string;
}

export interface Check {
  /** Stable across loads: "rng/PCG64/42/gamma", "promotion/int8/uint16", "npy/3", "hostile/truncated", "hist/beta". */
  id: string;
  kind: Kind;
  /** What NumPy was asked, as Python. */
  python: string;
  /** The engine request, `op` included. Checks that share a request (the promotion table) are sent once. */
  request: Record<string, unknown>;
  /** NumPy's answer, as the oracle recorded it. */
  expected: unknown;
  /** Draws, bytes or table cells this check compares, for tallies that count those. */
  size: number;
  /** A million draws: run on its own, after the light checks. */
  heavy: boolean;
  /** Whether the engine's reply is NumPy's answer, exactly. */
  same(reply: Reply): boolean;
}

/** The arguments each method takes in Python, with `n` last: the same defaults the engine uses (as figures/rng.ts). */
const ARGS: Record<string, string> = {
  normal: "0.0, 1.0, ",
  uniform: "0.0, 1.0, ",
  exponential: "1.0, ",
  gamma: "2.0, 1.0, ",
  beta: "2.0, 5.0, ",
  standard_t: "3.0, ",
  integers: "0, 100, ",
  binomial: "10, 0.5, ",
  poisson: "4.0, ",
  geometric: "0.25, ",
  hypergeometric: "20, 30, 10, ",
};
/** Methods whose draws call the math library, which differs in WebAssembly: see the note at the top. */
const LIBM = new Set(["vonmises", "laplace"]);

const scratch = new DataView(new ArrayBuffer(8));
/** The 64 bits of a double as 16 hex digits; the engine writes a non-finite double as a string. */
const bits = (v: unknown) => {
  const x = typeof v === "number" ? v : v === "inf" ? Infinity : v === "-inf" ? -Infinity : NaN;
  scratch.setFloat64(0, x);
  return scratch.getBigUint64(0).toString(16).padStart(16, "0");
};
const sameList = (a: unknown, b: readonly unknown[]) => Array.isArray(a) && a.length === b.length && a.every((x, i) => x === b[i]);
const tuple = (s: readonly number[]) => `(${s.join(", ")}${s.length === 1 ? "," : ""})`;
/** NumPy's dtype name for a little-endian .npy descriptor such as "<f8". */
const dtypeOf = (descr: string) => {
  const m = /^[<|=]?([biufc])(\d+)$/.exec(descr);
  if (!m) return descr;
  const size = Number(m[2]) * 8;
  return { b: "bool", i: `int${size}`, u: `uint${size}`, f: `float${size}`, c: `complex${size}` }[m[1] as "b"];
};

/** Every check the page can run, in running order. */
export function checks(o: Oracle): Check[] {
  const out: Check[] = [];
  // Random streams: each generator and seed, its raw 64-bit words and each method's first draws.
  for (const [key, series] of Object.entries(o.rng.series)) {
    const [bitgen, seed] = key.split("/") as [string, string];
    const gen = `Generator(${bitgen}(${seed}))`;
    for (const [dist, values] of Object.entries(series)) {
      if (LIBM.has(dist)) continue;
      const raw = dist === "raw";
      const n = o.rng.draws;
      out.push({
        id: `rng/${key}/${dist}`,
        kind: "rng",
        python: raw ? `${bitgen}(${seed}).random_raw(${n})` : `${gen}.${dist}(${dist === "permutation" ? n : `${ARGS[dist] ?? ""}${n}`})`,
        request: raw ? { op: "raw", bitgen, seed, n } : { op: "rng", bitgen, seed, dist, n },
        expected: values,
        size: values.length,
        heavy: false,
        same: (r) => r.ok && sameList(r.values, values),
      });
    }
  }
  // Promotion: one engine call gives the whole table; each pair is its own comparison.
  const { dtypes, table } = o.promotion;
  dtypes.forEach((a, i) =>
    dtypes.forEach((b, j) => {
      const want = table[i]![j]!;
      out.push({
        id: `promotion/${a}/${b}`,
        kind: "promotion",
        python: `numpy.result_type(numpy.${a}, numpy.${b})`,
        request: { op: "promote" },
        expected: want,
        size: 1,
        heavy: false,
        same: (r) => r.ok && sameList(r.dtypes, dtypes) && r.table?.[i]?.[j] === want,
      });
    }),
  );
  // numpy.save: the whole file, header and payload, byte for byte.
  o.npy.forEach((c, k) =>
    out.push({
      id: `npy/${k}`,
      kind: "npy",
      python: `numpy.save(f, numpy.array(…, "${c.descr}").reshape(${tuple(c.shape)}${c.fortran ? ', order="F"' : ""}))`,
      request: { op: "npy_save", descr: c.descr, shape: c.shape, values: c.values, fortran: c.fortran },
      expected: c.hex,
      size: c.hex.length / 2,
      heavy: false,
      same: (r) => r.ok && r.hex === c.hex,
    }),
  );
  // Hostile .npy files: the same verdict, and for the file both load, the same shape and dtype.
  for (const [name, h] of Object.entries(o.hostile)) {
    if (!h.hex.startsWith("934e554d5059")) continue; // an .npz archive: see the note at the top
    const loaded = h.numpy.loaded;
    const summary = /shape \(([\d, ]*)\), dtype (\w+)/.exec(h.numpy.summary ?? "");
    out.push({
      id: `hostile/${name}`,
      kind: "hostile",
      python: `numpy.load("${name}.npy", allow_pickle=False)`,
      request: { op: "npy_load", hex: h.hex, allow_pickle: false },
      expected: h.numpy,
      size: h.hex.length / 2,
      heavy: false,
      same: (r) => {
        // An engine that did not run gave no verdict at all.
        if (r.error?.kind === "engine") return false;
        if (!loaded) return r.ok === false;
        if (!r.ok || !summary) return false;
        const shape = summary[1]!.split(",").map((s) => s.trim()).filter(Boolean).map(Number);
        return sameList(r.shape, shape) && dtypeOf(String(r.descr)) === summary[2];
      },
    });
  }
  // numpy.histogram of a million draws: every bin count, and the bits of the mean and the standard deviation.
  for (const h of o.hist)
    out.push({
      id: `hist/${h.dist}`,
      kind: "hist",
      python: `numpy.histogram(Generator(PCG64DXSM(12345)).${h.dist}(${ARGS[h.dist] ?? ""}${h.n}), ${h.bins}, (${h.range.map((x) => (Number.isInteger(x) ? x.toFixed(1) : String(x))).join(", ")}))`,
      request: { op: "sample", bitgen: "PCG64DXSM", seed: 12345, dist: h.dist, n: h.n, bins: h.bins, range: h.range },
      expected: { counts: h.counts, mean: h.mean, std: h.std },
      size: h.n,
      heavy: true,
      same: (r) => r.ok && sameList(r.counts, h.counts) && bits(r.mean) === h.mean && bits(r.std) === h.std,
    });
  const rank = (c: Check) => ORDER.indexOf(c.kind) + (c.heavy ? ORDER.length : 0);
  return out.map((c, i) => [c, i] as const).sort((a, b) => rank(a[0]) - rank(b[0]) || a[1] - b[1]).map(([c]) => c);
}

/** How many checks of each kind there are, and in all. */
export function count(list: readonly Check[]) {
  const kinds = Object.fromEntries(ORDER.map((k) => [k, 0])) as Record<Kind, number>;
  for (const c of list) kinds[c.kind]++;
  return { total: list.length, kinds };
}

/** The oracle's answers, fetched once per page: the hero's console and the verify figure share them. */
const fetched = new Map<string, Promise<Oracle>>();

/** Fetches the oracle's answers from the page's data files. */
export function oracle(src: Sources): Promise<Oracle> {
  const key = JSON.stringify(src);
  let got = fetched.get(key);
  if (!got) {
    got = (async () => {
      const get = async (url: string) => {
        const r = await fetch(url);
        if (!r.ok) throw Error(`${url}: ${r.status}`);
        return r.json();
      };
      const [rng, npy, hostile, extra] = await Promise.all([get(src.rng), get(src.npy), get(src.hostile), get(src.extra)]);
      return { rng, npy, hostile, numpy: extra.numpy, promotion: extra.promotion, hist: extra.hist };
    })();
    // A failed fetch is tried again by the next caller.
    got.catch(() => fetched.delete(key));
    fetched.set(key, got);
  }
  return got;
}

/* ---------- Running them ---------- */

export interface Tally {
  total: number;
  /** Checks answered so far: the same plus those that differ. */
  done: number;
  same: number;
  differ: number;
}
export interface Progress extends Tally {
  kinds: Record<Kind, Tally>;
  /** The engine's own time for the runs so far, as it timed them, in milliseconds. */
  engineMs: number;
  state: "idle" | "running" | "paused" | "done" | "failed";
  /** Why the run stopped, when the engine did not answer. */
  failure?: string;
}
export interface Result {
  check: Check;
  same: boolean;
  reply: Reply;
}
/** A run that answered every check of its list: its tallies and every result, in the order they came. */
export interface Finished {
  progress: Progress;
  results: Result[];
}
let finished: Finished | undefined;
const listeners = new Set<(run: Finished) => void>();
/**
 * The page's latest finished run, from whichever runner finished it (the hero's console or the verify figure), so
 * that a figure can show a run the page has already made instead of making it again. Undefined until one finishes.
 */
export const lastRun = () => finished;
/** Calls `fn` each time a run finishes; returns the way to stop. */
export function onRun(fn: (run: Finished) => void) {
  listeners.add(fn);
  return () => void listeners.delete(fn);
}

export interface Runner {
  readonly progress: Progress;
  /** Starts, or carries on after a pause. */
  start(): void;
  /** Stops after the run in flight, if any. */
  pause(): void;
  /** Back to nothing checked, then starts. */
  restart(): void;
}

/**
 * Runs the checks through the engine a few dozen at a time, each group in one `batch` request, so that a figure's
 * own request never waits long behind them in the engine's worker. Between groups it waits `gap` ms and then for
 * the page to be idle. Light checks run in groups of at most `chunk` distinct requests, one kind at a time; each
 * heavy check (a million draws) runs alone, last. `onProgress` gets the tallies and the group's results after
 * every group.
 */
export function runner(list: readonly Check[], o: { chunk?: number; gap?: number; onProgress: (p: Progress, results: Result[]) => void }): Runner {
  const chunk = o.chunk ?? 60;
  const gap = o.gap ?? 90;
  const zero = (): Progress => {
    const { total, kinds } = count(list);
    return {
      total,
      done: 0,
      same: 0,
      differ: 0,
      engineMs: 0,
      state: "idle",
      kinds: Object.fromEntries(ORDER.map((k) => [k, { total: kinds[k], done: 0, same: 0, differ: 0 }])) as Record<Kind, Tally>,
    };
  };
  let p = zero();
  let next = 0;
  // Every result of the run so far, for `lastRun` once it finishes.
  let all: Result[] = [];
  // A restart makes any reply still on its way stale.
  let generation = 0;
  let busy = false;
  let timer = 0;
  const publish = () => {
    if (p.state !== "done" || all.length !== list.length) return;
    finished = { progress: p, results: all };
    for (const fn of listeners) fn(finished);
  };

  /** The next group: light checks of one kind up to `chunk` distinct requests, or one heavy check. */
  const group = () => {
    const first = list[next];
    if (!first) return [];
    if (first.heavy) return [first];
    const out: Check[] = [];
    const keys = new Set<string>();
    for (let i = next; i < list.length; i++) {
      const c = list[i]!;
      if (c.heavy || c.kind !== first.kind) break;
      const key = JSON.stringify(c.request);
      if (!keys.has(key) && keys.size === chunk) break;
      keys.add(key);
      out.push(c);
    }
    return out;
  };

  const idle = (fn: () => void) =>
    "requestIdleCallback" in window ? requestIdleCallback(fn, { timeout: 800 }) : setTimeout(fn, 0);

  const schedule = () => {
    clearTimeout(timer);
    if (p.state !== "running" || busy) return;
    timer = window.setTimeout(() => idle(step), gap);
  };

  async function step() {
    if (p.state !== "running" || busy) return;
    const todo = group();
    if (!todo.length) {
      p.state = "done";
      o.onProgress(p, []);
      publish();
      return;
    }
    busy = true;
    const mine = generation;
    const keys: string[] = [];
    const requests: Record<string, unknown>[] = [];
    const at = todo.map((c) => {
      const key = JSON.stringify(c.request);
      let i = keys.indexOf(key);
      if (i < 0) {
        i = keys.push(key) - 1;
        requests.push(c.request);
      }
      return i;
    });
    const reply = await call("batch", { requests });
    // A restart since then owns the run now, `busy` included.
    if (mine !== generation) return;
    busy = false;
    if (!reply.ok || !Array.isArray(reply.replies) || reply.replies.length !== requests.length) {
      p.state = "failed";
      p.failure = reply.error?.message ?? "the engine gave no answer";
      o.onProgress(p, []);
      return;
    }
    p.engineMs += reply.kernelMs ?? 0;
    const results = todo.map((check, i) => {
      const r = reply.replies[at[i]!] as Reply;
      const same = check.same(r);
      const k = p.kinds[check.kind];
      k.done++;
      p.done++;
      if (same) {
        k.same++;
        p.same++;
      } else {
        k.differ++;
        p.differ++;
      }
      return { check, same, reply: r };
    });
    all.push(...results);
    next += todo.length;
    if (next >= list.length) p.state = "done";
    o.onProgress(p, results);
    publish();
    schedule();
  }

  return {
    get progress() {
      return p;
    },
    start() {
      if (p.state === "running" || p.state === "done") return;
      p.state = "running";
      p.failure = undefined;
      o.onProgress(p, []);
      schedule();
    },
    pause() {
      if (p.state !== "running") return;
      p.state = "paused";
      clearTimeout(timer);
      o.onProgress(p, []);
    },
    restart() {
      generation++;
      clearTimeout(timer);
      busy = false;
      next = 0;
      all = [];
      p = zero();
      p.state = "running";
      o.onProgress(p, []);
      schedule();
    },
  };
}
