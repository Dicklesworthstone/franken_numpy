/**
 * What the page's headlines say about FrankenNumPy's answers, worked out when the page is built, by the same
 * WebAssembly engine the page ships (answers.ts runs engine/dist/fnp-web.wasm):
 * - every NumPy answer the page carries that the engine can re-derive bit for bit (client/verify.ts `checks`, the
 *   list the hero's console runs in the tab), each compared exactly;
 * - fnp-io's verdict on each crafted file of src/oracle/capture.py, the two .npz archives included;
 * - how closely fnp-linalg and fnp-ufunc's FFT agree with numpy.linalg and numpy.fft on the page's presets, the way
 *   their figures compare them (figures/linalg.ts `compareHtml`, figures/spectrum.ts `saidHtml`).
 * A figure's header and a chapter's opener quote these counts, so a headline says what the engine did, not what it
 * should do. A count that falls short is printed as it is.
 */
import { answer } from "./answers";
import type { Reply } from "./client/engine";
import { fromHex } from "./client/engine";
import { checks, count, ORDER, type Kind } from "./client/verify";
import { oracle } from "./data";
import { request as linalgRequest } from "./figures/linalg";
import { request as fftRequest } from "./figures/spectrum";

const list = checks({ numpy: oracle.captured_with.numpy, rng: oracle.rng, promotion: oracle.promotion, npy: oracle.npy_save, hostile: oracle.hostile, hist: oracle.hist });

/* ---------- The page's checks, through one batch and the heavy ones alone ---------- */
const light = list.filter((c) => !c.heavy);
const keys: string[] = [];
const requests: Record<string, unknown>[] = [];
for (const c of light) {
  const key = JSON.stringify(c.request);
  if (keys.includes(key)) continue;
  keys.push(key);
  requests.push(c.request);
}
// Every crafted file's verdict, the archives too, rides in the same batch.
const hostileIds = Object.keys(oracle.hostile);
const batch = await answer("batch", { requests: [...requests, ...hostileIds.map((id) => ({ op: "npy_load", hex: oracle.hostile[id]!.hex, allow_pickle: false }))] }, 0);
if (!batch.ok || !Array.isArray(batch.replies) || batch.replies.length !== requests.length + hostileIds.length)
  throw Error(`The engine did not answer the page's checks: ${batch.error?.message ?? "no replies"}`);
const replies = batch.replies as Reply[];
const results = new Map<string, boolean>();
for (const c of light) results.set(c.id, c.same(replies[keys.indexOf(JSON.stringify(c.request))]!));
for (const c of list.filter((x) => x.heavy)) {
  const { op, ...rest } = c.request as { op: string };
  results.set(c.id, c.same(await answer(op, rest, 0)));
}

const total = count(list);
/** Checks of each kind, and how many the engine answered exactly as NumPy did. */
export const kinds = Object.fromEntries(
  ORDER.map((k) => [k, { total: total.kinds[k], same: list.filter((c) => c.kind === k && results.get(c.id)).length }]),
) as Record<Kind, { total: number; same: number }>;
/** The random draws in those checks, and how many came out with all 64 bits of NumPy's. */
export const draws = (() => {
  const rng = list.filter((c) => c.kind === "rng");
  return { total: rng.reduce((n, c) => n + c.size, 0), same: rng.filter((c) => results.get(c.id)).reduce((n, c) => n + c.size, 0), streams: rng.length };
})();

/**
 * The million-draw fingerprints (figures/fingerprint.ts): for each bit generator and method the figure offers, whether
 * fnp-random's SHA-256 of the million draws from the oracle's seed equals NumPy's. Von Mises and Laplace sit out, as in
 * the checks above. One batch; the pictures are asked for at one pixel, since only the draws' hash is compared here.
 */
export interface FingerprintOracle {
  seed: number;
  n: number;
  thumb: number;
  hashes: Record<string, { sha256: string; thumb_sha256: string }>;
}
/** NumPy's fingerprints for the bit generators and methods the figure offers (the page's data file carries these). */
export const fingerprintOracle: FingerprintOracle = (() => {
  const fp = (oracle as unknown as { fingerprint: FingerprintOracle }).fingerprint;
  const hashes = Object.fromEntries(Object.entries(fp.hashes).filter(([k]) => !["vonmises", "laplace"].includes(k.split("/")[1]!)));
  return { ...fp, hashes };
})();
export const fingerprints = await (async () => {
  const fp = fingerprintOracle;
  const keys = Object.keys(fp.hashes);
  const r = await answer(
    "batch",
    { requests: keys.map((k) => ({ op: "fingerprint", bitgen: k.split("/")[0], dist: k.split("/")[1], seed: fp.seed, n: fp.n, thumb: 1 })) },
    0,
  );
  if (!r.ok || !Array.isArray(r.replies) || r.replies.length !== keys.length) throw Error(`The engine did not answer the fingerprints: ${r.error?.message ?? "no replies"}`);
  const same = keys.filter((k, i) => (r.replies[i] as Reply).sha256 === fp.hashes[k]!.sha256);
  return { keys, same: same.length, total: keys.length, n: fp.n, seed: fp.seed };
})();

/** fnp-io's verdict on each crafted file, in the oracle's order: refused with a reason code, or loaded. */
export const hostile = hostileIds.map((id, i) => {
  const r = replies[requests.length + i]!;
  if (r.error?.kind === "engine") throw Error(`The engine did not run on the crafted file ${id}`);
  return { id, refused: !r.ok, code: r.ok ? "" : String(r.error?.code ?? r.error?.kind ?? ""), numpy: oracle.hostile[id]!.numpy };
});

/* ---------- Linear algebra and FFTs: how many digits agree ---------- */
const scratch = new DataView(new ArrayBuffer(8));
const bitsOf = (x: number) => {
  scratch.setFloat64(0, x);
  return scratch.getBigUint64(0).toString(16).padStart(16, "0");
};
/** The digits two lists of values share at worst (relative to each value of NumPy's), or Infinity when every bit is the same. */
function digits(ours: number[], theirs: string[], scale?: number) {
  let worst = 0;
  ours.forEach((x, i) => {
    if (bitsOf(x) === theirs[i]) return;
    const want = fromHex(theirs[i]!);
    worst = Math.max(worst, Math.abs(x - want) / (scale ?? Math.max(Math.abs(want), 1e-300)));
  });
  return worst === 0 ? Infinity : Math.max(1, Math.floor(-Math.log10(worst)));
}

/** Each linear-algebra preset: the digits fnp-linalg's determinant, singular values, inverse, eigenvalues and solve share with numpy.linalg's. */
export const linalg = await Promise.all(
  oracle.linalg.map(async (p) => {
    const r = await answer("linalg", linalgRequest(p.matrix.flat(), p as never), 0);
    if (!r.ok) throw Error(`fnp-linalg did not answer the ${p.name} preset`);
    const ours: number[] = [r.det];
    const theirs: string[] = [p.det];
    const add = (a: number[] | undefined, b: string[] | null | undefined) => {
      if (!a || !b) return;
      for (let i = 0; i < Math.min(a.length, b.length); i++) (ours.push(a[i]!), theirs.push(b[i]!));
    };
    add(r.svd?.s, p.s);
    add(r.inv ? (r.inv as number[][]).flat() : undefined, p.inv);
    add([...((r.eig?.values ?? []) as [number, number][])].sort((x, y) => x[0] - y[0] || x[1] - y[1]).flat(), p.eig.flat());
    add(r.solve?.x, p.solve);
    return { name: p.name, digits: digits(ours, theirs) };
  }),
);

/** Each preset signal: the digits fnp-ufunc's rfft shares with numpy.fft.rfft's, relative to the spectrum's peak. */
export const fft = await Promise.all(
  oracle.fft.map(async (s) => {
    const r = await answer("fft", fftRequest(s.signal.map(fromHex)), 0);
    if (!r.ok) throw Error(`fnp-ufunc did not answer the ${s.name} signal`);
    let peak = 0;
    for (let k = 0; k < s.re.length; k++) peak = Math.max(peak, Math.hypot(fromHex(s.re[k]!), fromHex(s.im[k]!)));
    const ours = (r.re as number[]).flatMap((x, k) => [x, (r.im as number[])[k]!]);
    const theirs = s.re.flatMap((x, k) => [x, s.im[k]!]);
    return { name: s.name, digits: digits(ours, theirs, peak || 1) };
  }),
);

/** The fewest digits any preset agrees to, or Infinity when all are bit-identical. */
export const leastDigits = (xs: { digits: number }[]) => Math.min(...xs.map((x) => x.digits));
