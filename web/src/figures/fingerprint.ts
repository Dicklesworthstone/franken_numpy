/**
 * One million draws, one fingerprint: fnp-random draws a million values in the tab (the engine's `fingerprint` op),
 * hashes their bytes with SHA-256 and lays them out as a 500 × 500 picture, which is painted here. Beside it, NumPy's
 * SHA-256 of the same million draws and of the same picture, recorded by src/oracle/capture.py on the oracle host.
 *
 * The first choice is drawn when the figure mounts, about a viewport before it is seen, and written in one update:
 * the picture, its histogram and the hashes. The figure's first 12 draws, beside NumPy's, are in a closed disclosure
 * (figures/rng.ts), which follows the same generator and method.
 */
import { call, type Reply, warm } from "../client/engine";
import { $, escape, failure, grouped, pick, quietUntilUsed, seg } from "./lib";
import { ARGS, firstDraws } from "./rng";

/** What the figure opens on: the same stream as the first-draws table's first choice. */
export const FP_FIRST = { bitgen: "PCG64DXSM", dist: "standard_normal" };

/** NumPy's side, as Python: the million draws and their SHA-256. */
export function pyHtml(bitgen: string, dist: string, seed: number, n: number) {
  const size = String(n).replace(/\B(?=(\d{3})+(?!\d))/g, "_");
  const args = dist === "permutation" ? size : `${ARGS[dist] ?? ""}${size}`;
  return `<span class="c"># NumPy’s side</span>\nx = Generator(${escape(bitgen)}(${seed})).${escape(dist)}(${escape(args)})\nhashlib.sha256(x.tobytes()).hexdigest()`;
}

/** 64 hex digits in four groups of 16, with the digits that differ from `other` marked. */
function hexHtml(hex: string, other?: string) {
  let out = "";
  for (let i = 0; i < hex.length; i++) {
    if (i && i % 16 === 0) out += " ";
    out += other && other[i] !== hex[i] ? `<mark>${hex[i]}</mark>` : hex[i];
  }
  return out;
}

/** A time as the figure prints it. */
const took = (ms: number) => (ms < 0.1 ? "under 0.1 ms" : ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`);

/**
 * The picture, in words. It is `size` pixels square and the draws are laid out `side` to a row, so it keeps every
 * `side / size`th row and column of them (every other one for a million draws on 500 pixels), one pixel a draw.
 */
export function picLabel(n: number, side: number, size: number, what = "") {
  const step = side / size;
  const which = step === 1 ? "" : step === 2 ? "Every other row and column of " : `Every ${step}th row and column of `;
  return `${which}${grouped(n)} draws${what}, one pixel a draw, darkest to brightest by value.`;
}

/**
 * The hash panel for one reply of the engine's `fingerprint` op and NumPy's recorded hashes for the same stream. The
 * build writes it for the first choice into the page, unseen, so the figure has its height before the engine answers.
 */
export function sideHtml(r: Reply, theirs: { sha256: string; thumb_sha256: string } | undefined, numpy: string) {
  const n: number = r.n;
  const bytes = n * 8;
  const same = !!theirs && r.sha256 === theirs.sha256;
  const picture = !!theirs && r.thumb?.sha256 === theirs.thumb_sha256;
  const verdict = !theirs
    ? `<p class="fp-v">NumPy’s hash for this stream is not recorded here: run the lines below to compare.</p>`
    : same
      ? `<p class="fp-v ok"><b>✓ Bit-identical</b> all ${grouped(bytes)} bytes of ${grouped(n)} draws</p>`
      : `<p class="fp-v bad"><b>≠ The hashes differ</b> somewhere in ${grouped(bytes)} bytes</p>`;
  return `<p class="fp-k">SHA-256 of ${grouped(n)} draws</p><div class="fp-h ours"><span class="fp-who">fnp-random <small>this tab</small></span><code class="fp-hex">${hexHtml(r.sha256, theirs?.sha256)}</code></div><div class="fp-h theirs"><span class="fp-who">NumPy ${escape(numpy)} <small>Linux x86-64</small></span><code class="fp-hex">${
    theirs ? hexHtml(theirs.sha256, r.sha256) : "—"
  }</code></div>${verdict}<p class="fp-p">${
    theirs ? `The picture too: SHA-256 <code>${escape(r.thumb.sha256.slice(0, 8))}…</code> ${picture ? "= NumPy’s redraw ✓" : "≠ NumPy’s redraw"}` : "&nbsp;"
  }</p><p class="fp-t">fnp-random drew them in <span class="tm">${took(r.ms_draw)}</span></p>`;
}

/** viridis, from dark to bright, as a lookup table of 256 RGBA colours for the picture's levels. */
const LUT = (() => {
  const stops = [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ];
  const lut = new Uint32Array(256);
  const bytes = new Uint8Array(lut.buffer);
  for (let v = 0; v < 256; v++) {
    const x = (v / 255) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    const f = x - i;
    for (let c = 0; c < 3; c++) bytes[v * 4 + c] = Math.round(stops[i]![c]! + (stops[i + 1]![c]! - stops[i]![c]!) * f);
    bytes[v * 4 + 3] = 255;
  }
  return lut;
})();

/** Standard base64 to bytes, with the browser's own decoder where it has one. */
function fromBase64(s: string) {
  const native = (Uint8Array as unknown as { fromBase64?: (s: string) => Uint8Array }).fromBase64;
  if (native) return native(s);
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const nextTask = () => new Promise<void>((done) => setTimeout(done, 0));

export default async function fingerprint(root: HTMLElement) {
  warm();
  const box = $(root, "[data-fp]");
  const pic = $<HTMLCanvasElement>(box, "[data-pic]");
  const hist = $<HTMLCanvasElement>(box, "[data-hist]");
  const side = $(box, "[data-side]");
  const py = $(box, "[data-py]");
  const said = $(box, "[data-said]");
  const seed = Number(box.dataset.seed);
  const n = Number(box.dataset.n);
  const thumb = Number(box.dataset.thumb);
  const numpy = box.dataset.numpy ?? "";
  quietUntilUsed(root, said);
  const hashes: Promise<Record<string, { sha256: string; thumb_sha256: string }>> = fetch(box.dataset.src!)
    .then((r) => (r.ok ? r.json() : { hashes: {} }))
    .then((j) => j.hashes ?? {})
    .catch(() => ({}));
  const table = firstDraws(root, $<HTMLDetailsElement>(root, "[data-first12]"));

  /* ---------- The histogram's size, from the browser after layout ---------- */
  let levels: Uint32Array | undefined;
  let histW = 0;
  let histH = 0;
  function drawHist() {
    if (!levels || !histW) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const W = Math.round(histW * ratio);
    const H = Math.round(histH * ratio);
    if (hist.width !== W || hist.height !== H) {
      hist.width = W;
      hist.height = H;
    }
    const ctx = hist.getContext("2d")!;
    ctx.clearRect(0, 0, W, H);
    let top = 1;
    for (const c of levels) top = Math.max(top, c);
    const bw = W / 256;
    for (let v = 0; v < 256; v++) {
      const h = (levels[v]! / top) * (H - 1);
      if (!h) continue;
      const c = LUT[v]!;
      ctx.fillStyle = `rgb(${c & 255} ${(c >> 8) & 255} ${(c >> 16) & 255})`;
      ctx.fillRect(v * bw, H - h, Math.max(1, bw - (bw > 3 ? 1 : 0)), h);
    }
  }
  new ResizeObserver(([e]) => {
    if (!e) return;
    histW = e.contentRect.width;
    histH = e.contentRect.height;
    drawHist();
  }).observe(hist);

  const state = { ...FP_FIRST };
  let revision = 0;
  async function draw() {
    const mine = ++revision;
    const { bitgen, dist } = state;
    // A reader's change dims the hashes until the new ones are in; the first draw, before the figure is seen, does not.
    if (mine > 1) box.dataset.busy = "";
    const [reply, known] = await Promise.all([call("fingerprint", { bitgen, seed, dist, n, thumb }), hashes]);
    if (mine !== revision) return;
    if (!reply.ok) {
      delete box.dataset.busy;
      said.textContent = failure(reply, "fnp-random");
      side.innerHTML = `<p class="fp-v bad">${escape(failure(reply, "fnp-random"))}</p>`;
      return;
    }
    // The picture's bytes, then (in a task of its own) the picture, its histogram and the words, in one update.
    const pixels = fromBase64(reply.thumb.b64);
    const image = new ImageData(reply.thumb.size, reply.thumb.size);
    const out = new Uint32Array(image.data.buffer);
    const counts = new Uint32Array(256);
    for (let i = 0; i < pixels.length; i++) {
      const v = pixels[i]!;
      out[i] = LUT[v]!;
      counts[v]!++;
    }
    await nextTask();
    if (mine !== revision) return;
    if (pic.width !== image.width) pic.width = pic.height = image.width;
    pic.getContext("2d")!.putImageData(image, 0, 0);
    levels = counts;
    drawHist();
    const theirs = known[`${bitgen}/${dist}`];
    side.innerHTML = sideHtml(reply, theirs, numpy);
    py.innerHTML = pyHtml(bitgen, dist, seed, n);
    pic.setAttribute("aria-label", picLabel(n, reply.thumb.side, reply.thumb.size, ` of ${dist} from ${bitgen}(${seed})`));
    said.textContent = theirs
      ? `${bitgen} ${dist}: SHA-256 ${reply.sha256 === theirs.sha256 ? "identical to" : "differs from"} NumPy’s.`
      : `${bitgen} ${dist}: SHA-256 ${reply.sha256.slice(0, 16)}…`;
    delete box.dataset.busy;
  }

  seg(root, "bitgen", (v) => {
    state.bitgen = v;
    table(state.bitgen, state.dist);
    void draw();
  });
  pick(root, "dist", (v) => {
    state.dist = v;
    table(state.bitgen, state.dist);
    void draw();
  });
  await draw();
}
