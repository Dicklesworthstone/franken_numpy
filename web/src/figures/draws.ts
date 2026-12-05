/**
 * A million draws: fnp-random draws them in the page and they are binned there; NumPy's
 * numpy.histogram of its own million draws from the same seed is compared count for count.
 */
import { call, fromHex, warm } from "../client/engine";
import { $, embedded, failure, fit, grouped, pick, quietUntilUsed } from "./lib";

interface Hist {
  dist: string;
  n: number;
  bins: number;
  range: [number, number];
  counts: number[];
  mean: string;
  std: string;
}

export default async function mount(root: HTMLElement) {
  warm();
  const hists = embedded<Hist[]>(root, "hist");
  const canvas = $<HTMLCanvasElement>(root, "[data-hist]");
  const reads = $(root, "[data-reads]");
  const said = $(root, "[data-said]");
  quietUntilUsed(root, said);

  let current = hists[0]!;
  let counts: number[] = [];
  let same: boolean[] = [];
  let revision = 0;

  function plot() {
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!counts.length) return;
    const pad = { l: 14, r: 14, t: 18, b: 28 };
    const top = Math.max(...counts, 1);
    const bw = (w - pad.l - pad.r) / counts.length;
    const grad = ctx.createLinearGradient(0, h - pad.b, 0, pad.t);
    grad.addColorStop(0, "rgba(232, 121, 249, 0.45)");
    grad.addColorStop(1, "#f5c2fb");
    for (let i = 0; i < counts.length; i++) {
      const bh = (counts[i]! / top) * (h - pad.t - pad.b);
      ctx.fillStyle = same[i] === false ? "#fb7185" : grad;
      ctx.fillRect(pad.l + i * bw + 0.5, h - pad.b - bh, Math.max(1, bw - 1.5), bh);
    }
    // The range at the foot.
    ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillStyle = "#90a2b8";
    ctx.textAlign = "left";
    ctx.fillText(String(current.range[0]), pad.l, h - 9);
    ctx.textAlign = "right";
    ctx.fillText(String(current.range[1]), w - pad.r, h - 9);
  }

  async function run() {
    const mine = ++revision;
    said.innerHTML = `Drawing ${grouped(current.n)} values…`;
    const r = await call("sample", {
      bitgen: "PCG64DXSM",
      seed: "12345",
      dist: current.dist,
      n: current.n,
      bins: current.bins,
      range: current.range,
    });
    if (mine !== revision) return;
    if (!r.ok) {
      said.textContent = failure(r, "fnp-random");
      counts = [];
      plot();
      return;
    }
    counts = r.counts as number[];
    same = counts.map((c, i) => c === current.counts[i]);
    plot();
    const identical = same.every(Boolean) && counts.length === current.counts.length;
    const drawMs = Number(r.ms_draw ?? r.ms);
    const binMs = Number(r.ms_hist ?? 0);
    const rate = drawMs > 0 ? (current.n / drawMs) * 1000 : 0;
    reads.innerHTML = `<div class="hot"><dt>Drawn and binned</dt><dd>${(drawMs + binMs).toFixed(0)}<small>ms</small></dd></div><div><dt>Rate</dt><dd>${
      rate ? `${(rate / 1e6).toFixed(0)}M` : "–"
    }<small>draws a second</small></dd></div><div><dt>Mean</dt><dd>${Number(r.mean).toFixed(4)}<small>NumPy ${fromHex(current.mean).toFixed(4)}</small></dd></div><div><dt>Standard deviation</dt><dd>${Number(r.std).toFixed(4)}<small>NumPy ${fromHex(current.std).toFixed(4)}</small></dd></div>`;
    said.innerHTML = identical
      ? `<span class="match">✓ ${counts.length} of ${counts.length} bins identical to numpy.histogram</span> of NumPy’s own ${grouped(current.n)} draws, seed 12345. <span class="on">●</span> fnp-random in WebAssembly`
      : `${same.filter(Boolean).length} of ${counts.length} bins identical to numpy.histogram.`;
  }

  pick(root, "dist", (v) => {
    current = hists.find((h) => h.dist === v) ?? hists[0]!;
    void run();
  });
  new ResizeObserver(() => plot()).observe(canvas);
  await run();
}
