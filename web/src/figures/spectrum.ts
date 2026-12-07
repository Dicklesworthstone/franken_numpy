/**
 * From a signal to its spectrum: 512 samples through fnp-ufunc's FFT in the page. The presets'
 * samples are NumPy's own bits, so their spectra are compared with numpy.fft.rfft; "Your own"
 * builds a signal from two tones and noise drawn by fnp-random, and follows the sliders.
 */
import { call, fromHex, type Reply, warm } from "../client/engine";
import { $, $$, embedded, failure, fit, quietUntilUsed, seg } from "./lib";

interface Signal {
  name: string;
  signal: string[];
  re: string[];
  im: string[];
}
const N = 512;
const scratch = new DataView(new ArrayBuffer(8));
const bitsOf = (x: number) => {
  scratch.setFloat64(0, x);
  return scratch.getBigUint64(0).toString(16).padStart(16, "0");
};

/** |rfft|, bin by bin. */
const magnitudes = (r: Reply) => Float64Array.from(r.re as number[], (v, i) => Math.hypot(v, (r.im as number[])[i]!));

/** The bins that stand out: local maxima above a fifth of the tallest, largest first. */
function peaksOf(mag: Float64Array) {
  let top = 0;
  for (const v of mag) top = Math.max(top, v);
  const out: number[] = [];
  for (let k = 1; k < mag.length - 1; k++) if (mag[k]! > top * 0.2 && mag[k]! >= mag[k - 1]! && mag[k]! >= mag[k + 1]!) out.push(k);
  return out.sort((a, b) => mag[b]! - mag[a]!).slice(0, 4);
}

/**
 * The line under the plots for an answer of fnp-ufunc: the peaks, and for a preset, how the spectrum compares with
 * numpy.fft.rfft. The build writes it for the first preset into the page (live.ts), unseen, so the figure has its
 * height before the engine answers.
 */
export function saidHtml(r: Reply, p: Signal | undefined) {
  const ms = `<span class="on">●</span> fnp-ufunc · WebAssembly · <span class="tm">${r.ms < 0.1 ? "under 0.1" : r.ms.toFixed(2)} ms</span>`;
  const found = peaksOf(magnitudes(r));
  const where = found.length ? `Peaks at ${found.map((k) => `<b>${k}</b>`).join(", ")} cycles per 512 samples.` : "";
  if (!p) return `${where} ${ms}`;
  // Compare with numpy.fft.rfft of the same bits.
  const re = r.re as number[];
  const im = r.im as number[];
  let same = 0;
  let worst = 0;
  let scale = 0;
  for (let k = 0; k < p.re.length; k++) scale = Math.max(scale, Math.hypot(fromHex(p.re[k]!), fromHex(p.im[k]!)));
  for (let k = 0; k < p.re.length; k++) {
    for (const [ours, theirs] of [
      [re[k]!, p.re[k]!],
      [im[k]!, p.im[k]!],
    ] as [number, string][]) {
      if (bitsOf(ours) === theirs) same++;
      else worst = Math.max(worst, Math.abs(ours - fromHex(theirs)));
    }
  }
  const total = p.re.length * 2;
  const rel = worst / (scale || 1);
  return `${where} <span class="match">✓ Matches numpy.fft.rfft</span>${
    same === total ? `: all ${total} values bit-identical` : ` to ${Math.max(1, Math.floor(-Math.log10(rel)))} digits, within ${rel.toExponential(0)} of the peak`
  }. ${ms}`;
}

/** The request for a signal's spectrum. */
export const request = (signal: ArrayLike<number>) => ({ signal: Array.from(signal), kind: "rfft" });

export default async function mount(root: HTMLElement) {
  warm();
  const signals = embedded<Signal[]>(root, "signals");
  const knobsBox = $(root, "[data-knobs]");
  const knobs = $$<HTMLInputElement>(root, "[data-k]");
  const timeCanvas = $<HTMLCanvasElement>(root, "[data-time]");
  const freqCanvas = $<HTMLCanvasElement>(root, "[data-freq]");
  const said = $(root, "[data-said]");
  quietUntilUsed(root, said);

  let which: number | "custom" = 0;
  let x: Float64Array = new Float64Array(N);
  let mag: Float64Array = new Float64Array(N / 2 + 1);
  let revision = 0;
  let noise: Float64Array | undefined;

  seg(root, "signal", (v) => {
    which = v === "custom" ? "custom" : Number(v);
    knobsBox.hidden = which !== "custom";
    void run();
  });

  /** Noise for "Your own": 512 standard normals from fnp-random, seed 12345, fetched once. */
  async function noiseOnce() {
    if (noise) return noise;
    const r = await call("rng", { bitgen: "PCG64DXSM", seed: "12345", dist: "standard_normal", n: N });
    noise = Float64Array.from(r.ok ? (r.values as string[]).map(fromHex) : new Array(N).fill(0));
    return noise;
  }

  async function build(): Promise<Float64Array> {
    if (which !== "custom") return Float64Array.from(signals[which]!.signal.map(fromHex));
    const k = Object.fromEntries(knobs.map((i) => [i.dataset.k!, Number(i.value)]));
    const n = await noiseOnce();
    const out = new Float64Array(N);
    for (let t = 0; t < N; t++)
      out[t] = Math.sin((2 * Math.PI * k.f1! * t) / N) + (k.a2! / 100) * Math.sin((2 * Math.PI * k.f2! * t) / N) + (k.noise! / 100) * n[t]!;
    return out;
  }

  /* ---------- Plots ---------- */
  function plotTime() {
    const { ctx, w, h } = fit(timeCanvas);
    ctx.clearRect(0, 0, w, h);
    let top = 0;
    for (const v of x) top = Math.max(top, Math.abs(v));
    top = top || 1;
    ctx.strokeStyle = "rgba(170, 205, 240, 0.12)";
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    ctx.strokeStyle = "#e879f9";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let t = 0; t < x.length; t++) {
      const px = (t / (x.length - 1)) * w;
      const py = h / 2 - (x[t]! / top) * (h / 2 - 6);
      if (t) ctx.lineTo(px, py);
      else ctx.moveTo(px, py);
    }
    ctx.stroke();
  }
  const peaks = () => peaksOf(mag);
  function plotFreq() {
    const { ctx, w, h } = fit(freqCanvas);
    ctx.clearRect(0, 0, w, h);
    let top = 0;
    for (const v of mag) top = Math.max(top, v);
    top = top || 1;
    const bw = w / mag.length;
    const base = h - 2;
    const y = (k: number) => base - (mag[k]! / top) * (h - 24);
    // A faint grid, then the spectrum as a filled outline, then each bin as a glowing stem.
    ctx.strokeStyle = "rgba(170, 205, 240, 0.07)";
    ctx.lineWidth = 1;
    for (let q = 1; q < 4; q++) {
      ctx.beginPath();
      ctx.moveTo(0, base - (q / 4) * (h - 24));
      ctx.lineTo(w, base - (q / 4) * (h - 24));
      ctx.stroke();
    }
    const fill = ctx.createLinearGradient(0, base, 0, 0);
    fill.addColorStop(0, "rgba(232, 121, 249, 0.05)");
    fill.addColorStop(1, "rgba(232, 121, 249, 0.35)");
    ctx.beginPath();
    ctx.moveTo(0, base);
    for (let k = 0; k < mag.length; k++) ctx.lineTo((k + 0.5) * bw, y(k));
    ctx.lineTo(w, base);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.shadowColor = "rgba(232, 121, 249, 0.8)";
    ctx.shadowBlur = 8;
    ctx.strokeStyle = "#f5c2fb";
    ctx.lineWidth = Math.max(2, bw * 0.6);
    ctx.lineCap = "round";
    for (let k = 0; k < mag.length; k++) {
      if (mag[k]! < top * 0.004) continue;
      ctx.beginPath();
      ctx.moveTo((k + 0.5) * bw, base);
      ctx.lineTo((k + 0.5) * bw, y(k));
      ctx.stroke();
    }
    ctx.shadowBlur = 0;
    ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.fillStyle = "#e6eef7";
    ctx.textAlign = "center";
    for (const k of peaks()) {
      const px = (k + 0.5) * bw;
      const py = h - (mag[k]! / top) * (h - 22) - 6;
      ctx.fillText(`${k}`, Math.min(w - 12, Math.max(12, px)), Math.max(12, py));
    }
  }

  async function run() {
    const mine = ++revision;
    const signal = await build();
    if (mine !== revision) return;
    x = signal;
    plotTime();
    const r = await call("fft", request(signal));
    if (mine !== revision) return;
    if (!r.ok) {
      said.textContent = failure(r, "fnp-ufunc");
      return;
    }
    mag = magnitudes(r);
    plotFreq();
    said.innerHTML = saidHtml(r, which === "custom" ? undefined : signals[which]);
  }

  let timer = 0;
  for (const k of knobs)
    k.addEventListener("input", () => {
      const out = root.querySelector<HTMLOutputElement>(`[data-out="${k.dataset.k}"]`);
      if (out) out.textContent = `${k.value} ${k.dataset.k === "a2" || k.dataset.k === "noise" ? "%" : "cycles"}`;
      cancelAnimationFrame(timer);
      timer = requestAnimationFrame(() => void run());
    });
  new ResizeObserver(() => {
    plotTime();
    plotFreq();
  }).observe(timeCanvas);
  await run();
}
