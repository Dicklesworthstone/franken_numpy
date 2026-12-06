import type { Urls } from "../build";
import { oracle } from "../data";
import { docHref } from "../docs";
import { answer } from "../answers";
import { fromHex } from "../client/engine";
import { compareHtml, msHtml, opening as openingPreset, readsHtml, request } from "../figures/linalg";
import { readsHtml as drawsReads, request as drawsRequest, saidHtml as drawsSaid } from "../figures/draws";
import { request as fftRequest, saidHtml as fftSaid } from "../figures/spectrum";
import { liveArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, select, seg, type Chapter } from "../parts";
import { fft as fftAgreement, kinds as checked, leastDigits, linalg as linalgAgreement } from "../verified";

/** The methods the histogram figure offers, as the oracle captured them, with the call each stands for. */
const DRAW_LABELS: Record<string, string> = {
  standard_normal: "standard_normal()",
  exponential: "exponential(1)",
  gamma: "gamma(2, 1)",
  beta: "beta(2, 5)",
  standard_t: "standard_t(3)",
  binomial: "binomial(10, 0.5)",
  poisson: "poisson(4)",
};
const histN = oracle.hist[0]?.n ?? 1_000_000;

// What the engine answers to the first request of each figure (answers.ts), with about the run times a reader's
// browser shows.
const firstPreset = oracle.linalg[openingPreset(oracle.linalg)]!;
const linalgFirst = await answer("linalg", request(firstPreset.matrix.flat(), firstPreset), 2.5);
const fftFirst = await answer("fft", fftRequest(oracle.fft[0]!.signal.map(fromHex)), 1.1);
// The engine times the drawing and the binning itself: those times too are set to a reader's.
const drawsFirst = { ...(await answer("sample", drawsRequest(oracle.hist[0]!), 49)), ms_draw: 8, ms_hist: 41 };

export const live: Chapter = {
  id: "live",
  number: "02",
  label: "Live",
  short: "Live",
  colour: "#e879f9",
  title: "The real math, *running in this tab*.",
  thesis:
    "Each demo below runs FrankenNumPy’s own Rust crates, compiled to WebAssembly, on inputs you choose. Drag, pick and type: every number is computed as you watch, and NumPy’s answers sit beside them.",
  sections: [
    ["linalg", "Linear algebra", "SVD · eig · inv", "computed by fnp-linalg on every drag"],
    ["spectrum", "Fourier transforms", "512 → 257", "samples to frequencies, by fnp-ufunc, as you move a slider"],
    ["draws", "Random sampling", grouped(histN), "draws in your browser, binned exactly as NumPy bins them"],
  ],
  art: liveArt(firstPreset),
};

/** The digits fnp-linalg shares with numpy.linalg across the presets, fewest to most (verified.ts): "11–15". */
const linalgDigits = (() => {
  const finite = linalgAgreement.map((p) => p.digits).filter(Number.isFinite);
  if (!finite.length) return "";
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  return lo === hi ? String(lo) : `${lo}–${hi}`;
})();
/** How the figures' headers say the agreement: to so many digits, or bit for bit where every value is. */
const agree = (n: number, what: string, digits: string) =>
  digits ? `All *${n}* ${what} to *${digits} digits*` : `All *${n}* ${what} bit for bit`;

export function renderLive(urls: Urls) {
  void urls;
  const presets = oracle.linalg;
  const signals = oracle.fft;
  return (
    chapterOpen(live) +
    section({
      id: "linalg",
      eyebrow: "Linear algebra",
      title: "Drag a matrix, *watch space bend*.",
      kicker:
        "The two arrows are the matrix’s columns. Drag their tips: fnp-linalg recomputes the determinant, inverse, singular values and eigenvalues in this tab, and the unit circle turns into the ellipse they describe.",
      more: ["Linear algebra in fnp-linalg", docHref("algorithm-catalog")],
      body: figure({
        name: "linalg",
        result: agree(presets.length, "presets agree with numpy.linalg", linalgDigits),
        hint: "Bend space with a matrix.",
        kind: "live",
        source: ["linalg", "numpy"],
        body: `<div class="controls">${seg(
          "preset",
          "Matrix",
          presets.map((p, i) => [String(i), p.name] as [string, string]),
          String(Math.max(0, presets.findIndex((p) => p.name === "Symmetric"))),
        )}</div><div class="la" data-la><div class="la-stage"><canvas data-plane role="img" aria-label="The plane under the matrix"></canvas><p class="la-hint" aria-hidden="true">Drag the arrow tips</p></div><div class="la-side"><div class="la-matrix" role="group" aria-label="The matrix; edit any entry"><span class="br l" aria-hidden="true"></span>${["a", "b", "c", "d"]
          .map((k) => `<label class="la-cell"><span class="sr">Entry ${k}</span><input data-m="${k}" inputmode="decimal" spellcheck="false" autocomplete="off"></label>`)
          .join("")}<span class="br r" aria-hidden="true"></span></div><dl class="la-reads" data-reads>${mark(readsHtml(linalgFirst), "data-frame", true)}</dl><p class="la-numpy" data-numpy aria-live="polite">${mark(
          compareHtml(linalgFirst, firstPreset),
          "data-frame",
          true,
        )}</p><p class="la-ms" data-ms>${mark(msHtml(linalgFirst), "data-frame", true)}</p></div></div>${embed("linalg", presets)}`,
        caption: "Determinant, SVD, eigenvalues and inverse, recomputed on every drag.",
        chips: ["pure Rust", "no fused multiply-add", `NumPy ${oracle.captured_with.numpy}`],
        how: `NumPy’s answers for the presets were recorded with \`numpy.linalg\` (NumPy ${oracle.captured_with.numpy}, Linux x86-64) by src/oracle/capture.py. These are fnp-linalg’s own pure-Rust kernels, the ones a Rust program gets from the crate. They avoid fused multiply-add, so their results are the same bytes on every machine. The digits in the header are the fewest that the determinant, singular values, inverse, eigenvalues and solution of Ax = b share with NumPy’s on each preset, as this page’s engine computed them when the page was built: ${linalgAgreement.map((p) => `${p.name.toLowerCase()} ${Number.isFinite(p.digits) ? p.digits : "every bit"}`).join(", ")}.`,
      }),
    }) +
    section({
      id: "spectrum",
      eyebrow: "Fourier transforms",
      title: "From a signal *to its spectrum*.",
      kicker: "Pick a signal or shape your own. fnp-ufunc’s FFT turns 512 samples into 257 frequencies in this tab, fast enough to follow a slider.",
      more: ["The algorithm catalog", docHref("algorithm-catalog")],
      body: figure({
        name: "spectrum",
        result: agree(signals.length, "signals match numpy.fft.rfft", Number.isFinite(leastDigits(fftAgreement)) ? String(leastDigits(fftAgreement)) : ""),
        hint: "Play two tones at once.",
        kind: "live",
        source: ["ufunc", "numpy"],
        body: `<div class="controls">${seg(
          "signal",
          "Signal",
          [...signals.map((s, i) => [String(i), s.name] as [string, string]), ["custom", "Your own"]],
          "0",
        )}</div><div class="sp" data-sp><div class="sp-knobs" data-knobs hidden>${[
          ["f1", "Tone A", 1, 120, 10, "cycles"],
          ["f2", "Tone B", 1, 120, 40, "cycles"],
          ["a2", "Tone B level", 0, 100, 50, "%"],
          ["noise", "Noise", 0, 100, 0, "%"],
        ]
          .map(
            ([k, label, lo, hi, v, unit]) =>
              `<label class="sp-knob"><span>${label}</span><input type="range" data-k="${k}" min="${lo}" max="${hi}" value="${v}" step="1"><output data-out="${k}">${v} ${unit}</output></label>`,
          )
          .join(
            "",
          )}</div><div class="sp-plots"><div class="sp-plot"><p class="micro">Signal, 512 samples</p><canvas data-time role="img" aria-label="The signal"></canvas></div><div class="sp-plot"><p class="micro">Spectrum, |rfft| over 257 frequencies</p><canvas data-freq role="img" aria-label="Its spectrum"></canvas></div></div><p class="sp-said" data-said aria-live="polite">${mark(fftSaid(fftFirst, signals[0]), "data-frame", true)}</p></div>${embed("signals", signals)}`,
        caption: "512 samples in, 257 frequencies out, as fast as a slider moves.",
        chips: ["Cooley–Tukey", "Bluestein", `NumPy ${oracle.captured_with.numpy}`],
        how: `The preset signals are built in Python and their bits stored with \`numpy.fft.rfft\` of each (NumPy ${oracle.captured_with.numpy}). The transform here is fnp-ufunc’s own, in Rust: Cooley–Tukey, with Bluestein’s algorithm for lengths that are not a power of two. The digits in the header are the fewest any frequency shares with NumPy’s, relative to the spectrum’s peak, as this page’s engine computed them when the page was built.`,
      }),
    }) +
    section({
      id: "draws",
      eyebrow: "Random sampling",
      title: `${grouped(histN)} draws, *in a blink*.`,
      kicker: `fnp-random draws ${grouped(histN)} values in this tab and bins them. NumPy binned its own ${grouped(histN)} draws from the same seed, and every count matches.`,
      more: ["Determinism guarantees", docHref("determinism-guarantees")],
      body: figure({
        name: "draws",
        result: `*${grouped(histN)}* draws · *${checked.hist.same} / ${checked.hist.total}* histograms equal NumPy’s, bin for bin`,
        hint: "Summon a million draws.",
        kind: "live",
        source: ["random", "numpy"],
        body: `<div class="controls">${select(
          "dist",
          "Distribution",
          oracle.hist.map((h) => [h.dist, DRAW_LABELS[h.dist] ?? h.dist] as [string, string]),
          "standard_normal",
        )}</div><div class="dr" data-dr><canvas data-hist role="img" aria-label="Histogram of the draws"></canvas><dl class="dr-reads" data-reads>${mark(drawsReads(drawsFirst, oracle.hist[0]!), "data-frame", true)}</dl><p class="dr-said" data-said aria-live="polite">${mark(
          drawsSaid(drawsFirst, oracle.hist[0]!),
          "data-frame",
          true,
        )}</p></div>${embed("hist", oracle.hist)}`,
        caption: "Drawn and binned in your tab, beside NumPy’s own counts.",
        chips: ["seed 12345", "PCG64DXSM", `NumPy ${oracle.captured_with.numpy}`],
        how: `Seed 12345 on PCG64DXSM. NumPy’s counts come from \`numpy.histogram\` of \`Generator(PCG64DXSM(12345)).<method>(${histN})\` on NumPy ${oracle.captured_with.numpy}. The header counts the distributions whose every bin, and the bits of whose mean and standard deviation, this page’s engine reproduced when the page was built.`,
      }),
    }) +
    chapterClose
  );
}
