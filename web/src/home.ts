import type { Urls } from "./build";
import { dropin, renderDropin } from "./chapters/dropin";
import { exact, renderExact } from "./chapters/exact";
import { hardened, renderHardened } from "./chapters/hardened";
import { live, renderLive } from "./chapters/live";
import { proof, renderProof } from "./chapters/proof";
import { renderRust, rust } from "./chapters/rust";
import { renderSpeed, speed } from "./chapters/speed";
import { best, ciGates, code, divergences, dropin as suite, engine, fuzz, oracle, perf, pythons, pyUnsafe, tiersProbe, version } from "./data";
import { intro } from "./intro";
import { crates, escape, pypi, repo } from "./layout";
import { answer } from "./answers";
import { checks, count, KINDS, ORDER } from "./client/verify";
import { detailHtml, engineHtml, mainHtml, noteHtml, request, type Result } from "./figures/lattice";
import { embed, grouped, icon, ICONS, mark, title, type Chapter } from "./parts";

/** The chapters in reading order, each with its renderer. */
const parts: [Chapter, (u: Urls) => string][] = [
  [dropin, renderDropin],
  [live, renderLive],
  [speed, renderSpeed],
  [exact, renderExact],
  [hardened, renderHardened],
  [proof, renderProof],
  [rust, renderRust],
];
export const chapters = parts.map(([c]) => c);

export const homeNav = chapters
  .map((c) => `<a href="#${c.id}" data-spy="${c.id}" style="--chapter:${c.colour}"><span class="joint" aria-hidden="true"></span>${c.short}</a>`)
  .join("");

const DTYPES = ["bool", "int8", "uint8", "int16", "int32", "int64", "uint64", "float16", "float32", "float64", "complex64", "complex128"];
const dtypeSelect = (name: string, on: string) =>
  `<select data-dtype="${name}" aria-label="Operand ${name.toUpperCase()} dtype">${DTYPES.map((d) => `<option${d === on ? " selected" : ""}>${d}</option>`).join("")}</select>`;

/** What the hero's console can try. Each is broadcast by fnp-ndarray and promoted by fnp-dtype in the page. */
const presets: [id: string, label: string, a: number[], da: string, b: number[], db: string][] = [
  ["outer", "Column + row", [4, 1], "float64", [3], "float64"],
  ["batch", "Batch of matrices", [5, 1, 4], "float32", [3, 4], "float64"],
  ["image", "Image × channel gains", [480, 640, 3], "uint8", [3], "float32"],
  ["mixed", "uint64 + int8", [2, 3], "uint64", [3], "int8"],
  ["scalar", "Scalar + matrix", [], "float16", [2, 3], "int8"],
  ["mismatch", "Shapes that don’t fit", [3, 4], "float64", [3, 5], "float64"],
];

const shapeText = (s: number[]) => s.join(", ") + (s.length === 1 ? "," : "");

/** The share of the tests that pass on NumPy that also pass with fnp_python swapped in; the stats below give both counts. */
const passRate = ((suite.swapPass / suite.numpyPass) * 100).toFixed(1);

// What fnp-ndarray and fnp-dtype answer for the operands the console opens on (answers.ts), with about the run times a
// reader's browser shows: the whole call, and the engine's own time, which a browser's clock reads as under 1 ms.
// Without JavaScript the console keeps the strides alone.
const first = { ...(await answer("broadcast", request([4, 1], [3], "float64", "float64"), 5)), kernelMs: 0.05 } as unknown as Result;
if (!first.ok) throw Error("fnp-ndarray did not broadcast the console's first operands");

/*
 * The console's tally: every NumPy answer the page carries that the engine can re-derive bit for bit
 * (client/verify.ts), counted here from the same oracle the page ships, so the first frame says how many there are.
 */
const verifyList = checks({ numpy: oracle.captured_with.numpy, rng: oracle.rng, promotion: oracle.promotion, npy: oracle.npy_save, hostile: oracle.hostile, hist: oracle.hist });
const tally = count(verifyList);
const draws = verifyList.filter((c) => c.kind === "rng").reduce((n, c) => n + c.size, 0);
/** What NumPy asked for when it read the hostile file whose shape multiplies past 2^64: "96 GiB". */
const asked = (() => {
  const m = /allocate ([\d.]+) GiB/.exec(oracle.hostile.size_overflow?.numpy.message ?? "");
  if (!m || !verifyList.some((c) => c.id === "hostile/size_overflow")) throw Error("The oracle has no NumPy allocation message for the size-overflow file");
  return `${Math.round(Number(m[1]))} GiB`;
})();
/** The size of that file, which is all it really is. */
const bomb = (oracle.hostile.size_overflow!.hex.length / 2).toString();

/**
 * A number that rolls up to its value once, when the page first paints: each digit is a column of 0–9 that CSS
 * slides to the digit (home.css `.odo`), so only a transform moves and nothing is laid out again. The digits are
 * drawn by CSS, so the text a reader copies or a screen reader reads is the plain number beside them.
 */
const odo = (text: string, said = text) =>
  `<span class="odo" aria-hidden="true">${[...text]
    .map((ch, i) => (/\d/.test(ch) ? `<span class="dg" style="--d:${ch};--i:${i}"></span>` : `<span class="ch">${escape(ch)}</span>`))
    .join("")}</span><span class="sr">${escape(said)}</span>`;

/** The three numbers under the headline, each opening the part of the page that shows it. */
const proofStrip = () => {
  const names = oracle.surface.length;
  // "Same result" is the scorecard's own check that both libraries returned equal output for that cell.
  if (!best.equal) throw Error(`The fastest scorecard cell (${best.cell}) does not record equal results`);
  return [
    [`${odo(String(names), `${names} of ${names}`)}<small aria-hidden="true">/${names}</small>`, "NumPy names answer", "#surface", ""],
    [`${odo(`${passRate}%`)}`, "of NumPy’s own tests pass", "#suite", `${grouped(suite.swapPass)} of ${grouped(suite.numpyPass)}`],
    [`${odo(`${Math.round(best.speedup)}×`)}`, "faster isin, same result", "#scorecard", ""],
  ] as const;
};

/** A count that starts at 0 in a box as wide as its total, so it moves nothing as it grows (home.css `.fix`). */
const fixed = (attr: string, total: number) =>
  `<span class="fix"><span data-${attr}>0</span><span class="gh" aria-hidden="true">${grouped(total)}</span></span>`;

const PAUSE = '<path d="M8.5 5v14M15.5 5v14"/>';
const PLAY = '<path d="M7.5 4.8v14.4L19 12z"/>';
const svg = (d: string) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;

/** The glass chips pinned into the scene: each fact with where it comes from. LIVE ones are worked out in the tab. */
const chips = () => {
  const names = oracle.surface.length;
  return `<ul class="chips" aria-label="Evidence">
<li class="chip c1"><span class="cv"><b>${names}/${names}</b> names</span><span class="ev checked" title="Checked: every name in numpy.__all__ from NumPy ${escape(tiersProbe.numpy)}, looked up in fnp_python ${escape(tiersProbe.fnp_python)}">Checked</span></li>
<li class="chip c2"><span class="cv"><b>${Math.round(best.speedup)}×</b> isin</span><span class="ev measured" title="Measured: the ${escape(perf.date)} perf scorecard">Measured</span></li>
<li class="chip c3 live" data-chip="rng" data-state="pre"><span class="cv"><span class="swap2"><span class="pre"><b>${grouped(draws)}</b> NumPy draws, queued</span><span class="post"><b data-v>${grouped(draws)}</b> bit-identical draws</span></span></span><span class="ev live" title="Computed in this tab">Live</span></li>
<li class="chip c4 live" data-chip="hostile" data-state="pre" title="A ${bomb}-byte .npy whose header makes NumPy ask for ${asked}; fnp-io reads it in this tab"><span class="cv"><b>${asked}</b> .npy bomb →&nbsp;<span class="swap2"><span class="pre">queued</span><span class="post" data-v>refused</span></span></span><span class="ev live" title="Computed in this tab">Live</span></li>
</ul>`;
};

const tallyPanel = () => `<div class="panel tally-panel" role="tabpanel" aria-labelledby="tab-verify" data-panel="verify">
<div class="tally-head"><p class="tally-n">${fixed("n", tally.total)}<span class="of">/&#8202;${grouped(tally.total)}</span></p><p class="tally-what">NumPy answers re-derived in your tab, <strong>identical bit for bit</strong></p></div>
<div class="tally-body"><div class="tally-bar" aria-hidden="true">${ORDER.map((k) => `<span class="seg k-${k}" style="flex-grow:${tally.kinds[k]}"><i class="no" data-no="${k}"></i><i class="ok" data-ok="${k}"></i></span>`).join("")}</div>
<ul class="tally-keys">${ORDER.map((k) => `<li class="k-${k}"><span>${KINDS[k].name}</span> <b>${fixed(`k="${k}"`, tally.kinds[k])}/${grouped(tally.kinds[k])}</b></li>`).join("")}</ul>
<p class="tally-state"><span data-state data-js>Queued: starts once the page has loaded.</span><span data-nojs>With JavaScript on, FrankenNumPy’s crates re-derive these ${grouped(tally.total)} answers here and compare each with NumPy’s, bit for bit.</span></p></div>
<div class="tally-side"><button type="button" class="tally-ctl" data-ctl aria-label="Pause the check" data-js><span class="i-pause">${svg(PAUSE)}</span><span class="i-play">${svg(PLAY)}</span><span class="i-again">${icon("redo")}</span></button>
<details class="how"><summary>How it’s checked</summary><div class="how-pop"><p>Each answer was recorded from NumPy ${escape(oracle.captured_with.numpy)} on Linux x86-64 by src/oracle/capture.py, and ships with this page. Your browser asks FrankenNumPy’s crates, compiled to WebAssembly, the same questions, a few dozen at a time in a worker, and compares the replies exactly:</p><ul>
<li><b>${grouped(tally.kinds.rng)} random streams</b>: ${grouped(draws)} draws from ${oracle.rng.bitgens.length} bit generators, each draw’s 64 bits.</li>
<li><b>${grouped(tally.kinds.promotion)} promotion pairs</b>: the dtype <code>numpy.result_type</code> gives every pair.</li>
<li><b>${grouped(tally.kinds.npy)} .npy files</b>: every byte <code>numpy.save</code> writes.</li>
<li><b>${grouped(tally.kinds.hostile)} hostile .npy files</b>: the same verdict, refused or loaded.</li>
<li><b>${grouped(tally.kinds.hist)} histograms</b> of 1,000,000 draws each: every bin, and the bits of the mean and standard deviation.</li></ul>
<p>Two methods sit out, von Mises and Laplace: in WebAssembly their <code>cos</code> and <code>log</code> come from a different math library.</p></div></details></div>
</div>`;

const hero = (urls: Urls) => `
<section class="hero" aria-labelledby="hero-title" id="fig-lattice" data-fig="lattice">
<div class="hero-top">
<div class="scene" data-field><canvas role="img" aria-label="An animation of broadcasting: operand A and operand B are each drawn stretched to the result’s shape. The cells an operand stores are solid, the cells its zero strides repeat are hollow, and a byte flies from the stored cell each result cell reads."></canvas><div class="stage" data-stage><div class="stage-in" data-stage-in></div>${chips()}</div></div>
<div class="wrap hero-copy"><p class="pill"><span class="joint on" aria-hidden="true"></span><span class="pill-name">NumPy in Rust<i></i></span>v${version}<i></i><a href="${pypi}">PyPI</a><i></i><a href="${crates}">crates.io</a></p>
<h1 class="d1" id="hero-title"><span>NumPy, rebuilt</span> <span>in Rust.</span> <span><em class="g">Same answers.</em></span></h1>
<p class="lede">Swap one import. All ${oracle.surface.length} NumPy names answer, ${passRate}% of NumPy’s own tests pass, and Rust kernels return the same results up to ${Math.round(best.speedup)}× faster.</p>
<ul class="proof">${proofStrip()
  .map(([n, label, to, of]) => `<li><a href="${to}"><b class="pf-n">${n}</b><span class="pf-l">${label}</span>${of ? `<span class="pf-d">${of}</span>` : ""}</a></li>`)
  .join("")}</ul>
<div class="cta"><a class="btn go" href="#live">Try it live${icon("down")}</a><span class="install-chip"><span><b>pip</b> install frankennumpy</span><button type="button" class="copy-btn" data-copy="pip install frankennumpy" aria-label="Copy the install command"><span class="cp">${icon("copy")}</span><span class="ok">${icon("check")}</span></button></span></div></div>
</div>
<div class="wrap console-wrap"><div class="console" data-console>
<div class="tabs" role="tablist" aria-label="Try FrankenNumPy here"><button type="button" role="tab" id="tab-verify" aria-selected="true" data-tab="verify"><span class="dot" aria-hidden="true"></span>Check against NumPy</button><button type="button" role="tab" id="tab-broadcast" aria-selected="false" tabindex="-1" data-tab="broadcast">Broadcast two arrays</button></div>
${tallyPanel()}
<div class="panel bc-panel" role="tabpanel" aria-labelledby="tab-broadcast" data-panel="broadcast" data-off>
<div><p class="micro" aria-hidden="true">Two operands</p>
<div class="operands" role="group" aria-label="Two operands to broadcast">
<div class="operand a"><i aria-hidden="true"></i><label class="field"><span class="sr">Operand A shape</span><span aria-hidden="true">A&nbsp;=&nbsp;(</span><input data-shape="a" value="4, 1" inputmode="numeric" spellcheck="false" autocomplete="off"><span aria-hidden="true">)</span></label>${dtypeSelect("a", "float64")}</div>
<div class="operand b"><i aria-hidden="true"></i><label class="field"><span class="sr">Operand B shape</span><span aria-hidden="true">B&nbsp;=&nbsp;(</span><input data-shape="b" value="3," inputmode="numeric" spellcheck="false" autocomplete="off"><span aria-hidden="true">)</span></label>${dtypeSelect("b", "float64")}</div>
<div class="presets" role="group" aria-label="Examples">${presets
  .map(([id, label]) => `<button type="button" class="preset" data-preset="${id}" aria-pressed="${id === "outer"}">${label}</button>`)
  .join("")}</div></div></div>
<div class="verdict"><p class="micro">fnp-ndarray and fnp-dtype answer</p><p class="verdict-main" data-main aria-live="polite">${mainHtml(first)}</p>
<dl data-detail>${mark(`<dt>Elements</dt><dd>12</dd><dt>A strides</dt><dd>(8, <span class="z">0</span>) bytes</dd><dt>B strides</dt><dd>(<span class="z">0</span>, 8) bytes</dd>`, "data-nojs")}${mark(detailHtml(first), "data-js")}</dl>
<p class="numpy-says note" data-numpy data-js aria-live="polite">${noteHtml(first)}</p>
<p class="engine-line" data-engine>${mark("Computed when you change an operand, by the crates compiled to WebAssembly.", "data-nojs")}${mark(engineHtml(first), "data-frame", true)}</p></div>
</div>${embed("presets", presets.map(([id, , a, da, b, db]) => ({ id, a: shapeText(a), da, b: shapeText(b), db })))}${embed("verify-urls", { rng: urls.rng, npy: urls.npy, hostile: urls.hostile, extra: urls.extra })}</div></div>
</section>
<div class="wrap"><ul class="stats">${stats()
  .map(([n, label, note, to]) => `<li><a href="${to}"><b>${n}</b><strong>${label}</strong><span>${note}</span></a></li>`)
  .join("")}</ul></div>`;

/** The stats under the hero: what the proof strip in the hero does not already say. */
const stats = (): [string, string, string, string][] => {
  const pairs = oracle.promotion.dtypes.length ** 2;
  return [
    [
      `${code.safeCrates}<small>/${code.crates}</small>`,
      "crates forbid unsafe code",
      `The numeric core is safe Rust. The PyO3 bridge’s ${pyUnsafe.count} unsafe blocks and items are audited, under a CI ceiling of ${pyUnsafe.ceiling}.`,
      "#unsafe",
    ],
    [grouped(code.tests), "#[test] functions", `Plus ${fuzz.targets} fuzz targets, ${code.shards} NumPy parity shards and nine CI gates.`, "#gates"],
    [`${pairs}<small>/${pairs}</small>`, "dtype pairs promote as NumPy’s", `${oracle.rng.bitgens.length} bit generators draw NumPy’s streams bit for bit, and .npy files match numpy.save byte for byte.`, "#exact"],
  ];
};

/** What a reader takes away, three words at most each, with its picture and the section that shows it. */
const gets: [keyof typeof ICONS, string, string][] = [
  ["search", "Every NumPy name", "#surface"],
  ["scale", "NumPy’s exact answers", "#exact"],
  ["bolt", `Up to ${Math.round(best.speedup)}×`, "#scorecard"],
  ["shuffle", "Reproducible random streams", "#rng"],
  ["shield", "Hostile-file safe", "#hostile"],
  ["crab", "Safe Rust core", "#unsafe"],
];
for (const [, label] of gets) if (label.split(/\s+/).length > 3) throw Error(`The close's badge "${label}" has more than three words`);

/** What ships and runs today, each a fact from the repository, the oracle or this page's engine. */
const today = (): [n: string, what: string][] => {
  const names = oracle.surface.length;
  return [
    [`frankennumpy ${version}`, "on PyPI"],
    [`${code.crates} crates`, "on crates.io"],
    [`${names}/${names}`, "NumPy names answer"],
    [`${grouped(suite.swapPass)} of ${grouped(suite.numpyPass)}`, "NumPy tests pass"],
    [`${ciGates.size} CI gates`, "on every push to main"],
    [`${engine.crates.length} crates`, "running in this page"],
  ];
};

/**
 * The install card: a tab each for Python and Rust, three lines each, with a button that copies the install command.
 * The tabs are two radio buttons, so they work without a script, and both panes share one grid cell, so the card is
 * the taller pane's height whichever is chosen.
 */
const install = () => {
  const said = (s: string) => `<span class="c">${s}</span>`;
  const pane = (id: string, command: string, code: string, chips: string[]) =>
    `<div class="inst-pane ${id}"><div class="inst-code"><pre class="code" tabindex="0" aria-label="${id === "py" ? "Python" : "Rust"}: install and a first call">${code}</pre><button type="button" class="copy-btn" data-copy="${command}" aria-label="Copy: ${command}"><span class="cp">${icon("copy")}</span><span class="ok">${icon("check")}</span></button></div><ul class="fig-chips inst-chips">${chips
      .map((c) => `<li>${c}</li>`)
      .join("")}</ul></div>`;
  return `<div class="inst"><input class="sr" type="radio" name="inst" id="inst-py" checked><input class="sr" type="radio" name="inst" id="inst-rs"><div class="inst-bar"><label for="inst-py">${icon("python")}Python</label><label for="inst-rs"><span class="crab">${icon("crab")}</span>Rust</label></div>
<div class="inst-panes">${pane(
    "py",
    "pip install frankennumpy",
    `${said("$")} pip install frankennumpy
${said("&gt;&gt;&gt;")} <span class="k">import</span> fnp_python <span class="k">as</span> np
${said("&gt;&gt;&gt;")} np.<span class="f">isin</span>(a, b)   ${said(`# up to ${Math.round(best.speedup)}× faster, same mask`)}`,
    [`CPython ${pythons.join(" · ")}`, "Linux x86-64 · aarch64 wheels", "beside your NumPy"],
  )}${pane(
    "rs",
    "cargo add fnp-random fnp-io",
    `${said("$")} cargo add fnp-random fnp-io
<span class="k">let mut</span> rng <span class="k">=</span> fnp_random::Generator::<span class="f">from_pcg64_dxsm</span>(<span class="n">12345</span>)?;
<span class="k">let</span> x <span class="k">=</span> rng.<span class="f">standard_normal</span>(<span class="n">5</span>);   ${said("// NumPy’s exact bits")}`,
    ["pure Rust", "no Python, no C", `${code.crates} crates, take what you need`],
  )}</div></div>`;
};

const close = () => `
<section class="close" id="get" aria-labelledby="close-title"><div class="wrap"><div class="close-head">
<p class="kick"><span class="joint on" aria-hidden="true"></span>v${version}, open source</p>
<h2 class="d2" id="close-title">${title("Try it on *your own code*.")}</h2>
<p class="lede">Swap one import, run your own tests, compare.</p></div>
<div class="close-grid">${install()}
<div class="today"><p class="micro"><span class="live-dot" aria-hidden="true"></span>Running today</p><ul>${today()
  .map(([n, what]) => `<li><span class="tick" aria-hidden="true">${icon("check")}</span><span><b>${n}</b> ${what}</span></li>`)
  .join("")}</ul></div></div>
<ul class="gets">${gets.map(([k, label, href]) => `<li><a href="${href}"><span class="gi" aria-hidden="true">${icon(k)}</span><b>${label}</b></a></li>`).join("")}</ul>
<div class="cta"><a class="btn go" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="/docs/">Read the docs${icon("right")}</a><a class="btn" href="${pypi}">PyPI${icon("out")}</a><a class="btn" href="${crates}">crates.io${icon("out")}</a></div>
</div></section>`;

export function home(urls: Urls) {
  return hero(urls) + intro() + parts.map(([, render]) => render(urls)).join("") + close();
}
