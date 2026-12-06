import type { Urls } from "./build";
import { dropin, renderDropin } from "./chapters/dropin";
import { exact, renderExact } from "./chapters/exact";
import { hardened, renderHardened } from "./chapters/hardened";
import { live, renderLive } from "./chapters/live";
import { proof, renderProof } from "./chapters/proof";
import { renderRust, rust } from "./chapters/rust";
import { renderSpeed, speed } from "./chapters/speed";
import { best, code, divergences, dropin as suite, fuzz, oracle, perf, pyUnsafe, version } from "./data";
import { intro } from "./intro";
import { crates, pypi, repo } from "./layout";
import { answer } from "./answers";
import { detailHtml, engineHtml, mainHtml, noteHtml, request, type Result } from "./figures/lattice";
import { embed, grouped, icon, mark, title, type Chapter } from "./parts";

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

const hero = (urls: Urls) => `
<section class="hero" aria-labelledby="hero-title" id="fig-lattice" data-fig="lattice">
<div class="hero-grid wrap">
<div class="hero-copy"><p class="pill"><span class="joint on" aria-hidden="true"></span>NumPy in Rust<i></i>v${version}<i></i><a href="${pypi}">PyPI</a> and <a href="${crates}">crates.io</a></p>
<h1 class="d1" id="hero-title"><span>NumPy, rebuilt</span> <span>in Rust.</span> <span><em class="g">Same answers.</em></span></h1>
<p class="lede">Swap one import. All ${oracle.surface.length} NumPy names answer, ${passRate}% of NumPy’s own tests pass, and Rust kernels return the same results up to ${Math.round(best.speedup)}× faster.</p>
<p class="swap"><span class="sr">The one-line change: </span><del>import numpy as np</del><ins>import fnp_python as np</ins></p>
<div class="cta"><a class="btn go" href="#live">Try it live${icon("down")}</a><span class="install-chip"><span><b>pip</b> install frankennumpy</span><button type="button" class="copy-btn" data-copy="pip install frankennumpy" aria-label="Copy the install command"><span class="cp">${icon("copy")}</span><span class="ok">${icon("check")}</span></button></span></div></div>
<div class="lattice-stage"><ul class="lattice-key" aria-hidden="true"><li class="k-stored">stored</li><li class="k-repeat">repeated by a zero stride, never copied</li><li class="k-read">the cell being read</li></ul><canvas role="img" aria-label="Operand A, shape (4, 1), and operand B, shape (3,), each drawn stretched to the result's shape (4, 3). Cells an operand stores are solid; cells its zero strides repeat are hollow."></canvas></div>
</div>
<div class="wrap console-wrap"><div class="console" data-console>
<div><p class="micro" id="console-title">Broadcast two arrays</p>
<div class="operands" role="group" aria-labelledby="console-title">
<div class="operand a"><i aria-hidden="true"></i><label class="field"><span class="sr">Operand A shape</span><span aria-hidden="true">A&nbsp;=&nbsp;(</span><input data-shape="a" value="4, 1" inputmode="numeric" spellcheck="false" autocomplete="off"><span aria-hidden="true">)</span></label>${dtypeSelect("a", "float64")}</div>
<div class="operand b"><i aria-hidden="true"></i><label class="field"><span class="sr">Operand B shape</span><span aria-hidden="true">B&nbsp;=&nbsp;(</span><input data-shape="b" value="3," inputmode="numeric" spellcheck="false" autocomplete="off"><span aria-hidden="true">)</span></label>${dtypeSelect("b", "float64")}</div>
<div class="presets" role="group" aria-label="Examples">${presets
  .map(([id, label]) => `<button type="button" class="preset" data-preset="${id}" aria-pressed="${id === "outer"}">${label}</button>`)
  .join("")}</div></div></div>
<div class="verdict"><p class="micro">fnp-ndarray and fnp-dtype answer</p><p class="verdict-main" data-main aria-live="polite">${mainHtml(first)}</p>
<dl data-detail>${mark(`<dt>Elements</dt><dd>12</dd><dt>A strides</dt><dd>(8, <span class="z">0</span>) bytes</dd><dt>B strides</dt><dd>(<span class="z">0</span>, 8) bytes</dd>`, "data-nojs")}${mark(detailHtml(first), "data-js")}</dl>
<p class="numpy-says note" data-numpy data-js aria-live="polite">${noteHtml(first)}</p>
<p class="engine-line" data-engine>${mark("Computed when you change an operand, by the crates compiled to WebAssembly.", "data-nojs")}${mark(engineHtml(first), "data-frame", true)}</p></div>
</div>${embed("presets", presets.map(([id, , a, da, b, db]) => ({ id, a: shapeText(a), da, b: shapeText(b), db })))}</div>
</section>
<div class="wrap"><ul class="stats">${stats()
  .map(([n, label, note, to]) => `<li><a href="${to}"><b>${n}</b><strong>${label}</strong><span>${note}</span></a></li>`)
  .join("")}</ul></div>`;

/** A scorecard cell's speedup, rounded as the chart rounds it; the build stops if the cell is gone. */
function speedOf(cell: string) {
  const c = perf.cells.find((x) => x.cell === cell);
  if (!c) throw Error(`The perf scorecard has no cell "${cell}"`);
  return `${Math.round(c.speedup)}×`;
}

const stats = (): [string, string, string, string][] => {
  const pairs = oracle.promotion.dtypes.length ** 2;
  return [
    [`${oracle.surface.length}<small>/${oracle.surface.length}</small>`, "names in numpy.__all__", "Every one answers on fnp_python, checked against live NumPy in CI.", "#surface"],
    [`${passRate}%`, "of NumPy’s own tests pass", `${grouped(suite.swapPass)} of the ${grouped(suite.numpyPass)} that pass on NumPy, across ${suite.modules} modules, with fnp_python in its place.`, "#suite"],
    [`${Math.round(best.speedup)}×`, "faster isin on floats", `16M float64s against 65,536. float16 matmul ${speedOf("matmul f16 256x256")}, int64 matmul ${speedOf("matmul int64 256x256")}.`, "#scorecard"],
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

/** What a reader takes away, each with the section that shows it. */
const gets: [string, string, string][] = [
  ["Every NumPy name", `All ${oracle.surface.length} in numpy.__all__, behind one import.`, "#surface"],
  ["NumPy’s exact answers", "Same dtypes, same shapes, same bytes out.", "#exact"],
  ["Rust kernels where it counts", `float16, integers, strings and sets, up to ${Math.round(best.speedup)}× faster.`, "#scorecard"],
  ["Reproducible random streams", "Bit for bit with NumPy, from Python or from Rust.", "#rng"],
  ["Files that can’t hurt you", "Every size checked before a byte is allocated.", "#hostile"],
  ["Safe Rust underneath", `${code.safeCrates} of ${code.crates} crates forbid unsafe code; ${grouped(code.tests)} tests guard the rest.`, "#unsafe"],
];

const close = () => `
<section class="close" id="get" aria-labelledby="close-title"><div class="wrap"><div class="reveal">
<p class="kick"><span class="joint on" aria-hidden="true"></span>v${version}, open source</p>
<h2 class="d2" id="close-title">${title("Try it on *your own code*.")}</h2>
<p class="lede">Swap the import, run your own test suite, and compare. It’s one <code>pip install</code> from Python and one <code>cargo add</code> from Rust.</p></div>
<div class="get reveal">
<div><h3>${icon("python")}Python</h3><p>One package for CPython 3.13 and 3.14. It works alongside your NumPy, so everything you already use keeps working.</p>
<pre class="code" tabindex="0" aria-label="Python install and first call"><span class="c"># Wheels for Linux x86-64 and aarch64</span>
pip install frankennumpy

<span class="k">import</span> fnp_python <span class="k">as</span> np
rng <span class="k">=</span> np.random.<span class="f">default_rng</span>(<span class="n">12345</span>)
rng.<span class="f">standard_normal</span>(<span class="n">5</span>)   <span class="c"># NumPy's exact stream</span></pre></div>
<div><h3><span class="crab">${icon("crab")}</span>Rust</h3><p>Pure Rust, no Python and no C. Take only what you need: the random streams, the .npy reader, or the whole array engine.</p>
<pre class="code" tabindex="0" aria-label="Rust install and first call"><span class="c"># NumPy-identical random streams and bounded .npy I/O</span>
cargo add fnp-random fnp-io

<span class="k">let mut</span> rng <span class="k">=</span> fnp_random::Generator::<span class="f">from_pcg64_dxsm</span>(<span class="n">12345</span>)?;
<span class="k">let</span> x <span class="k">=</span> rng.<span class="f">standard_normal</span>(<span class="n">5</span>);   <span class="c">// same bits as NumPy</span></pre></div>
</div>
<ul class="gets reveal">${gets
  .map(([name, line, href]) => `<li><a href="${href}"><span class="tick" aria-hidden="true">${icon("check")}</span><b>${name}</b><span>${line}</span></a></li>`)
  .join("")}</ul>
<div class="cta reveal"><a class="btn go" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="/docs/">Read the docs${icon("right")}</a><a class="btn" href="${pypi}">PyPI${icon("out")}</a><a class="btn" href="${crates}">crates.io${icon("out")}</a></div>
</div></section>`;

export function home(urls: Urls) {
  return hero(urls) + intro() + parts.map(([, render]) => render(urls)).join("") + close();
}
