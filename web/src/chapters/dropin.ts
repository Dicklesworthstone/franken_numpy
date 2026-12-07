import type { Urls } from "../build";
import { dropin as suite, oracle, perf, tiers, tiersProbe } from "../data";
import { docHref } from "../docs";
import { blob, escape } from "../layout";
import { tallyHtml } from "../figures/suite";
import { detailHtml, opening } from "../figures/surface";
import { dropinArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, seg, type Chapter } from "../parts";

export const dropin: Chapter = {
  id: "dropin",
  number: "01",
  label: "Drop-in",
  short: "Drop-in",
  colour: "#5cc8f2",
  title: "One import, *the whole NumPy surface*.",
  thesis:
    "`import fnp_python as np` answers to every name in `numpy.__all__`. Hot paths run in Rust; every other call goes straight to NumPy’s own function, so it behaves exactly as NumPy’s does. Either way you get NumPy’s arrays, errors and warnings.",
  sections: [
    ["surface", "The surface", `${oracle.surface.length} / ${oracle.surface.length}`, "names in `numpy.__all__` answer"],
    ["suite", "NumPy’s own tests", grouped(suite.swapPass), `of the ${grouped(suite.numpyPass)} that pass on NumPy pass with the swap`],
    ["routing", "Under the import", String(Object.values(tiers).filter((t) => t === "fnp").length), "names are fnp_python’s own objects; the rest are NumPy’s, bound by identity"],
  ],
  art: dropinArt(),
};

/** A scorecard cell's speedup, as the routing figure's examples quote it: "28×". */
const fasterBy = (name: string) => {
  const c = perf.cells.find((x) => x.cell === name);
  if (!c) throw Error(`The perf scorecard has no cell "${name}"`);
  // The examples say the kernel returns NumPy's exact answer: the scorecard's own check.
  if (!c.equal) throw Error(`The perf scorecard does not record equal outputs for "${name}"`);
  return `${Math.round(c.speedup)}×`;
};
/** The four paths a call can take from `np.name` to its answer. */
type Path = "kernel" | "fallback" | "native" | "same";
/** Example calls for the routing figure: the call, the path that answers it, and why. */
const calls: [call: string, path: Path, why: string][] = [
  ["np.isin(a, b)", "kernel", `float64 arrays, default keywords: the Rust kernel runs, ${fasterBy("isin f64 16M x 65,536")} faster, with NumPy’s exact mask.`],
  ["np.matmul(x, y)", "kernel", `Two float16 matrices: the Rust kernel runs, ${fasterBy("matmul f16 256x256")} faster, with NumPy’s exact bytes.`],
  ["np.sort(x)", "kernel", `int16 values, the default kind: the Rust sort runs, ${fasterBy("sort int16 2^20")} faster, same order.`],
  ["np.strings.translate(s, t)", "kernel", `Unicode strings: the Rust kernel runs, ${fasterBy("strings.translate U16 x 65,536")} faster, character for character the same.`],
  ['np.isin(a, b, kind="table")', "fallback", "kind= asks for one of NumPy’s own algorithms, so you get NumPy’s, untouched."],
  ["np.random.default_rng(1)", "native", "fnp_python’s own Generator: its bit generator lives in Rust and draws NumPy’s exact stream."],
  ["np.float64(2.5)", "same", "The scalar types are NumPy’s own: fnp_python.float64 is numpy.float64."],
];

/**
 * The routing figure as a Sankey-style flow: every name in numpy.__all__ on the left, split by what answers it, each
 * band as tall as its count (one scale throughout); the last split, a Rust kernel or NumPy's own function, is made
 * call by call, so its two bands are drawn dashed and the same height. Each node is HTML placed over one SVG of bands
 * stretched to the box; on a phone the nodes stand as an indented list instead, each with a bar as long as its count.
 * Picking a call lights the path it takes (`data-on`, CSS only).
 */
function routing() {
  const count = (tier: "fnp" | "numpy", ...k: string[]) => oracle.surface.filter((s) => tiers[s.name] === tier && (!k.length || k.includes(s.kind))).length;
  const all = oracle.surface.length;
  const fnp = count("fnp");
  const own = count("numpy");
  const fns = count("fnp", "function", "ufunc");
  const mods = fnp - fns;
  if (fnp + own !== all) throw Error("The routing figure's two tiers do not add up to numpy.__all__");
  // One vertical scale (percent of the box per name), the 5% gap between the two tiers taken from 92%.
  const k = 87 / all;
  const span = (top: number, n: number): [number, number] => [top, top + n * k];
  const allY = span(6.5, all);
  const fnpY = span(4, fnp);
  const ownY = span(fnpY[1] + 5, own);
  const fnY = span(4, fns);
  const modY = span(fnY[1] + 3, mods);
  const half = (fnY[1] - fnY[0]) / 2;
  const kernelY: [number, number] = [fnY[0] - 2, fnY[0] - 2 + half];
  const fallbackY: [number, number] = [kernelY[1] + 2, kernelY[1] + 2 + half];
  const X = [0, 25, 50, 75];
  const BAR = 1.1;
  /** One band from a slice of one node to a slice of another, on the 1000 × 1000 grid the SVG stretches. */
  const band = (x0: number, a: [number, number], x1: number, b: [number, number], p: string, cls = "") => {
    const [sx, tx] = [(x0 + BAR) * 10, x1 * 10];
    const mx = (sx + tx) / 2;
    const [a0, a1, b0, b1] = [a[0] * 10, a[1] * 10, b[0] * 10, b[1] * 10].map((v) => v.toFixed(1));
    return `<path class="rb${cls}" data-p="${p}" d="M${sx} ${a0}C${mx} ${a0} ${mx} ${b0} ${tx} ${b0}L${tx} ${b1}C${mx} ${b1} ${mx} ${a1} ${sx} ${a1}Z"/>`;
  };
  const allSplit = allY[0] + fnp * k;
  const fnpSplit = fnpY[0] + fns * k;
  const fnMid = (fnY[0] + fnY[1]) / 2;
  const bands = [
    band(X[0]!, [allY[0], allSplit], X[1]!, fnpY, "kernel fallback native", " f"),
    band(X[0]!, [allSplit, allY[1]], X[1]!, ownY, "same", " o"),
    band(X[1]!, [fnpY[0], fnpSplit], X[2]!, fnY, "kernel fallback", " f"),
    band(X[1]!, [fnpSplit, fnpY[1]], X[2]!, modY, "native", " f"),
    band(X[1]!, ownY, X[3]!, ownY, "same", " o"),
    band(X[2]!, [fnY[0], fnMid], X[3]!, kernelY, "kernel", " f call"),
    band(X[2]!, [fnMid, fnY[1]], X[3]!, fallbackY, "fallback", " o call"),
    band(X[2]!, modY, X[3]!, modY, "native", " f"),
  ].join("");
  // name, the path tokens it lies on, column, its span, its level in the phone's list, its count (none for a per-call
  // leaf), its colour (FrankenNumPy's own, or NumPy's own), its words.
  const nodes: [id: string, p: string, col: number, y: [number, number], level: number, n: number, tone: "f" | "o", label: string][] = [
    ["all", "kernel fallback native same", 0, allY, 0, all, "f", `<b>${all}</b> names in <code>numpy.__all__</code>`],
    ["fnp", "kernel fallback native", 1, fnpY, 1, fnp, "f", `<b>${fnp}</b> fnp_python objects`],
    ["fn", "kernel fallback", 2, fnY, 2, fns, "f", `<b>${fns}</b> functions and ufuncs`],
    ["kernel", "kernel", 3, kernelY, 3, 0, "f", "<b>Rust kernel</b> when dtype, layout and keywords match"],
    ["fallback", "fallback", 3, fallbackY, 3, 0, "o", "<b>numpy.<i>name</i>(…)</b> NumPy’s own function, otherwise"],
    ["mod", "native", 2, modY, 2, mods, "f", `<b>${mods}</b> modules and native classes`],
    ["native", "native", 3, modY, 3, 0, "f", "<b>Rust state</b> Generator, SeedSequence, bit generators"],
    ["own", "same", 1, ownY, 1, own, "o", `<b>${own}</b> NumPy’s own, bound by identity`],
    ["same", "same", 3, ownY, 3, 0, "o", "<b>The same object</b> <code>fnp_python.rec is numpy.rec</code>"],
  ];
  const nodeHtml = nodes
    .map(
      ([id, p, col, [y0, y1], level, n, tone, label]) =>
        `<div class="rn ${tone}${n ? "" : " call"}" data-node="${id}" data-p="${p}" style="--x:${X[col]}%;--y0:${y0.toFixed(2)}%;--y1:${y1.toFixed(2)}%;--lv:${level};--w:${n ? ((n / all) * 100).toFixed(1) : 0}%"><i class="rn-bar"></i><p class="rn-l">${label}</p></div>`,
    )
    .join("");
  return `<div class="route" data-route data-on="${calls[0]![1]}"><div class="r-calls" role="group" aria-label="Example calls">${calls
    .map(([call, path], i) => `<button type="button" class="preset" data-call="${i}" data-path="${path}" aria-pressed="${i === 0}"><code>${escape(call)}</code></button>`)
    .join("")}</div>
<div class="r-flow"><svg class="r-bands" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">${bands}</svg>${nodeHtml}<p class="r-percall" aria-hidden="true">decided call by call</p></div>
<p class="r-said" data-said aria-live="polite"><code>${escape(calls[0]![0])}</code> ${escape(calls[0]![2])}</p>${embed("calls", calls)}</div>`;
}

export function renderDropin(urls: Urls) {
  const names = oracle.surface.length;
  const ours = Object.values(tiers).filter((t) => t === "fnp").length;
  const theirs = names - ours;
  const modulesWithDiffs = suite.perModule.filter((m) => m.d > 0).length;
  // The surface figure's names, as build.ts writes them to its data file.
  const rows = oracle.surface.map((s) => [s.name, s.kind, tiers[s.name]!] as [string, string, "fnp" | "numpy"]);
  return (
    chapterOpen(dropin) +
    section({
      id: "surface",
      eyebrow: "The surface",
      title: `${names} names, *checked at every build*.`,
      kicker: `A conformance test walks the live \`numpy.__all__\` on every CI run. ${ours} names are FrankenNumPy’s own objects; the rest, such as \`ndarray\` and the scalar types, are NumPy’s own, bound by identity so they never fall out of date.`,
      more: ["How coverage is locked", docHref("python-bindings-fnp-python")],
      body: figure({
        name: "surface",
        result: `*${names} / ${names}* NumPy names answer · *${ours}* are fnp_python’s own`,
        hint: "Look up your favourite function.",
        kind: "repo",
        source: ["numpy", "tree"],
        body: `<div class="controls"><label class="field filter surface-filter"><span class="sr">Find a name</span><input data-filter placeholder="Find a name: sort, linalg, float16…" spellcheck="false" autocomplete="off"></label>${seg(
          "tier",
          "Which answers",
          [
            ["all", `All ${names}`],
            ["fnp", `FrankenNumPy’s own · ${ours}`],
            ["numpy", `NumPy’s own · ${theirs}`],
          ],
          "all",
        )}<output class="surface-count" data-count aria-live="polite">${names} of ${names}</output></div><div class="surface-grid" data-grid data-src="${urls.surface}" role="group" aria-label="The names in numpy.__all__; arrow keys move between them"></div><p class="surface-detail" data-detail aria-live="polite">${mark("Hover, focus or tap a name to see what answers it.", "data-nojs")}${mark(detailHtml(rows[opening(rows)]!), "data-js")}</p><ul class="legend surface-legend"><li class="k-fnp">FrankenNumPy’s own object</li><li class="k-numpy">NumPy’s own object</li><li class="kinds"><b>fn</b> function <b>uf</b> ufunc <b>ty</b> scalar type <b>cl</b> class <b>mod</b> module <b>obj</b> object <b>k</b> constant</li></ul>`,
        caption: "Every name in `numpy.__all__`, by the object that answers it.",
        chips: [`NumPy ${oracle.captured_with.numpy}`, `fnp_python ${tiersProbe.fnp_python}`, "identity probe"],
        how: `Names from NumPy ${oracle.captured_with.numpy} on Linux x86-64, recorded by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}), including \`float128\` and \`complex256\`, which a macOS build of NumPy leaves out. Which object answers each name was probed from a build of fnp_python ${tiersProbe.fnp_python} at ${tiersProbe.commit} with \`fnp_python.<name> is numpy.<name>\`, using [src/oracle/tiers.py](${blob("web/src/oracle/tiers.py")}).`,
      }),
    }) +
    section({
      id: "suite",
      eyebrow: "NumPy’s own tests",
      title: "NumPy’s test suite, *run against fnp_python*.",
      kicker: `${suite.modules} of NumPy’s test modules run every day with fnp_python in NumPy’s place. ${grouped(suite.swapPass)} of the ${grouped(suite.numpyPass)} tests that pass on NumPy pass with the swap, and any regression fails the run.`,
      more: ["How the swap is made", docHref("ci-gate-topology")],
      body: figure({
        name: "suite",
        result: `*${grouped(suite.swapPass)} of ${grouped(suite.numpyPass)}* NumPy tests pass · *${suite.modules - modulesWithDiffs} of ${suite.modules}* modules pass them all`,
        hint: "Poke any module for its score.",
        kind: "data",
        source: ["dropin"],
        body: `<div class="suite-tally" data-tally>${mark(tallyHtml(suite.perModule), "data-js")}</div><div class="suite-map" data-map role="group" aria-label="${suite.modules} NumPy test modules; ${suite.modules - modulesWithDiffs} pass every test with fnp_python swapped in, and the other ${modulesWithDiffs} hold the ${suite.divergences} tracked tests."></div><ul class="legend"><li class="k-ok">Tests that pass with the swap</li><li class="k-warn">Tracked tests, each owned by an open bead: the band at a tile’s foot</li></ul>${embed("suite", suite.perModule)}`,
        caption: "NumPy’s own test modules, each sized by its test count.",
        chips: ["NumPy’s own suite", "fnp_python swapped in", suite.date],
        how: `Each tile is one of NumPy’s ${suite.modules} test modules, run twice: once on NumPy, once with fnp_python in its place. ${grouped(suite.swapPass)} of the ${grouped(suite.numpyPass)} tests that pass on NumPy pass with the swap. The swap covers NumPy’s module-level functions and its \`linalg\`, \`fft\`, \`random\` and \`polynomial\` modules. Modules with only a few tests are drawn at a small minimum size so they stay visible. Data: \`artifacts/dropin-numpy-suite-2026-10-08.json\`.`,
      }),
    }) +
    section({
      id: "routing",
      eyebrow: "Under the import",
      title: "Every name, *traced to its answer*.",
      kicker: "Fixed when the module loads; each call then takes its path.",
      more: ["The resolution model", docHref("python-attribute-resolution-model")],
      body: figure({
        name: "routing",
        result: `*${names}* names · *${ours}* fnp_python objects · *${theirs}* NumPy’s own, by identity`,
        hint: "Pick a call; watch its path light up.",
        kind: "example",
        source: ["tree"],
        body: routing(),
        caption: "Which object answers each call, and why.",
        chips: ["numpy.__all__", `fnp_python ${tiersProbe.fnp_python}`, "perf scorecard"],
        how: `Counts are of \`numpy.__all__\`, by what each name resolves to in fnp_python ${tiersProbe.fnp_python}; each band is as tall as its count. The examples follow fnp_python’s source: a function runs its Rust kernel when the call’s dtype, layout and keywords are ones the kernel covers, and NumPy’s own function otherwise. The speedups quoted are the ${perf.date} perf scorecard’s, for the same calls.`,
      }),
    }) +
    chapterClose
  );
}
