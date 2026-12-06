import type { Urls } from "../build";
import { dropin as suite, oracle, tiers, tiersProbe } from "../data";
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

/** Example calls for the routing figure: the call, the leaf that answers it, and why. */
const calls: [call: string, leaf: string, why: string][] = [
  ["np.isin(a, b)", "a-kernel", "Both arrays are float64 and the keywords are the defaults, so the Rust kernel runs and returns NumPy’s exact mask."],
  ["np.matmul(x, y)", "a-kernel", "Two float16 matrices: NumPy has no BLAS for float16, and the Rust kernel covers the call."],
  ['np.isin(a, b, kind="table")', "a-numpy", "kind= asks for one of NumPy’s own algorithms, so the call goes to numpy.isin unchanged."],
  ["np.isin(z, b)", "a-numpy", "Complex inputs are outside the kernel, so numpy.isin answers."],
  ["np.fft.fft(x)", "a-numpy", "Some wrappers always call NumPy; np.fft.fft is one of them."],
  ["np.random.default_rng(1)", "b-native", "Returns fnp_python’s Generator, a native class whose bit generator lives in Rust and draws NumPy’s exact stream."],
  ["np.array([1, 2, 3])", "c-numpy", "np.array is NumPy’s own function: fnp_python works on NumPy’s ndarray, so there is nothing to wrap."],
  ["np.float64(2.5)", "c-numpy", "The scalar types are NumPy’s own: fnp_python.float64 is numpy.float64."],
];

/** Three lanes from one import, with the counts of numpy.__all__ that take each. */
function routing() {
  const kinds = (tier: "fnp" | "numpy", ...k: string[]) => oracle.surface.filter((s) => tiers[s.name] === tier && k.includes(s.kind)).length;
  const fns = kinds("fnp", "function", "ufunc");
  const rest = kinds("fnp", "module", "object", "class", "scalar", "constant");
  const own = oracle.surface.filter((s) => tiers[s.name] === "numpy").length;
  const leaf = (id: string, name: string, sub: string, tag = "") =>
    `<div class="r-leaf" data-leaf="${id}">${tag ? `<span class="r-tag">${tag}</span>` : ""}<b>${name}</b><small>${sub}</small></div>`;
  return `<div class="route" data-route data-on="a-kernel"><div class="r-calls" role="group" aria-label="Example calls">${calls
    .map(([call, l], i) => `<button type="button" class="preset" data-call="${i}" data-leaf-to="${l}" aria-pressed="${i === 0}"><code>${escape(call)}</code></button>`)
    .join("")}</div>
<div class="r-map"><p class="r-entry"><code>import fnp_python as np</code><span aria-hidden="true">then</span><code>np.<i>name</i></code></p>
<div class="r-lanes">
<div class="r-lane" data-lane="a"><p class="r-head"><b class="num">${fns}</b>fnp_python functions and ufuncs</p><p class="r-q">Does a Rust kernel cover this dtype, layout, size and these keywords?</p><div class="r-leaves">${leaf("a-kernel", "Rust kernel", "returns NumPy’s exact bytes", "yes")}${leaf("a-numpy", "numpy.<i>name</i>(…)", "NumPy’s own answer", "no")}</div></div>
<div class="r-lane" data-lane="b"><p class="r-head"><b class="num">${rest}</b>fnp_python modules and objects</p><p class="r-q">Overlay modules such as <code>np.linalg</code> and <code>np.random</code>, and objects that hold Rust state.</p><div class="r-leaves">${leaf("b-native", "Native class", "np.random.Generator, SeedSequence, the bit generators")}</div></div>
<div class="r-lane" data-lane="c"><p class="r-head"><b class="num">${own}</b>NumPy’s own objects</p><p class="r-q">Bound at import, so <code>fnp_python.rec is numpy.rec</code>.</p><div class="r-leaves">${leaf("c-numpy", "NumPy’s object itself", "no wrapper to drift out of date")}</div></div>
</div></div>
<p class="r-said" data-said aria-live="polite"><code>${escape(calls[0]![0])}</code> ${escape(calls[0]![2])}</p>${embed("calls", calls)}</div>`;
}

export function renderDropin(urls: Urls) {
  const names = oracle.surface.length;
  const ours = Object.values(tiers).filter((t) => t === "fnp").length;
  const theirs = names - ours;
  const modulesWithDiffs = suite.perModule.filter((m) => m.d > 0).length;
  // The routing figure's three lanes, counted as routing() counts them.
  const lane = (tier: "fnp" | "numpy", ...k: string[]) => oracle.surface.filter((s) => tiers[s.name] === tier && (!k.length || k.includes(s.kind))).length;
  const fns = lane("fnp", "function", "ufunc");
  const rest = lane("fnp", "module", "object", "class", "scalar", "constant");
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
      title: "Three ways a name *gets answered*.",
      kicker:
        "Which lane a name takes is fixed when the module loads. Inside the first, each call checks its arguments, and the conformance shards pin both sides of that check.",
      more: ["The resolution model", docHref("python-attribute-resolution-model")],
      body: figure({
        name: "routing",
        result: `Three lanes: *${fns}* functions, *${rest}* modules and objects, *${lane("numpy")}* NumPy’s own`,
        hint: "Send a call down a lane.",
        kind: "example",
        source: ["tree"],
        body: routing(),
        caption: "Which object answers each call, and why.",
        chips: ["numpy.__all__", `fnp_python ${tiersProbe.fnp_python}`],
        how: `Counts are of \`numpy.__all__\`, by what each name resolves to in fnp_python ${tiersProbe.fnp_python}. The examples follow fnp_python’s source: \`isin\` runs natively for matching real dtypes with the default keywords, and wrappers such as \`np.fft.fft\` call NumPy every time.`,
      }),
    }) +
    chapterClose
  );
}
