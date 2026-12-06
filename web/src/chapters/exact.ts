import type { Urls } from "../build";
import { dtypeCount, oracle } from "../data";
import { docHref } from "../docs";
import { blob, escape } from "../layout";
import { answer } from "../answers";
import { gridHtml, opening as promoteOpening, pickHtml, tallyHtml as promoteTally } from "../figures/promotion";
import { bytesOf, captured, drawn as npyDrawn, FIRST as NPY_FIRST, request as npyRequest, shell } from "../figures/npy";
import { callHtml, drawn, FIRST as RNG_FIRST, request as rngAsk } from "../figures/rng";
import { exactArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, select, seg, type Chapter } from "../parts";
import { draws as drawsChecked, kinds as checked } from "../verified";

/**
 * The methods the random-stream figure offers. von Mises and Laplace are left out: their
 * draws call `cos` and `log`, which in this page come from WebAssembly's math library rather
 * than glibc's, so the last bits of a few draws can differ here though not in native builds.
 */
const DIST_LABELS: Record<string, string> = {
  standard_normal: "standard_normal()",
  random: "random()",
  integers: "integers(0, 100)",
  normal: "normal(0, 1)",
  uniform: "uniform(0, 1)",
  exponential: "exponential(1)",
  standard_exponential: "standard_exponential()",
  gamma: "gamma(2, 1)",
  beta: "beta(2, 5)",
  standard_t: "standard_t(3)",
  binomial: "binomial(10, 0.5)",
  poisson: "poisson(4)",
  geometric: "geometric(0.25)",
  hypergeometric: "hypergeometric(20, 30, 10)",
  permutation: "permutation(12)",
  raw: "bit_generator.random_raw()",
};
const methods = Object.keys(DIST_LABELS).filter((d) => d === "raw" || d in oracle.rng.dists);

// What the engine answers to the first request of each figure (answers.ts), with about the run times a reader's
// browser shows.
const promoteFirst = await answer("promote", {}, 0.2);
const [rngOp, rngRequest] = rngAsk(RNG_FIRST, oracle.rng.draws);
const rngFirst = drawn(
  await answer(rngOp, rngRequest, 0.2),
  oracle.rng.series[`${RNG_FIRST.bitgen}/${RNG_FIRST.seed}`]?.[RNG_FIRST.dist],
  oracle.captured_with.numpy,
  RNG_FIRST.seed,
);
if ((promoteFirst.dtypes as string[]).join() !== oracle.promotion.dtypes.join()) throw Error("fnp-dtype and the NumPy oracle list the dtypes in different orders");
const npyCase = captured(oracle.npy_save, NPY_FIRST);
if (!npyCase) throw Error("The oracle has no numpy.save file for the .npy figure's first choice");
const npySaved = await answer("npy_save", npyRequest(npyCase), 0.3);
const npyFirst = (per: number) => npyDrawn(bytesOf(npySaved.hex), bytesOf(npyCase.hex), npySaved.ms, per, NPY_FIRST.shape === "8");

export const exact: Chapter = {
  id: "exact",
  number: "04",
  label: "Exact",
  short: "Exact",
  colour: "#4ade80",
  title: "Same seed, *same bits*.",
  thesis:
    "Reproducible work needs more than close answers. Each figure below computes FrankenNumPy’s side in your browser, and every bit matches NumPy’s.",
  sections: [
    ["rng", "Random streams", String(oracle.rng.bitgens.length), `bit generators and ${methods.length} methods, every bit of every draw compared`],
    ["promotion", "Type promotion", `${oracle.promotion.dtypes.length ** 2}`, "dtype pairs, each checked against `numpy.result_type`"],
    ["npy", ".npy bytes", String(oracle.npy_save.length), "files compared byte for byte with `numpy.save`"],
  ],
  art: await exactArt(),
};

export function renderExact(urls: Urls) {
  const { rng } = oracle;
  const npyDtypes = [...new Set(oracle.npy_save.map((c) => c.descr))];
  return (
    chapterOpen(exact) +
    section({
      id: "rng",
      eyebrow: "Random streams",
      title: `${grouped(drawsChecked.same)} draws, *all 64 bits NumPy’s*.`,
      kicker: `fnp-random, compiled to WebAssembly, draws in this tab, beside the ${rng.draws} draws NumPy ${oracle.captured_with.numpy} recorded for the same stream. Type your own seed to get the line of Python that checks it.`,
      more: ["Determinism guarantees", docHref("determinism-guarantees")],
      body: figure({
        name: "rng",
        result: `*${checked.rng.same} / ${checked.rng.total}* streams bit-identical: ${rng.bitgens.length} generators, ${methods.length} methods, ${rng.seeds.length} seeds`,
        hint: "Try to find a draw that differs.",
        kind: "live",
        source: ["random", "numpy"],
        body: `<div class="controls">${seg(
          "bitgen",
          "Bit generator",
          rng.bitgens.map((b) => [b, b] as [string, string]),
          "PCG64DXSM",
        )}${select(
          "dist",
          "Distribution",
          methods.map((d) => [d, DIST_LABELS[d]!] as [string, string]),
          "standard_normal",
        )}<div class="pick seed-pick"><span id="seed-label">Seed</span><div class="seed-row" role="group" aria-labelledby="seed-label">${rng.seeds
          .map((s) => `<button type="button" class="preset" data-seed="${s}" aria-pressed="${s === 12345}">${s}</button>`)
          .join("")}<label class="field seed-field"><span class="sr">Your own seed</span><input data-seed-input inputmode="numeric" placeholder="your seed" spellcheck="false" autocomplete="off"></label></div></div></div>
<pre class="code call" data-call>${mark(callHtml(RNG_FIRST, rng.draws), "data-js")}</pre><div class="draws" data-draws data-src="${urls.rng}" data-numpy="${oracle.captured_with.numpy}">${mark(
          rngFirst.rows,
          "data-frame",
          true,
        )}</div><p class="draws-tally" data-tally aria-live="polite">${mark(rngFirst.tally, "data-frame", true)}</p>`,
        caption: "Pick a generator, seed and method; compare all 64 bits.",
        chips: ["all 64 bits", `${rng.draws} draws a stream`, `NumPy ${oracle.captured_with.numpy}`],
        how: `NumPy’s values were recorded on Linux x86-64 with NumPy ${oracle.captured_with.numpy} by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}), for every bit generator, preset seed and method shown, and ship with this page. The header counts the streams, ${rng.draws} draws each, that this page’s engine drew bit for bit when the page was built; the console at the top of the page draws them all again in your tab. Two methods sit out, von Mises and Laplace: in WebAssembly their \`cos\` and \`log\` come from a different math library.`,
      }),
    }) +
    section({
      id: "promotion",
      eyebrow: "Type promotion",
      title: `${oracle.promotion.dtypes.length ** 2} dtype pairs, *one answer each*.`,
      kicker:
        "fnp-dtype computes the table in this tab and checks it against `numpy.result_type`. `promote` has no fallback arm, so a new dtype without rules does not compile.",
      more: ["The dtype system", docHref("dtype-system-fnp-dtype")],
      body: figure({
        name: "promotion",
        result: `*${checked.promotion.same} / ${checked.promotion.total}* dtype pairs equal \`numpy.result_type\``,
        hint: "Mix any two dtypes.",
        kind: "live",
        source: ["dtype", "numpy"],
        body: `<div class="promo" data-promo><div class="promo-table scroll-x" data-table>${mark(gridHtml(promoteFirst.table, oracle.promotion), "data-frame", true)}</div><div class="promo-side"><div class="promo-pick" data-pick-out aria-live="polite">${mark(
          pickHtml(promoteFirst.table, oracle.promotion, ...promoteOpening(oracle.promotion.dtypes)),
          "data-frame",
          true,
        )}</div><ul class="legend promo-legend"><li class="k-b">bool</li><li class="k-i">signed</li><li class="k-u">unsigned</li><li class="k-f">float</li><li class="k-c">complex</li></ul><p class="promo-names">Names give bit widths, as in Rust: i8 is int8, u64 is uint64, c128 is complex128.</p><p class="promo-tally" data-tally aria-live="polite">${mark(
          promoteTally(promoteFirst.table, oracle.promotion, promoteFirst.ms),
          "data-frame",
          true,
        )}</p></div></div>${embed("promotion", oracle.promotion)}`,
        caption: "Each cell: the row’s dtype combined with the column’s.",
        chips: [`${oracle.promotion.dtypes.length} numeric dtypes`, "symmetric table", `NumPy ${oracle.captured_with.numpy}`],
        how: `The ${oracle.promotion.dtypes.length} numeric dtypes make ${oracle.promotion.dtypes.length ** 2} of the ${dtypeCount ** 2} pairs in fnp-dtype’s full table, which covers ${dtypeCount} dtypes. The table is symmetric, and \`uint64\` with any signed integer gives \`float64\`: NumPy has no integer type that holds both 2^64 − 1 and negative numbers. NumPy’s answers were recorded with \`numpy.result_type\` by src/oracle/capture.py.`,
      }),
    }) +
    section({
      id: "npy",
      eyebrow: ".npy files",
      title: "The same file, *byte for byte*.",
      kicker:
        "fnp-io writes the .npy format itself, in your browser. Every byte is compared with what `numpy.save` wrote for the same array.",
      more: ["I/O formats", docHref("io-format-handling-fnp-io")],
      body: figure({
        name: "npy",
        result: `*${checked.npy.same} / ${checked.npy.total}* files byte-identical to \`numpy.save\``,
        hint: "Write a file; diff every byte.",
        kind: "live",
        source: ["io", "numpy"],
        body: `<div class="controls">${select(
          "descr",
          "dtype",
          npyDtypes.map((d) => [d, d] as [string, string]),
          "<f8",
        )}${seg(
          "shape",
          "Shape",
          [
            ["8", "(8,)"],
            ["2,4", "(2, 4)"],
            ["2,2,2", "(2, 2, 2)"],
          ],
          "2,4",
        )}${seg(
          "order",
          "Order",
          [
            ["C", "C order"],
            ["F", "Fortran order"],
          ],
          "C",
        )}</div><div class="npy" data-npy data-src="${urls.npy}">${mark(
          shell(
            mark(npyFirst(16).meta, "data-frame", true),
            // The dump has 8 bytes a row on a narrow screen and 16 on a wider one: both are written, and exact.css
            // shows the one for the screen.
            mark(`<div class="per-16">${npyFirst(16).dump}</div><div class="per-8">${npyFirst(8).dump}</div>`, "data-frame", true),
            mark(escape(npyFirst(16).dict), "data-frame", true),
            mark(npyFirst(16).verdict, "data-frame", true),
          ),
          "data-js",
        )}</div>`,
        caption: "fnp-io writes the file in your tab; numpy.save’s bytes beside it.",
        chips: [`${npyDtypes.length} dtypes`, "C and Fortran order", `NumPy ${oracle.captured_with.numpy}`],
        how: `The ${oracle.npy_save.length} combinations here were saved with \`numpy.save\` (NumPy ${oracle.captured_with.numpy}, Linux x86-64) by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}), and the files ship with this page. The array holds the values in the header’s \`descr\` type; a Fortran-ordered array is written column by column, as NumPy writes it.`,
      }),
    }) +
    chapterClose
  );
}
