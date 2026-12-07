import type { Urls } from "../build";
import { checks, count } from "../client/verify";
import { dtypeCount, oracle } from "../data";
import { docHref } from "../docs";
import { blob, escape } from "../layout";
import { answer } from "../answers";
import { FP_FIRST, picLabel, pyHtml, sideHtml } from "../figures/fingerprint";
import { gridHtml, opening as promoteOpening, pickHtml, tallyHtml as promoteTally } from "../figures/promotion";
import { bytesOf, captured, drawn as npyDrawn, FIRST as NPY_FIRST, request as npyRequest, shell } from "../figures/npy";
import { callHtml, drawn, FIRST as RNG_FIRST, request as rngAsk } from "../figures/rng";
import { blocks, figureHtml as verifyHtml } from "../figures/verify";
import { exactArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, select, seg, type Chapter } from "../parts";
import { draws as drawsChecked, fft, fingerprintOracle, fingerprints, kinds as checked, leastDigits, linalg } from "../verified";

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
  permutation: "permutation(n)",
};
/** The methods with a NumPy fingerprint for the first generator, in the order above. */
const methods = Object.keys(DIST_LABELS).filter((d) => `${FP_FIRST.bitgen}/${d}` in fingerprintOracle.hashes);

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

/* ---------- Verify everything: the checks the page carries, as the grid lays them out ---------- */
const checkList = checks({ numpy: oracle.captured_with.numpy, rng: oracle.rng, promotion: oracle.promotion, npy: oracle.npy_save, hostile: oracle.hostile, hist: oracle.hist });
const checkCount = count(checkList);
const checkedSame = Object.values(checked).reduce((n, k) => n + k.same, 0);
/** The crafted .npz archives, which the checks leave out (client/verify.ts). */
const archives = Object.values(oracle.hostile).filter((h) => !h.hex.startsWith("934e554d5059")).length;
/** The fewest digits linear algebra and the FFTs agree to: they stay out of the bit-for-bit grid. */
const digits = Math.min(leastDigits(linalg), leastDigits(fft));

/* ---------- The fingerprint figure's first stream, as this build's engine draws it ---------- */
const fp = fingerprintOracle;
const fpFirst = await answer("fingerprint", { ...FP_FIRST, seed: fp.seed, n: fp.n, thumb: fp.thumb }, 0);
if (!fpFirst.ok) throw Error(`fnp-random did not fingerprint ${FP_FIRST.bitgen}/${FP_FIRST.dist}`);
/** The square the fingerprint lays the draws on (the engine's `side`), and the step between the picture's rows. */
const side: number = fpFirst.thumb.side;
const step = side / fp.thumb;

export const exact: Chapter = {
  id: "exact",
  number: "04",
  label: "Exact",
  short: "Exact",
  colour: "#4ade80",
  title: "Same seed, *same bits*.",
  thesis: "Close is not reproducible. Your browser recomputes every answer below, and every bit matches NumPy’s.",
  sections: [
    ["verify", "All at once", `${grouped(checkedSame)}`, "NumPy answers, bit for bit, in your tab"],
    ["rng", "Fingerprints", `${fingerprints.same} / ${fingerprints.total}`, "million-draw streams with NumPy’s SHA-256"],
    ["npy", ".npy bytes", String(oracle.npy_save.length), "files byte for byte with `numpy.save`"],
  ],
  art: await exactArt(),
};

export function renderExact(urls: Urls) {
  const { rng } = oracle;
  const npyDtypes = [...new Set(oracle.npy_save.map((c) => c.descr))];
  const numpy = oracle.captured_with.numpy;
  return (
    chapterOpen(exact) +
    section({
      id: "verify",
      // Not "every answer on this page": the grid leaves out the fingerprints, the .npz verdicts, linear algebra and
      // the FFTs (the method below names them).
      eyebrow: "All at once",
      title: "NumPy’s answers, *re-derived in your tab*.",
      more: ["Conformance methodology", docHref("conformance-methodology-deep-dive")],
      body: figure({
        name: "verify",
        result: `*${grouped(checkedSame)} / ${grouped(checkCount.total)}* NumPy answers re-derived *bit for bit*`,
        hint: "Point at any cell.",
        kind: "live",
        source: ["random", "dtype", "io", "numpy"],
        body: `${verifyHtml({
          blocks: blocks(checkList),
          totals: checkCount.kinds,
          same: checkedSame,
          total: checkCount.total,
          numpy,
        })}${embed("verify-urls", { rng: urls.rng, npy: urls.npy, hostile: urls.hostile, extra: urls.extra })}`,
        caption: "One cell per NumPy answer.",
        chips: [`${grouped(drawsChecked.total)} draws`, `NumPy ${numpy}`],
        how: `Each cell is one answer NumPy ${numpy} gave on Linux x86-64, recorded by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}) and shipped with this page: the first ${rng.draws} draws of a stream, compared in all 64 bits; \`numpy.result_type\` for a dtype pair; the bytes \`numpy.save\` wrote; a crafted file’s verdict; or a million-draw histogram’s bin counts, mean and standard deviation, bit for bit. FrankenNumPy’s crates, compiled to WebAssembly, re-derive each one in your tab, a batch at a time in a worker. If the console at the top of the page has run them already, the grid shows that run. Left out: von Mises and Laplace draws, whose \`cos\` and \`log\` come from WebAssembly’s math library here; the ${archives} \`.npz\` archives, which NumPy opens without reading a member; and linear algebra and FFTs, which agree with NumPy to ${digits === Infinity ? "every bit" : `${digits} digits or more`} rather than bit for bit (the Live chapter shows them). The header counts this page’s engine’s own run when the page was built.`,
      }),
    }) +
    section({
      id: "rng",
      eyebrow: "Random streams",
      title: "A million draws, *one fingerprint*.",
      more: ["Determinism guarantees", docHref("determinism-guarantees")],
      body: figure({
        name: "fingerprint",
        result: `*${fingerprints.same} / ${fingerprints.total}* million-draw streams hash to *NumPy’s SHA-256*`,
        hint: "Pick any generator and method.",
        kind: "live",
        source: ["random", "numpy"],
        // On a phone the hashes come first, then the picture, then the controls (exact.css); in the markup the
        // controls lead, so the tab order is the same as on a desktop. Nothing inside the closed first-draws
        // disclosure has an id: a link to one would open the disclosure as the page lands, and move what follows.
        body: `<div class="fp" data-fp data-src="${urls.fingerprint}" data-seed="${fp.seed}" data-n="${fp.n}" data-thumb="${fp.thumb}" data-numpy="${escape(numpy)}"><div class="controls fp-ctl">${seg(
          "bitgen",
          "Bit generator",
          rng.bitgens.map((b) => [b, b] as [string, string]),
          FP_FIRST.bitgen,
        )}${select(
          "dist",
          "Method",
          methods.map((d) => [d, DIST_LABELS[d]!] as [string, string]),
          FP_FIRST.dist,
        )}</div><div class="fp-art"><div class="fp-pic"><canvas data-pic width="${fp.thumb}" height="${fp.thumb}" role="img" aria-label="${escape(picLabel(fp.n, side, fpFirst.thumb.size, ` of ${FP_FIRST.dist} from ${FP_FIRST.bitgen}(${fp.seed})`))}"></canvas></div><div class="fp-hist"><canvas data-hist aria-hidden="true"></canvas><span>Histogram of the picture</span></div></div><div class="fp-side" data-side>${mark(
          sideHtml(fpFirst, fp.hashes[`${FP_FIRST.bitgen}/${FP_FIRST.dist}`], numpy),
          "data-frame",
          true,
        )}</div><pre class="code fp-py" data-py>${pyHtml(FP_FIRST.bitgen, FP_FIRST.dist, fp.seed, fp.n)}</pre><p class="sr" data-said aria-live="polite"></p></div><details class="fp-first" data-first12><summary>See the first ${rng.draws} draws, any seed</summary><div class="fp-first-body"><div class="pick seed-pick"><span aria-hidden="true">Seed</span><div class="seed-row" role="group" aria-label="Seed">${rng.seeds
          .map((s) => `<button type="button" class="preset" data-seed="${s}" aria-pressed="${String(s) === RNG_FIRST.seed}">${s}</button>`)
          .join("")}<label class="field seed-field"><span class="sr">Your own seed</span><input data-seed-input inputmode="numeric" placeholder="your seed" spellcheck="false" autocomplete="off"></label></div></div>
<pre class="code call" data-call>${mark(callHtml(RNG_FIRST, rng.draws), "data-js")}</pre><div class="draws" data-draws data-src="${urls.rng}" data-numpy="${numpy}">${mark(
          rngFirst.rows,
          "data-frame",
          true,
        )}</div><p class="draws-tally" data-tally aria-live="polite">${mark(rngFirst.tally, "data-frame", true)}</p></div></details>`,
        caption: "Every pixel is one draw.",
        chips: ["SHA-256", `seed ${fp.seed}`, `NumPy ${numpy}`],
        how: `NumPy’s hashes were recorded on Linux x86-64 with NumPy ${numpy} by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}): \`hashlib.sha256\` of the ${grouped(fp.n)} draws as NumPy stores them, little-endian float64 or int64, for each bit generator and method, seed ${fp.seed}. In your tab, fnp-random draws the same stream and the sha2 crate hashes it. The picture lays the draws out on a ${grouped(side)} × ${grouped(side)} square and shows ${step === 2 ? "every other" : `every ${step}th`} row and column, each draw’s value scaled between the least and the greatest; capture.py redraws it with NumPy, and its SHA-256 is compared too. The header counts the streams this page’s engine matched when the page was built. Von Mises and Laplace sit out: in WebAssembly their \`cos\` and \`log\` come from a different math library. The first ${rng.draws} draws of ${rng.seeds.length} seeds are compared bit for bit in the disclosure; your own seed gets the line of Python that checks it.`,
      }),
    }) +
    section({
      id: "promotion",
      eyebrow: "Type promotion",
      title: `${oracle.promotion.dtypes.length ** 2} dtype pairs, *one answer each*.`,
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
        chips: [`${oracle.promotion.dtypes.length} numeric dtypes`, "symmetric table", `NumPy ${numpy}`],
        how: `The ${oracle.promotion.dtypes.length} numeric dtypes make ${oracle.promotion.dtypes.length ** 2} of the ${dtypeCount ** 2} pairs in fnp-dtype’s full table, which covers ${dtypeCount} dtypes. \`promote\` has no fallback arm, so a new dtype without rules does not compile. The table is symmetric, and \`uint64\` with any signed integer gives \`float64\`: NumPy has no integer type that holds both 2^64 − 1 and negative numbers. NumPy’s answers were recorded with \`numpy.result_type\` by src/oracle/capture.py.`,
      }),
    }) +
    section({
      id: "npy",
      eyebrow: ".npy files",
      title: "The same file, *byte for byte*.",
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
        caption: "Your tab writes the file; NumPy’s bytes beside it.",
        chips: [`${npyDtypes.length} dtypes`, "C and Fortran order", `NumPy ${numpy}`],
        how: `The ${oracle.npy_save.length} combinations here were saved with \`numpy.save\` (NumPy ${numpy}, Linux x86-64) by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}), and the files ship with this page. The array holds the values in the header’s \`descr\` type; a Fortran-ordered array is written column by column, as NumPy writes it.`,
      }),
    }) +
    chapterClose
  );
}
