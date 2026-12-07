import type { Urls } from "../build";
import { best, perf, wholeJobs } from "../data";
import { docHref } from "../docs";
import { blob } from "../layout";
import { lanesHtml as raceLanes, saidHtml as raceSaid } from "../figures/race";
import { bars, familyColours, multiples, saved, top } from "../figures/scorecard";
import { speedArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, seg, type Chapter } from "../parts";

/**
 * The three end-to-end jobs of docs/PERF_RELEASE_READINESS_SCORECARD.md: the name the page gives each, its chain of
 * calls, the words that run in the scorecard's workload name, and its data's dtype and unit. The ratios and sizes are
 * read from the scorecard (`wholeJobs`); the build stops if a job is not there.
 */
const jobs = (
  [
    ["Rolling-load saturation", ["convolve", "maximum.accumulate", "ptp"], "rolling-load saturation", "int64", "counts"],
    ["Dynamic-range audit", ["frexp", "bincount", "ldexp"], "dynamic-range audit", "float16", "samples"],
    ["Critical-access exposure", ["matmul", "max / argmax", "ptp"], "critical-access exposure", "int64", "accounts"],
  ] as const
).map(([name, steps, key, dtype, unit]) => {
  const job = wholeJobs.jobs.find((j) => j.workload.includes(key));
  if (!job) throw Error(`docs/PERF_RELEASE_READINESS_SCORECARD.md has no whole job "${key}"`);
  return { name, steps: [...steps], dtype, unit, sizes: job.sizes, low: Math.min(...job.ratios), high: Math.max(...job.ratios) };
});
/** How many sizes each whole job was timed at, when it is the same for all three. */
const sizesEach = new Set(jobs.map((j) => j.sizes.length)).size === 1 ? jobs[0]!.sizes.length : 0;
const jobRange = `${Math.min(...jobs.map((j) => j.low))}–${Math.max(...jobs.map((j) => j.high))}×`;
/** The scorecard's wins: operations at least 10% faster than NumPy's own function. */
const wins = perf.cells.filter((c) => c.speedup >= 1.1);
/** The bars the scorecard shows big, before "Show all". */
const TOP = 8;
/** Each family's colour, in the order the scorecard lists its families, ties included, so a family's colour never moves. */
const colours = familyColours([...new Set(perf.cells.map((c) => c.group))]);
/** A float64 race as a reader's browser typically runs it, in milliseconds: fnp-ufunc's lane, then the browser's. */
const typicalRace: [number, number, string] = [21.4, 66.2, "float64"];

export const speed: Chapter = {
  id: "speed",
  number: "03",
  label: "Speed",
  short: "Speed",
  colour: "#fbbf24",
  title: `Up to *${Math.round(best.speedup)}× faster*. Same answers.`,
  thesis: "Purpose-built Rust kernels for float16, integer matmul, strings and sets, each timed against NumPy’s own function.",
  sections: [
    ["scorecard", "The scorecard", `${Math.round(best.speedup)}×`, `faster at best; ${wins.length} operations beat NumPy’s own function`],
    ["race", "In your tab", "1,048,576", "floats sorted twice, live: by fnp-ufunc and by your browser"],
    ["jobs", "Whole jobs", jobRange, `faster on ${jobs.length} end-to-end pipelines, byte for byte`],
  ],
  art: speedArt(),
};

export function renderSpeed(urls: Urls) {
  void urls;
  // Cells timed over fewer rounds than the rest, named so the round count above stays true.
  const short = wins.filter((c) => c.rounds !== perf.rounds);
  const fewer = short.length
    ? ` (${short.map((c) => `${c.rounds} for ${c.cell.split(" ")[0]}, whose NumPy arm takes ${(c.numpyUs / 1e6).toFixed(1)} s`).join("; ")})`
    : "";
  return (
    chapterOpen(speed) +
    section({
      id: "scorecard",
      eyebrow: "Measured against NumPy",
      title: `${wins.length} operations, *timed head to head*.`,
      more: ["Benchmark method", docHref("benchmark-methodology")],
      body: figure({
        name: "scorecard",
        result: `*${wins.length}* operations beat NumPy · best *${Math.round(best.speedup)}×*`,
        hint: "Hover any bar for both stopwatches.",
        kind: "data",
        source: ["scorecard"],
        // All of it is written here; the figure's script only adds the tooltips, and "Show all" opens on a click.
        body: `<div class="scorecard sc-big">${top(wins, TOP, colours)}</div>${saved(best)}${multiples(wins, colours)}<details class="sc-all"><summary>Show all ${wins.length}, by family</summary><div class="scorecard">${bars(wins, colours)}</div></details>${embed("scorecard", wins)}`,
        caption: "Same process, same operands, outputs checked equal before timing.",
        chips: [`${perf.rounds} interleaved rounds`, "A/A null", `NumPy ${perf.numpy}`, perf.date],
        how: `${perf.rounds} interleaved rounds per cell${fewer}, the order reversed every other round, beside a NumPy-against-NumPy null. Speedup is the inverse of the median per-round ratio of FrankenNumPy’s time to NumPy’s, so it can sit slightly off the quotient of the two times in a bar’s tip. Host ${perf.host} (AMD Threadripper PRO 5975WX, 64 logical CPUs), NumPy ${perf.numpy}, fnp_python built with \`--profile release-perf\`, default thread pools, ${perf.date}. NumPy’s arm is asserted at run time to be NumPy’s own function. Data: [\`artifacts/perf-scorecard-2026-10-08.json\`](${blob("artifacts/perf-scorecard-2026-10-08.json")}), each row with a dated entry in the [measurement log](${blob("docs/NEGATIVE_EVIDENCE.md")}).`,
      }),
    }) +
    section({
      id: "race",
      eyebrow: "In your tab",
      title: "Race it, *right here*.",
      kicker: "A million values, sorted live on your machine.",
      more: ["Performance", docHref("performance")],
      body: figure({
        name: "race",
        result: `*${grouped(1 << 20)}* floats, sorted twice: Rust in WebAssembly vs *your browser*`,
        hint: "Race your browser.",
        kind: "live",
        source: ["ufunc"],
        body: `<div class="controls">${seg(
          "dtype",
          "dtype",
          [
            ["float64", "float64"],
            ["float16", "float16"],
          ],
          "float64",
        )}<button type="button" class="btn sm" data-run>Run again</button></div><div class="race-lanes" data-lanes>${mark(raceLanes(...typicalRace), "data-frame", true)}</div><p class="race-said" data-said aria-live="polite">${mark(
          raceSaid(...typicalRace),
          "data-frame",
          true,
        )}</p>`,
        caption: `Each lane sorts ${grouped(1 << 20)} standard-normal values; only the sort is timed.`,
        chips: ["fnp-ufunc in WebAssembly", "your browser’s native sort", "timed in your tab"],
        how: `Each lane sorts ${grouped(1 << 20)} standard-normal values and times the sort alone. The engine draws its values with fnp-random; the browser’s lane draws its own. The browser’s lane is \`Float64Array.prototype.sort\` or \`Float16Array.prototype.sort\`, native code in your browser’s JavaScript engine.`,
      }),
    }) +
    section({
      id: "jobs",
      eyebrow: "Whole jobs",
      title: "Three pipelines, *start to finish*.",
      more: ["The release scorecard", docHref("performance")],
      // A diagram of each whole job, its data flowing through its chain of calls to its speedup; nothing in it runs.
      body: figure({
        name: "pipelines",
        result: `*${jobRange}* faster on *${jobs.length}* whole pipelines, every output byte-identical`,
        hint: "Follow the data down each chain.",
        kind: "data",
        body: `<div class="pipes"><p class="pipes-big"><b class="num">${jobRange}</b><span>faster, end to end</span><small>every output byte-identical to NumPy’s</small></p><ol class="pipes-list">${jobs
          .map(
            (j) =>
              `<li><p class="pj-top"><b>${j.name}</b><span class="pj-size">${j.dtype} · ${j.sizes[0]}–${j.sizes.at(-1)} ${j.unit}</span></p><p class="pj-steps"><span class="pj-end" aria-hidden="true"></span>${j.steps
                .map((s) => `<code>${s}</code>`)
                .join('<span class="pj-arrow" aria-hidden="true"></span>')}<span class="pj-arrow" aria-hidden="true"></span><span class="pj-out">${j.low.toFixed(2)}–${j.high.toFixed(2)}×</span></p><span class="pj-scale" aria-hidden="true"><span class="pj-bar" style="--lo:${((j.low - 1) / 4) * 100}%;--hi:${((j.high - 1) / 4) * 100}%"><i></i></span><span class="pj-ticks"><span>1×</span><span>5×</span></span></span></li>`,
          )
          .join("")}</ol></div>`,
        caption: "Each chain timed end to end against the same chain in NumPy.",
        chips: ["release-perf build", `${wholeJobs.threads} threads`, ...(sizesEach ? [`${sizesEach} sizes each`] : []), "NumPy-against-NumPy null", wholeJobs.date],
        how: `From the release scorecard, [\`docs/PERF_RELEASE_READINESS_SCORECARD.md\`](${blob("docs/PERF_RELEASE_READINESS_SCORECARD.md")}), re-measured ${wholeJobs.date}: a release-perf build, each library held to ${wholeJobs.threads} threads, live NumPy in the same run, and a NumPy-against-NumPy and a FrankenNumPy-against-FrankenNumPy null at every size. Each ratio is NumPy’s median time over FrankenNumPy’s; the range is the lowest and highest over the sizes. Every output matched NumPy’s byte for byte.`,
      }),
    }) +
    chapterClose
  );
}
