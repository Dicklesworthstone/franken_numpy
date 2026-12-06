import type { Urls } from "../build";
import { best, perf, wholeJobs } from "../data";
import { docHref } from "../docs";
import { blob } from "../layout";
import { lanesHtml as raceLanes, saidHtml as raceSaid } from "../figures/race";
import { bars } from "../figures/scorecard";
import { speedArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, seg, type Chapter } from "../parts";

/**
 * The three end-to-end jobs of docs/PERF_RELEASE_READINESS_SCORECARD.md: the name the page gives each, its chain of
 * calls, the words that run in the scorecard's workload name, and how to say its data from the smallest and largest
 * size. The ratios and sizes are read from the scorecard (`wholeJobs`); the build stops if a job is not there.
 */
const jobs: [name: string, steps: string[], data: string, low: number, high: number][] = (
  [
    ["Rolling-load saturation", ["convolve", "maximum.accumulate", "ptp"], "rolling-load saturation", (a: string, b: string) => `int64 counts, ${a} to ${b}`],
    ["Dynamic-range audit", ["frexp", "bincount", "ldexp"], "dynamic-range audit", (a: string, b: string) => `float16 samples, ${a} to ${b}`],
    ["Critical-access exposure", ["matmul", "max / argmax", "ptp"], "critical-access exposure", (a: string, b: string) => `int64, ${a} to ${b} accounts`],
  ] as const
).map(([name, steps, key, data]) => {
  const job = wholeJobs.jobs.find((j) => j.workload.includes(key));
  if (!job) throw Error(`docs/PERF_RELEASE_READINESS_SCORECARD.md has no whole job "${key}"`);
  return [name, [...steps], data(job.sizes[0]!, job.sizes.at(-1)!), Math.min(...job.ratios), Math.max(...job.ratios)];
});
const jobRange = `${Math.min(...jobs.map((j) => j[3]))}–${Math.max(...jobs.map((j) => j[4]))}×`;
/** The scorecard's wins: operations at least 10% faster than NumPy's own function. */
const wins = perf.cells.filter((c) => c.speedup >= 1.1);
/** A float64 race as a reader's browser typically runs it, in milliseconds: fnp-ufunc's lane, then the browser's. */
const typicalRace: [number, number, string] = [21.4, 66.2, "float64"];

export const speed: Chapter = {
  id: "speed",
  number: "03",
  label: "Speed",
  short: "Speed",
  colour: "#fbbf24",
  title: `Up to *${Math.round(best.speedup)}× faster*. Same answers.`,
  thesis: "float16, integer matmul, strings and set membership get purpose-built Rust kernels, each timed against NumPy’s own function on the same operands.",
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
      kicker: `Each Rust kernel is timed against NumPy’s own function in the same process, on the same operands, once the two outputs are checked equal. The widest margin is ${Math.round(best.speedup)}×, on \`${best.cell.split(" ")[0]}\`.`,
      more: ["Benchmark method", docHref("benchmark-methodology")],
      body: figure({
        name: "scorecard",
        result: `*${wins.length}* operations beat NumPy · best *${Math.round(best.speedup)}×*`,
        hint: "Hover any bar for both stopwatches.",
        kind: "data",
        source: ["scorecard"],
        body: `<div class="controls">${seg(
          "group",
          "Family",
          [["all", "All"], ...[...new Set(wins.map((c) => c.group))].map((g) => [g, g] as [string, string])],
          "all",
        )}</div><div class="scorecard" data-bars>${mark(bars(wins, "all"), "data-js")}</div>${embed("scorecard", wins)}`,
        caption: "Same process, same operands, outputs checked equal before timing.",
        chips: [`${perf.rounds} interleaved rounds`, "A/A null", `NumPy ${perf.numpy}`, perf.date],
        how: `${perf.rounds} interleaved rounds per cell${fewer}, the order reversed every other round, beside a NumPy-against-NumPy null. Speedup is the inverse of the median per-round ratio of FrankenNumPy’s time to NumPy’s, so it can sit slightly off the quotient of the two times in a bar’s tip. Host ${perf.host} (AMD Threadripper PRO 5975WX, 64 logical CPUs), NumPy ${perf.numpy}, fnp_python built with \`--profile release-perf\`, default thread pools, ${perf.date}. NumPy’s arm is asserted at run time to be NumPy’s own function. Data: [\`artifacts/perf-scorecard-2026-10-08.json\`](${blob("artifacts/perf-scorecard-2026-10-08.json")}), each row with a dated entry in the [measurement log](${blob("docs/NEGATIVE_EVIDENCE.md")}).`,
      }),
    }) +
    section({
      id: "race",
      eyebrow: "In your tab",
      title: "Race it, *right here*.",
      kicker:
        "fnp-ufunc’s sort, compiled to WebAssembly, against your browser’s own sort: a million values each, timed live on your machine.",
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
      kicker: `Real pipelines, each a chain of calls on realistic data, timed end to end against the same chain in NumPy: ${jobRange} faster, with every output matching NumPy’s byte for byte.`,
      more: ["The release scorecard", docHref("performance")],
      body: `<ol class="jobs reveal">${jobs
        .map(
          ([name, steps, data, low, high]) =>
            `<li><p class="micro">${data}</p><b>${name}</b><p class="steps">${steps.map((s) => `<code>${s}</code>`).join('<span aria-hidden="true">→</span>')}</p><p class="range"><span class="num">${low.toFixed(2)}–${high.toFixed(2)}×</span> faster than NumPy</p><span class="job-bar" style="--lo:${(low / 5) * 100}%;--hi:${(high / 5) * 100}%" aria-hidden="true"><i></i></span><span class="scale" aria-hidden="true"><span style="left:20%">NumPy, 1×</span><span style="left:100%">5×</span></span></li>`,
        )
        .join("")}</ol>
<p class="jobs-aside reveal">Release-perf build, four threads, ${wholeJobs.date}. Each job was timed at several sizes against the same chain of calls in NumPy, with a NumPy-against-NumPy null for each.</p>`,
    }) +
    chapterClose
  );
}
