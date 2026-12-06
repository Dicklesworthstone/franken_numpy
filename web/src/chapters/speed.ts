import type { Urls } from "../build";
import { best, perf } from "../data";
import { docHref } from "../docs";
import { lanesHtml as raceLanes, saidHtml as raceSaid } from "../figures/race";
import { bars } from "../figures/scorecard";
import { chapterClose, chapterOpen, embed, figure, mark, section, seg, type Chapter } from "../parts";

/** The three end-to-end jobs of docs/PERF_RELEASE_READINESS_SCORECARD.md, re-run 2026-10-08. */
const jobs: [name: string, steps: string[], data: string, low: number, high: number][] = [
  ["Rolling-load saturation", ["convolve", "maximum.accumulate", "ptp"], "int64 counts, 2.2M to 8.8M", 2.7, 2.98],
  ["Dynamic-range audit", ["frexp", "bincount", "ldexp"], "float16 samples, 2M to 8M", 3.87, 4.5],
  ["Critical-access exposure", ["matmul", "max / argmax", "ptp"], "int64, 4,096 to 16,384 accounts", 3.76, 4.21],
];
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
  title: "Faster *where NumPy has no fast path*.",
  thesis:
    "float16, integers, strings and sets run through NumPy’s generic loops. FrankenNumPy gives them Rust kernels, and times every one against NumPy’s own function with the outputs checked equal.",
  sections: [
    ["scorecard", "The scorecard", `${Math.round(best.speedup)}×`, `faster at best; ${wins.length} operations beat NumPy’s own function`],
    ["race", "In your tab", "1,048,576", "floats sorted twice, live: by fnp-ufunc and by your browser"],
    ["jobs", "Whole jobs", jobRange, `faster on ${jobs.length} end-to-end pipelines, byte for byte`],
  ],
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
      title: `Up to *${Math.round(best.speedup)}× faster*, with the same bytes out.`,
      kicker: `${wins.length} operations where a Rust kernel beats NumPy’s own function, each timed in the same process on the same operands, with the outputs checked equal first.`,
      more: ["Benchmark method", docHref("benchmark-methodology")],
      body: figure({
        name: "scorecard",
        todo: "Pick a family; hover a bar for both timings",
        kind: "data",
        source: ["scorecard"],
        body: `<div class="controls">${seg(
          "group",
          "Family",
          [["all", "All"], ...[...new Set(wins.map((c) => c.group))].map((g) => [g, g] as [string, string])],
          "all",
        )}</div><div class="scorecard" data-bars>${mark(bars(wins, "all"), "data-js")}</div>${embed("scorecard", wins)}`,
        note: `${perf.rounds} interleaved rounds per cell${fewer}, the order reversed every other round, beside a NumPy-against-NumPy null. Speedup is the inverse of the median, over the rounds, of FrankenNumPy’s time divided by NumPy’s, so it can differ a little from the quotient of the two times in a bar’s tip. Host ${perf.host} (AMD Threadripper PRO 5975WX, 64 logical CPUs), NumPy ${perf.numpy}, fnp_python built with \`--profile release-perf\`, default thread pools, ${perf.date}. The incumbent arm was asserted at run time to be NumPy’s own function. Data: \`artifacts/perf-scorecard-2026-10-08.json\`; every row has a matching entry in \`docs/NEGATIVE_EVIDENCE.md\`.`,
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
        todo: "Pick a dtype, or run the race again",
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
        note: "Each lane sorts 1,048,576 standard-normal values and times the sort alone. The engine draws its values with fnp-random; the browser’s lane draws its own. The browser’s lane is `Float64Array.prototype.sort` or `Float16Array.prototype.sort`, native code in your browser’s JavaScript engine.",
      }),
    }) +
    section({
      id: "jobs",
      eyebrow: "Whole jobs",
      title: "Three pipelines, *start to finish*.",
      kicker:
        "Single calls can flatter a library. These jobs chain several calls on realistic data, timed end to end against the same chain in NumPy. Every output matched byte for byte.",
      more: ["The release scorecard", docHref("performance")],
      body: `<ol class="jobs reveal">${jobs
        .map(
          ([name, steps, data, low, high]) =>
            `<li><p class="micro">${data}</p><b>${name}</b><p class="steps">${steps.map((s) => `<code>${s}</code>`).join('<span aria-hidden="true">→</span>')}</p><p class="range"><span class="num">${low.toFixed(2)}–${high.toFixed(2)}×</span> faster than NumPy</p><span class="job-bar" style="--lo:${(low / 5) * 100}%;--hi:${(high / 5) * 100}%" aria-hidden="true"><i></i></span><span class="scale" aria-hidden="true"><span style="left:20%">NumPy, 1×</span><span style="left:100%">5×</span></span></li>`,
        )
        .join("")}</ol>
<p class="jobs-aside reveal">Release-perf build, four threads, ${perf.date}. Each job was timed at several sizes against the same chain of calls in NumPy, with a NumPy-against-NumPy null for each.</p>`,
    }) +
    chapterClose
  );
}
