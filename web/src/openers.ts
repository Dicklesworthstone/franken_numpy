/**
 * Each chapter opener's picture: a small view of the chapter's evidence, drawn when the page is built from the page's
 * own data (data.ts, the NumPy oracle, and verified.ts, which holds what the page's engine answered), so its markup
 * and height are final before any script runs.
 *
 * Three pictures move (Live, Speed and Exact), each as a CSS loop of one small layer's transform (home.css,
 * "Openers"), which plays only while the picture is on screen: figures/_opener.ts sets `.on` on it through `shown`,
 * and a figure module per chapter (figures/opener-*.ts) loads that when the picture comes near, as every figure loads.
 * Each loop's first frame is the picture as it stands, and nothing animates as an entrance when a picture scrolls
 * into view. Without JavaScript, and under reduced motion, every picture stands still. The words a picture shows are
 * in its label for screen readers, which read the picture as one image.
 */
import { Glob } from "bun";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { answer } from "./answers";
import { best, code, crateStats, engine, fuzz, oracle, perf, root, tiers } from "./data";
import { escape } from "./layout";
import { grouped } from "./parts";
import * as verified from "./verified";

/** The picture in its panel: a label for what it shows, where that comes from, the picture, and a line under it. */
function panel(id: string, label: string, source: string, said: string, art: string, cap: string, style = "") {
  return `<figure class="op-vis" data-fig="opener-${id}"><p class="op-head"><span>${escape(label)}</span><span class="op-src">${escape(source)}</span></p><div class="op-art op-${id}" role="img" aria-label="${escape(said)}"${style ? ` style="${style}"` : ""}>${art}</div><figcaption class="op-cap">${cap}</figcaption></figure>`;
}
/** One fact under a picture: a swatch in the colour `k` names (home.css `.op-k`; the chapter's by default), a number and what it counts. */
const fact = (k: string, n: string, what: string) => `<span class="op-k${k ? ` ${k}` : ""}"><b>${escape(n)}</b>${what ? ` ${escape(what)}` : ""}</span>`;

/** A time in microseconds as a person would say it: 1.46 s, 7.47 ms. */
const took = (us: number) => (us >= 1e6 ? `${(us / 1e6).toFixed(2)} s` : us >= 1000 ? `${(us / 1000).toFixed(us >= 1e4 ? 1 : 2)} ms` : `${Math.round(us)} µs`);

/* ---------- 01 Drop-in: every name in numpy.__all__, one square each ---------- */
/**
 * 499 squares in rows of 31, filled row by row: FrankenNumPy's own objects first, then the names that are NumPy's own
 * objects, bound by identity. Both are the import's answers, so both are drawn in NumPy's blues. A row of one kind is
 * one element, `--n` squares drawn as a repeating background (home.css); the row where the kinds meet has a segment of
 * each. So 499 squares cost 19 elements.
 */
export function dropinArt() {
  const names = oracle.surface.length;
  const ours = oracle.surface.filter((s) => tiers[s.name] === "fnp").length;
  const COLS = 31;
  const rows: string[] = [];
  for (let at = 0; at < names; at += COLS) {
    const n = Math.min(COLS, names - at);
    const f = Math.max(0, Math.min(n, ours - at));
    rows.push(f === n || f === 0 ? `<i class="${f ? "f" : "o"}" style="--n:${n}"></i>` : `<i><b class="f" style="--n:${f}"></b><b class="o" style="--n:${n - f}"></b></i>`);
  }
  return panel(
    "dropin",
    "numpy.__all__, name by name",
    `NumPy ${oracle.captured_with.numpy}`,
    `${names} squares, one for each name in numpy.__all__, all answered: ${ours} by FrankenNumPy's own objects and ${names - ours} by NumPy's own objects, bound by identity.`,
    `<div class="dg">${rows.join("")}</div>`,
    `${fact("fnp", String(ours), "fnp_python objects")}${fact("own", String(names - ours), "NumPy objects, by identity")}<span class="op-total"><b>${names}/${names}</b> answer</span>`,
  );
}

/* ---------- 02 Live: the plane under the matrix the linear-algebra figure opens on ---------- */
/**
 * The unit circle, a grid and the two basis vectors, drawn once and bent by the matrix as a CSS transform: a 2 × 2
 * matrix is exactly the linear part of one. In the page's coordinates y points down, so [[a, b], [c, d]] is
 * matrix(a, −c, −b, d, 0, 0). The picture rests bent (its own transform); the loop unbends it and bends it again.
 */
export function liveArt(preset: { name: string; matrix: number[][]; s: string[]; det: string }) {
  const [[a, b], [c, d]] = preset.matrix as [[number, number], [number, number]];
  const f64 = (h: string) => new DataView(Uint8Array.from(h.match(/../g)!, (x) => parseInt(x, 16)).buffer).getFloat64(0);
  const [s1, s2] = preset.s.map(f64) as [number, number];
  const det = f64(preset.det);
  // The view, as wide as the picture's 2:1 box, holds the ellipse's long axis, σ₁, with room to spare.
  const half = Math.max(4.05, s1 * 1.12);
  const vb = `${-half * 2} ${-half} ${half * 4} ${half * 2}`;
  let grid = "";
  for (let i = -12; i <= 12; i++) grid += `M${i} -12V12M-12 ${i}H12`;
  const fmt = (x: number) => Number(x.toFixed(3)).toString();
  const m = `[[${a}, ${b}], [${c}, ${d}]]`;
  return panel(
    "live",
    `The ${preset.name.toLowerCase()} preset, bending the plane`,
    "numpy.linalg",
    `The matrix ${m} applied to the plane: the unit circle becomes an ellipse with semi-axes ${fmt(s1)} and ${fmt(s2)}, the singular values numpy.linalg gives, and areas grow by its determinant, ${fmt(det)}.`,
    // The grid and the dashed unit circle stand still; only the disc and its two basis vectors bend, in a box just
    // around the unit circle (home.css sizes it as 2.4 of the view's units), so the moving layer stays small.
    `<svg class="lv-back" viewBox="${vb}" aria-hidden="true"><path class="lv-grid" d="${grid}"/><path class="lv-axis" d="M-12 0H12M0 -12V12"/><circle class="lv-unit" r="1"/></svg><svg class="lv-plane" viewBox="-1.2 -1.2 2.4 2.4" overflow="visible" aria-hidden="true" style="transform:matrix(${a},${-c},${-b},${d},0,0);--half:${half}"><circle class="lv-disc" r="1"/><path class="lv-e1" d="M0 0H1"/><path class="lv-e2" d="M0 0V-1"/><circle class="lv-t1" cx="1" r=".07"/><circle class="lv-t2" cy="-1" r=".07"/></svg><p class="lv-m">${escape(m)}</p>`,
    `${fact("", `σ₁ ${fmt(s1)}`, "")}${fact("", `σ₂ ${fmt(s2)}`, "")}${fact("", `det ${fmt(det)}`, "")}<span class="op-total">numpy.linalg’s answers</span>`,
  );
}

/* ---------- 03 Speed: the widest margin, on one linear scale, then every win on a log strip ---------- */
/**
 * NumPy's time and FrankenNumPy's for the scorecard's fastest cell, as two bars on one linear scale; NumPy's runs its
 * race again in a loop (home.css) while FrankenNumPy's, 1/201 of it, stands done. Under them, every operation at least
 * 10% faster, on a log scale from 1×, with the fastest called out.
 */
export function speedArt() {
  // "Same result" is the scorecard's own check that both libraries returned equal output for that cell.
  if (!best.equal) throw Error(`The fastest scorecard cell (${best.cell}) does not record equal results`);
  const wins = perf.cells.filter((c) => c.speedup >= 1.1).sort((x, y) => x.speedup - y.speedup);
  const name = best.cell.split(" ")[0]!;
  const ratio = best.fnpUs / best.numpyUs;
  const W = 480;
  const x = (s: number) => 14 + (Math.log(s) / Math.log(best.speedup)) * (W - 28);
  // Every win but the fastest as one path of small circles, staggered over three rows so close ones stay apart.
  const dot = (cx: number, cy: number, r: number) => `M${(cx - r).toFixed(1)} ${cy}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
  const dots = `<path class="sp-dot" d="${wins
    .filter((c) => c !== best)
    .map((c, i) => dot(x(c.speedup), 22 + ((i % 3) - 1) * 7, 3.6))
    .join("")}"/><circle class="sp-best" cx="${x(best.speedup).toFixed(1)}" cy="22" r="6"/>`;
  const decades = [1, 10, 100].filter((t) => t <= best.speedup);
  const ticks = `<path class="sp-tick" d="${decades.map((t) => `M${x(t).toFixed(1)} 36v5`).join("")}"/>${decades.map((t) => `<text x="${x(t).toFixed(1)}" y="54" text-anchor="middle">${t}×</text>`).join("")}`;
  return panel(
    "speed",
    `${name}, ${best.cell.replace(/^\w+ /, "").replace(/ x /, " × ")} values`,
    `perf scorecard, ${perf.date}`,
    `${name}: NumPy ${took(best.numpyUs)}, FrankenNumPy ${took(best.fnpUs)}, ${Math.round(best.speedup)} times faster, on one linear scale. Below, all ${wins.length} operations that beat NumPy, from ${wins[0]!.speedup.toFixed(1)}× to ${Math.round(best.speedup)}×, on a log scale.`,
    `<div class="sp-lanes"><p class="sp-lane np"><span class="sp-who">NumPy</span><span class="sp-track"><i></i></span><b>${took(best.numpyUs)}</b></p><p class="sp-lane fnp"><span class="sp-who">FrankenNumPy</span><span class="sp-track"><i style="--w:${(ratio * 100).toFixed(2)}%"></i></span><b>${took(best.fnpUs)}</b></p></div><p class="sp-x"><b>${Math.round(best.speedup)}×</b> faster, same result</p><svg class="sp-strip" viewBox="0 0 ${W} 60" aria-hidden="true"><path class="sp-axis" d="M14 36H${W - 14}"/>${ticks}${dots}<text class="sp-best-t" x="${x(best.speedup) - 10}" y="10" text-anchor="end">${escape(name)} ${Math.round(best.speedup)}×</text></svg>`,
    `${fact("", String(wins.length), "operations beat NumPy")}<span class="op-total">same operands, outputs checked equal</span>`,
  );
}

/* ---------- 04 Exact: draws from every bit generator, fnp-random's bits beside NumPy's ---------- */
const EXACT_STREAMS: [bitgen: string, dist: string][] = [
  ["PCG64DXSM", "standard_normal"],
  ["PCG64", "random"],
  ["MT19937", "exponential"],
  ["Philox", "gamma"],
  ["SFC64", "beta"],
];
/**
 * The first draws of five streams, one per bit generator, seed 12345: fnp-random's, as this build's engine drew them,
 * beside NumPy's, as the oracle recorded them, a tick where all 64 bits agree. The list runs twice over, so it can
 * scroll forever: half its height is one whole turn.
 */
export async function exactArt() {
  const seed = 12345;
  const streams = await Promise.all(
    EXACT_STREAMS.map(async ([bitgen, dist]) => {
      const theirs = oracle.rng.series[`${bitgen}/${seed}`]?.[dist];
      if (!theirs) throw Error(`The oracle has no ${bitgen}(${seed}).${dist} stream`);
      const r = await answer("rng", { bitgen, seed: String(seed), dist, n: oracle.rng.draws }, 0);
      if (!r.ok) throw Error(`fnp-random did not draw ${bitgen}(${seed}).${dist}`);
      return { bitgen, ours: r.values as string[], theirs };
    }),
  );
  // One line a draw, in columns a monospace font keeps: fnp-random's 16 hex digits, = or ≠, NumPy's, ✓ or ✗, then the
  // generator, which a narrow picture cuts off. The lines are one block of text, coloured by column (home.css).
  const PER = 2;
  const rows: string[] = [];
  let same = 0;
  for (let k = 0; k < PER; k++)
    for (const s of streams) {
      const ok = s.ours[k] === s.theirs[k];
      if (ok) same++;
      rows.push(`${s.ours[k]} ${ok ? "=" : "≠"} ${s.theirs[k]} ${ok ? "✓" : "✗"}  ${s.bitgen}`);
    }
  const list = rows.join("\n");
  return panel(
    "exact",
    `First draws, seed ${seed}, ${streams.length} generators`,
    `NumPy ${oracle.captured_with.numpy}`,
    `The first draws of ${streams.length} random streams, one per bit generator, from seed ${seed}: fnp-random's 64 bits beside NumPy's, the same in ${same} of ${rows.length}. Across the page's checks, ${grouped(verified.draws.same)} of ${grouped(verified.draws.total)} draws are bit-identical.`,
    `<p class="ex-cols"><span>fnp-random</span><span>NumPy ${escape(oracle.captured_with.numpy)}</span></p><div class="ex-win"><pre class="ex-roll" style="--n:${rows.length}">${list}\n${list}</pre></div>`,
    `${fact("ok", `${grouped(verified.draws.same)}/${grouped(verified.draws.total)}`, "draws bit-identical")}<span class="op-total">${oracle.rng.bitgens.length} generators, all 64 bits</span>`,
  );
}

/* ---------- 05 Hardened: every crafted file, refused, with its reason code ---------- */
/** The count of refusals, and each crafted file with fnp-io's reason code, as this build's engine read it. */
export function hardenedArt(labels: [id: string, label: string][]) {
  const crafted = verified.hostile.filter((h) => h.id !== "valid");
  const refused = crafted.filter((h) => h.refused);
  const codes = new Set(refused.map((h) => h.code));
  const label = (id: string) => labels.find(([k]) => k === id)?.[1] ?? id;
  return panel(
    "hardened",
    "Crafted files, read by fnp-io",
    "this page’s engine",
    `${refused.length} of ${crafted.length} crafted files refused by fnp-io, each with a reason code: ${refused.map((h) => `${label(h.id)}, ${h.code}`).join("; ")}.`,
    `<p class="hd-count"><span>${refused.length}<span class="hd-of">/${crafted.length}</span></span><small>refused</small></p><ol class="hd-rows">${crafted
      .map((h) => `<li${h.refused ? "" : ' class="ok"'}><code>${escape(h.refused ? h.code : "loaded")}</code><span>${escape(label(h.id))}</span></li>`)
      .join("")}</ol>`,
    `${fact("no", `${refused.length}/${crafted.length}`, "refused before allocating")}<span class="op-total">${codes.size} reason codes</span>`,
  );
}

/* ---------- 06 Proof: four layers of tests, as a funnel, with their counts ---------- */
/** `#[test]` functions in the files a glob names, from the repository root. */
function tests(pattern: string) {
  let n = 0;
  for (const f of new Glob(pattern).scanSync({ cwd: root })) n += readFileSync(join(root, f), "utf8").match(/^\s*#\[test\]/gm)?.length ?? 0;
  return n;
}
/**
 * The layers the README's conformance methodology names, each counted from the files that hold it: the differential
 * layer as the fnp_python parity shards run against a live NumPy (crates/fnp-python/tests/conformance_*.rs), the
 * metamorphic layer as each crate's tests/metamorphic_*.rs, the adversarial layer as its fuzz targets (data.ts), and
 * the witness layer as each crate's tests/golden_*.rs, the pinned outputs. Then the CI gates.
 */
export function proofArt(gates: number) {
  const layers: [name: string, n: number, unit: string][] = [
    ["Differential", tests("crates/fnp-python/tests/conformance_*.rs"), "tests against live NumPy"],
    ["Metamorphic", tests("crates/*/tests/metamorphic_*.rs"), "identity tests"],
    ["Adversarial", fuzz.targets, "fuzz targets"],
    ["Witness", tests("crates/*/tests/golden_*.rs"), "pinned outputs"],
  ];
  if (layers.some(([, n]) => !n)) throw Error("A conformance layer counted no tests: its files have moved");
  return panel(
    "proof",
    "A bug has to pass all four",
    "crates/*/tests",
    `Four layers of tests, as a funnel: ${layers.map(([name, n, unit]) => `${name}, ${grouped(n)} ${unit}`).join("; ")}. Then ${gates} CI gates before a release.`,
    `<ol class="pf-funnel">${layers.map(([name, n, unit], i) => `<li style="--i:${i}"><b>${name}</b><span><em>${grouped(n)}</em> ${unit}</span></li>`).join("")}</ol><p class="pf-gates" style="--i:4"><b>${gates}</b> CI gates <span aria-hidden="true">→</span> release</p>`,
    `${fact("", grouped(code.tests), "#[test] functions in all")}<span class="op-total">${fuzz.targets} fuzz targets</span>`,
  );
}

/* ---------- 07 Rust: the workspace, each crate on the crates it depends on ---------- */
/** The crates in layers, the bottom row first: each crate depends only on crates in the rows below it. */
const LAYERS = [
  ["fnp-dtype", "fnp-ndarray", "fnp-random-core", "fnp-runtime"],
  ["fnp-iter", "fnp-io", "fnp-linalg", "fnp-random"],
  ["fnp-ufunc"],
  ["fnp-conformance", "fnp-python"],
];
export function rustArt() {
  const placed = LAYERS.flat();
  const missing = crateStats.map((c) => c.name).filter((n) => !placed.includes(n));
  if (missing.length) throw Error(`The opener's crate stack has no row for ${missing.join(", ")}`);
  // Each crate sits above every crate it depends on.
  const row = (n: string) => LAYERS.findIndex((r) => r.includes(n));
  for (const c of crateStats) for (const d of c.deps) if (row(d) >= row(c.name)) throw Error(`${c.name} depends on ${d}, which the opener draws beside or above it`);
  const k = (n: number) => (n >= 1000 ? `${Math.round(n / 1000)}k` : String(n));
  // A crate without #![forbid(unsafe_code)] (the PyO3 edge) is an "edge" brick; one compiled into this page is "here".
  const rows = LAYERS.map(
    (r) =>
      `<div class="rs-row">${r
        .map((name) => {
          const c = crateStats.find((x) => x.name === name)!;
          const cls = ["rs-c", c.forbidsUnsafe ? "" : "edge", engine.crates.includes(name) ? "here" : ""].filter(Boolean).join(" ");
          return `<span class="${cls}" data-k="${k(c.lines)}">${name.replace(/^fnp-/, "")}</span>`;
        })
        .join("")}</div>`,
  )
    .reverse()
    .join("");
  return panel(
    "rust",
    "The workspace, each crate on what it uses",
    "crates/",
    `The ${code.crates} crates in four layers, each above the crates it depends on: ${LAYERS.flat().join(", ")}. ${code.safeCrates} forbid unsafe code; ${engine.crates.length} are compiled into this page.`,
    `<div class="rs-stack">${rows}</div>`,
    `${fact("", `${Math.round(code.lines / 1000)}k`, "lines of Rust")}${fact("ok", `${code.safeCrates}/${code.crates}`, "forbid unsafe")}${fact("here", String(engine.crates.length), "run in this page")}`,
  );
}
