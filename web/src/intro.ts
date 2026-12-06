/**
 * The two sections between the hero and the first chapter: what FrankenNumPy is, as a strip of four steps and six
 * cards drawn from the same data the chapters use, and the jobs it changes, each told as how it goes today and how
 * it goes with FrankenNumPy.
 */
import { dropin } from "./chapters/dropin";
import { exact } from "./chapters/exact";
import { hardened } from "./chapters/hardened";
import { live } from "./chapters/live";
import { rust } from "./chapters/rust";
import { speed } from "./chapters/speed";
import { best, code, crateStats, divergences, dropin as suite, oracle, perf, tiers } from "./data";
import { escape } from "./layout";
import { copy, grouped, icon, title } from "./parts";

/* ---------- Numbers the cards and jobs quote ---------- */
const cell = (name: string) => {
  const c = perf.cells.find((x) => x.cell === name);
  if (!c) throw Error(`The perf scorecard has no cell "${name}"`);
  return c;
};
const times = (v: number) => `${Math.round(v)}×`;
/** A time in microseconds, as a person would say it. */
const took = (us: number) =>
  us >= 1e6 ? `${(us / 1e6).toFixed(2)} s` : us >= 1000 ? `${(us / 1000).toFixed(us >= 1e4 ? 1 : 2)} ms` : `${Math.round(us)} µs`;

const fp16 = cell("matmul f16 256x256");
const i64 = cell("matmul int64 256x256");
const isin = cell("isin f64 16M x 65,536");
const translate = cell("strings.translate U16 x 65,536");
const owned = Object.values(tiers).filter((t) => t === "fnp").length;
const passRate = ((suite.swapPass / suite.numpyPass) * 100).toFixed(1);
const overflow = oracle.hostile.size_overflow;
const overflowAsk = overflow?.numpy.message?.match(/allocate ([\d.]+ \w+)/)?.[1] ?? "96.0 GiB";
const overflowBytes = (overflow?.hex.length ?? 288) / 2;
/** The divergence ledger's rows by kind: hardened-mode guards, the other deliberate rows (rounding), and NumPy bugs fixed. */
const hardenedOnly = divergences.filter((d) => d.id.startsWith("DIV-HARDENED-")).length;
const deliberate = divergences.filter((d) => d.disposition === "intentional").length;

/* ---------- The method, as a strip of four steps ---------- */
const STEP_ICONS = {
  read: '<path d="M4 5.5A1.5 1.5 0 0 1 5.5 4H11v15H5.5A1.5 1.5 0 0 1 4 17.5z"/><path d="M20 5.5A1.5 1.5 0 0 0 18.5 4H13v15h5.5a1.5 1.5 0 0 0 1.5-1.5z"/><path d="M7 8h1.5M7 11h1.5M15.5 8H17M15.5 11H17"/>',
  write: '<path d="M12 3 4 6v5.5c0 4.6 3.3 8.4 8 9.5 4.7-1.1 8-4.9 8-9.5V6z"/><path d="m8.8 12 2.2 2.2 4.4-4.4"/>',
  compare: '<path d="M4 8h11m0 0-3-3m3 3-3 3"/><path d="M20 16H9m0 0 3-3m-3 3 3 3"/>',
  ledger: '<rect x="4.5" y="3.5" width="15" height="17" rx="2"/><path d="M8 8h8M8 12h8M8 16h5"/>',
};
/** Each step in four words at most, a fact behind it for its tooltip, and the part of the page that shows it. */
const steps: [keyof typeof STEP_ICONS, string, string, string][] = [
  ["read", "Read NumPy’s behavior", "NumPy’s behavior is the specification; nothing is translated line by line.", "#surface"],
  ["write", "Rebuild in safe Rust", `${code.safeCrates} of ${code.crates} crates forbid unsafe code.`, "#unsafe"],
  ["compare", "Check every answer", "The same inputs go through both libraries, compared bit for bit.", "#layers"],
  [
    "ledger",
    "Improve on the record",
    `${hardenedOnly} safety guards, ${deliberate - hardenedOnly} reproducible-rounding rules and ${divergences.length - deliberate} NumPy bugs fixed, each a ledger row CI checks.`,
    "#ledger",
  ],
];
const strip = `<ol class="strip reveal">${steps
  .map(
    ([k, name, fact, href]) =>
      `<li><a href="${href}" title="${escape(fact)}"><span class="m-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${STEP_ICONS[k]}</svg></span><b>${name}</b></a></li>`,
  )
  .join("")}</ol>`;

/* ---------- Six cards, one per part of the page that proves it, each with a picture of its own evidence ---------- */
/** A card's picture. The card's own text says what it shows, so the picture is hidden from screen readers. */
const SVG = (body: string, says: string) =>
  `<svg viewBox="0 0 400 200" aria-hidden="true" preserveAspectRatio="xMidYMid meet"><desc>${escape(says)}</desc>${body}</svg>`;
const t = (x: number, y: number, s: string, cls = "", anchor = "start") =>
  `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${escape(s)}</text>`;

/**
 * Every name in numpy.__all__ as one square: who answers it, fnp_python's objects first. Each run of squares of one
 * kind in a row is one rectangle filled with a pattern of squares, so 499 squares are a handful of elements.
 */
function surfaceArt() {
  const names = oracle.surface.length;
  const cols = 40;
  const pitch = 9.25;
  const left = (400 - cols * pitch + 2) / 2;
  const top = 100 - (Math.ceil(names / cols) * pitch) / 2 - 10;
  const runs = { fnp: "", numpy: "" };
  const run = (kind: "fnp" | "numpy", row: number, from: number, to: number) => {
    if (to > from) runs[kind] += `<rect x="${(left + from * pitch).toFixed(2)}" y="${(top + row * pitch).toFixed(2)}" width="${((to - from) * pitch).toFixed(2)}" height="${pitch}" fill="url(#sq-${kind})"/>`;
  };
  for (let row = 0; row * cols < names; row++) {
    const end = Math.min(cols, names - row * cols);
    const split = Math.max(0, Math.min(end, owned - row * cols));
    run("fnp", row, 0, split);
    run("numpy", row, split, end);
  }
  const pattern = (kind: string, cls: string) =>
    `<pattern id="sq-${kind}" width="${pitch}" height="${pitch}" patternUnits="userSpaceOnUse" x="${left}" y="${top.toFixed(2)}"><rect width="7" height="7" class="${cls}"/></pattern>`;
  // Both kinds of answer are the import's own: fnp_python's objects in one of NumPy's blues, NumPy's objects, bound by
  // identity, in the other.
  return SVG(
    `${pattern("fnp", "a-accent")}${pattern("numpy", "a-own")}${runs.fnp}${runs.numpy}${t(left, 184, `${owned} fnp_python objects`, "a-cap a-accent-t")}${t(400 - left, 184, `${names - owned} NumPy’s, by identity`, "a-cap a-own-t", "end")}`,
    `${oracle.surface.length} squares, one per name in numpy.__all__, all answered: ${owned} by fnp_python's objects, ${oracle.surface.length - owned} by NumPy's own objects, bound by identity.`,
  );
}

/** The six largest speedups on a log scale from NumPy's speed. */
function speedArt() {
  const top = [...perf.cells].sort((a, b) => b.speedup - a.speedup).slice(0, 6);
  const x0 = 168;
  const x1 = 352;
  const at = (v: number) => x0 + (Math.log(v) / Math.log(best.speedup)) * (x1 - x0);
  const short = (s: string) => s.replace(/ x [\d,]+$/, "").replace(/ 2\^\d+$/, "").replace(/(\d)x(\d)/, "$1×$2").replace(/ 16M$/, "").replace("strings.", "");
  const rows = top
    .map((c, i) => {
      const y = 24 + i * 27;
      return `${t(x0 - 10, y + 9, short(c.cell), "a-cap a-soft", "end")}<rect x="${x0}" y="${y}" width="${(at(c.speedup) - x0).toFixed(1)}" height="12" rx="3" class="a-bar"/>${t(at(c.speedup) + 6, y + 10, times(c.speedup), "a-val")}`;
    })
    .join("");
  return SVG(
    `<line x1="${x0}" y1="16" x2="${x0}" y2="182" class="a-axis"/>${t(x0, 196, "NumPy, 1×", "a-cap", "middle")}${rows}`,
    `Bars for the six largest measured speedups, from ${times(top[5]!.speedup)} to ${times(top[0]!.speedup)}.`,
  );
}

/** The first draws of one stream, FrankenNumPy's bits beside NumPy's. */
function bitsArt() {
  const draws = (oracle.rng.series["PCG64DXSM/12345"]?.standard_normal ?? []).slice(0, 5);
  const rows = draws
    .map((h, i) => {
      const y = 46 + i * 28;
      return `${t(18, y, h, "a-hex")}${t(200, y, "=", "a-cap", "middle")}${t(222, y, h, "a-hex a-dim-t")}<path d="M372 ${y - 5}l4 4 7-8" class="a-tick"/>`;
    })
    .join("");
  return SVG(
    `${t(18, 20, "FrankenNumPy", "a-cap a-ok-t")}${t(222, 20, `NumPy ${oracle.captured_with.numpy}`, "a-cap")}${rows}`,
    "Five 64-bit draws from the PCG64DXSM stream with seed 12345, identical in FrankenNumPy and NumPy.",
  );
}

/** The header-bomb file's first bytes, with its length field marked. */
function refusalArt() {
  const hex = oracle.hostile.header_bomb?.hex ?? "";
  const bytes = hex.match(/../g) ?? [];
  // A row of the dump is one line of text: each run of bytes of one kind is a tspan, and every digit is placed by its
  // own x, two to a byte, so the bytes keep their columns in any font.
  const kind = (i: number) => (i >= 8 && i < 12 ? "a-hex a-hot-t" : i < 8 ? "a-hex a-magic-t" : "a-hex a-dim-t");
  const row = (r: number, y: number) => {
    let hot = "";
    const runs: [cls: string, xs: string[], text: string][] = [];
    for (let c = 0; c < 16; c++) {
      const i = r * 16 + c;
      const b = bytes[i];
      if (!b) continue;
      const x = 58 + c * 21 + (c >= 8 ? 6 : 0);
      if (i === 8) hot = `<rect x="${x - 2}" y="${y - 12}" width="${3 * 21 + 19}" height="16" rx="3" class="a-hot"/>`;
      const last = runs.at(-1);
      const run = last && last[0] === kind(i) ? last : (runs.push([kind(i), [], ""]), runs.at(-1)!);
      run[1].push(String(x), (x + 6.6).toFixed(1));
      run[2] += b;
    }
    return `${hot}<text y="${y}"><tspan x="14" class="a-cap">${(r * 16).toString(16).padStart(4, "0")}</tspan>${runs.map(([cls, xs, text]) => `<tspan class="${cls}" x="${xs.join(" ")}">${text}</tspan>`).join("")}</text>`;
  };
  // The length field is bytes 8 to 11 of the first row; its note sits right under it, before the next row.
  const said = Number(BigInt(`0x${(bytes.slice(8, 12).reverse().join("") || "0")}`));
  return SVG(
    `${row(0, 34)}<path d="M228 42 v6 h79 v-6" class="a-lead"/>${t(267, 62, `= ${grouped(said)} bytes`, "a-cap a-hot-t2", "middle")}${row(1, 88)}${row(2, 110)}<rect x="64" y="142" width="272" height="28" rx="14" class="a-pill"/><path d="M82 151l10 10m0-10-10 10" class="a-x"/>${t(101, 160, "fnp-io refuses before it reads", "a-cap a-pill-t")}${t(200, 190, `NumPy tries to read ${grouped(said)} bytes`, "a-cap", "middle")}`,
    "The first bytes of a crafted .npy file whose header-length field claims 200,000,000 bytes; fnp-io refuses it.",
  );
}

/** The crate map: each crate below the ones that use it. */
function cratesArt() {
  const rows = [["fnp-python", "fnp-conformance"], ["fnp-ufunc"], ["fnp-iter", "fnp-io", "fnp-linalg", "fnp-random"], ["fnp-dtype", "fnp-ndarray", "fnp-random-core", "fnp-runtime"]];
  const pos = new Map<string, [number, number]>();
  rows.forEach((row, r) =>
    row.forEach((n, i) => {
      const w = 400 / row.length;
      pos.set(n, [w * i + w / 2, 26 + r * 50]);
    }),
  );
  let edges = "";
  for (const c of crateStats)
    for (const d of c.deps) {
      const a = pos.get(c.name);
      const b = pos.get(d);
      if (!a || !b) continue;
      const m = (a[1] + b[1]) / 2;
      edges += `M${a[0].toFixed(1)} ${a[1] + 10}C${a[0].toFixed(1)} ${m} ${b[0].toFixed(1)} ${m} ${b[0].toFixed(1)} ${b[1] - 10}`;
    }
  // Every edge in one path.
  edges = `<path d="${edges}" class="a-edge"/>`;
  let nodes = "";
  for (const [n, [x, y]] of pos) {
    const label = n.replace(/^fnp-/, "");
    const w = label.length * 6.6 + 18;
    nodes += `<rect x="${(x - w / 2).toFixed(1)}" y="${y - 10}" width="${w.toFixed(1)}" height="20" rx="6" class="a-crate${n === "fnp-python" ? " a-boundary" : ""}"/>${t(x, y + 4, label, "a-cap a-crate-t", "middle")}`;
  }
  return SVG(edges + nodes, `The ${code.crates} crates in four layers, with lines from each crate to the crates it depends on.`);
}

/** The live chapter: a preset matrix bending the plane, beside the spectrum of a preset signal. */
function liveArt() {
  const shear = oracle.linalg.find((p) => p.name === "Shear")?.matrix ?? [[1, 1.2], [0, 1]];
  const [[a, b], [c, d]] = shear as [[number, number], [number, number]];
  const ox = 104;
  const oy = 98;
  const k = 30;
  const P = (x: number, y: number) => `${(ox + (a * x + b * y) * k).toFixed(1)} ${(oy - (c * x + d * y) * k).toFixed(1)}`;
  let grid = "";
  for (let i = -4; i <= 4; i++) grid += `M${P(i, -3)} L${P(i, 3)} M${P(-4, i)} L${P(4, i)} `;
  let circle = "";
  let image = "";
  for (let s = 0; s <= 64; s++) {
    const t = (s / 64) * 2 * Math.PI;
    circle += `${s ? "L" : "M"}${(ox + Math.cos(t) * k).toFixed(1)} ${(oy - Math.sin(t) * k).toFixed(1)} `;
    image += `${s ? "L" : "M"}${P(Math.cos(t), Math.sin(t))} `;
  }
  // The spectrum: |rfft| of the "Two tones" preset, from NumPy's captured bits.
  const tones = oracle.fft.find((f) => f.name === "Two tones") ?? oracle.fft[0];
  const f64 = (h: string) => {
    const v = new DataView(new ArrayBuffer(8));
    v.setBigUint64(0, BigInt(`0x${h}`));
    return v.getFloat64(0);
  };
  const mags = (tones?.re ?? []).map((r, i) => Math.hypot(f64(r), f64(tones!.im[i]!))).slice(0, 60);
  const top = Math.max(...mags, 1);
  const bars = mags.map((m, i) => `M${(224 + i * 2.75).toFixed(2)} 168 v${(-(m / top) * 126).toFixed(1)}`).join("");
  // The bent grid stays in the left half; the spectrum has the right.
  return SVG(
    `<clipPath id="bento-plane"><rect width="204" height="200"/></clipPath><g clip-path="url(#bento-plane)"><path d="${grid}" class="a-lgrid"/><path d="${circle}" class="a-circle"/><path d="${image}" class="a-ellipse"/>
<path d="M${ox} ${oy} L${P(1, 0)}" class="a-vec"/><path d="M${ox} ${oy} L${P(0, 1)}" class="a-vec b"/><circle cx="${P(1, 0).split(" ")[0]}" cy="${P(1, 0).split(" ")[1]}" r="4.5" class="a-tip"/><circle cx="${P(0, 1).split(" ")[0]}" cy="${P(0, 1).split(" ")[1]}" r="4.5" class="a-tip b"/></g>
${t(16, 22, `[[${a}, ${b}], [${c}, ${d}]]`, "a-cap a-live-t")}
<path d="M210 24V176" class="a-axis2"/><path d="${bars}" class="a-spec"/><line x1="220" y1="168" x2="390" y2="168" class="a-axis2"/>${t(222, 186, "|rfft|, two tones", "a-cap")}`,
    "A sheared grid with the unit circle mapped to an ellipse, beside the spectrum of a two-tone signal.",
  );
}

const cards: [cls: string, href: string, eyebrow: string, name: string, text: string, tags: string[], art: () => string][] = [
  [
    "c-dropin",
    "#dropin",
    `${dropin.number} · ${dropin.label}`,
    `Every name in numpy.__all__`,
    `Change one import: all ${oracle.surface.length} names answer, and ${passRate}% of NumPy’s tests pass.`,
    ["fnp_python", `${grouped(suite.swapPass)} / ${grouped(suite.numpyPass)} tests`],
    surfaceArt,
  ],
  [
    "c-live",
    "#live",
    `${live.number} · ${live.label}`,
    "Linear algebra, FFTs and a million draws, in this tab",
    "The real crates, compiled to WebAssembly, on inputs you choose.",
    ["fnp-linalg", "fnp-ufunc", "fnp-random"],
    liveArt,
  ],
  [
    "c-speed",
    "#speed",
    `${speed.number} · ${speed.label}`,
    `Up to ${times(best.speedup)} faster, same answers`,
    "float16, integer matmul, strings and sets run purpose-built Rust kernels.",
    ["fnp-ufunc", "fnp-linalg"],
    speedArt,
  ],
  [
    "c-exact",
    "#exact",
    `${exact.number} · ${exact.label}`,
    "Same seed, same bits",
    `Random streams, ${oracle.promotion.dtypes.length ** 2} promotion pairs and numpy.save’s bytes all match NumPy exactly.`,
    ["fnp-random", "fnp-dtype", "fnp-io"],
    bitsArt,
  ],
  [
    "c-hardened",
    "#hardened",
    `${hardened.number} · ${hardened.label}`,
    "Hostile files get a named refusal",
    "fnp-io checks every size before it allocates, and names its reason.",
    ["fnp-io", "fnp-runtime"],
    refusalArt,
  ],
  [
    "c-rust",
    "#rust",
    `${rust.number} · ${rust.label}`,
    `${code.crates} crates on crates.io`,
    "NumPy’s rules from pure Rust: no Python, no C.",
    ["cargo add fnp-random"],
    cratesArt,
  ],
];
/** A card's line is a glance, not a paragraph. */
for (const c of cards) if (c[4].split(/\s+/).length > 15) throw Error(`The "${c[3]}" card's line has more than 15 words`);

const bento = `<ul class="bento">${cards
  .map(
    ([cls, href, eyebrow, name, text, tags, art]) =>
      `<li class="reveal ${cls}"><a href="${href}"><div class="bento-art">${art()}</div><div class="bento-copy"><p class="micro">${escape(eyebrow)}</p><h3>${escape(name)}</h3><p>${escape(text)}</p><p class="tags">${tags
        .map((x) => `<span class="tag">${escape(x)}</span>`)
        .join("")}<span class="go">${icon("right")}</span></p></div></a></li>`,
  )
  .join("")}</ul>`;

/* ---------- The jobs ---------- */
interface Job {
  name: string;
  href: string;
  today: string;
  after: string;
  big: string;
  small: string;
  /** A picture of the difference: two timings, or the lines that show it. */
  show: string;
}

/** NumPy's time and FrankenNumPy's, as two bars on one linear scale. */
const race = (numpyUs: number, fnpUs: number) =>
  `<div class="race" role="img" aria-label="NumPy ${took(numpyUs)}, FrankenNumPy ${took(fnpUs)}"><div class="lane"><span>NumPy</span><i style="--w:100%"></i><b class="num">${took(numpyUs)}</b></div><div class="lane fnp"><span>FrankenNumPy</span><i style="--w:${Math.max(0.6, (fnpUs / numpyUs) * 100).toFixed(2)}%"></i><b class="num">${took(fnpUs)}</b></div></div>`;
/** Lines of a session, escaped; a leading `# ` or `// ` line is a comment. */
const lines = (label: string, ...rows: string[]) =>
  `<pre class="code job-code" tabindex="0" aria-label="${escape(label)}">${rows
    .map((r) => (/^(#|\/\/) /.test(r) ? `<span class="c">${escape(r)}</span>` : r.startsWith("! ") ? `<span class="bad">${escape(r.slice(2))}</span>` : r.startsWith("= ") ? `<span class="good">${escape(r.slice(2))}</span>` : escape(r)))
    .join("\n")}</pre>`;
/** The value a float64 draw's bits hold, as Python prints it. */
const drawn = (hex: string) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setBigUint64(0, BigInt(`0x${hex}`));
  return String(v.getFloat64(0));
};
const firstDraws = (oracle.rng.series["PCG64DXSM/12345"]?.standard_normal ?? []).slice(0, 3).map(drawn);
const ledgerBar = [
  ["Safety guards", hardenedOnly, "h"],
  ["Reproducible rounding", deliberate - hardenedOnly, "r"],
  ["NumPy bugs, fixed", divergences.length - deliberate, "u"],
] as const;
const jobs: Job[] = [
  {
    name: "Try it without porting anything",
    href: "#suite",
    today: "Moving to another array library means rewriting code against a new API, then learning its quirks in production.",
    after: `Change one import. All ${oracle.surface.length} names in \`numpy.__all__\` answer, and ${grouped(suite.swapPass)} of the ${grouped(suite.numpyPass)} NumPy tests that pass on NumPy pass with the swap made.`,
    big: `${passRate}%`,
    small: "of NumPy’s own tests pass with the swap",
    show: `${lines("The one-line change", "! - import numpy as np", "= + import fnp_python as np")}<div class="meter" role="img" aria-label="${grouped(suite.swapPass)} of ${grouped(suite.numpyPass)} tests pass"><i style="--w:${passRate}%"></i></div><p class="meter-cap"><b class="num">${grouped(suite.swapPass)}</b> of ${grouped(suite.numpyPass)} NumPy tests, across ${suite.modules} test modules</p>`,
  },
  {
    name: "Run float16 math at full speed",
    href: "#scorecard",
    today: `NumPy has no BLAS for float16, so \`np.matmul\` on two 256 × 256 float16 matrices runs a generic loop: ${took(fp16.numpyUs)}.`,
    after: `fnp_python’s Rust kernel takes ${took(fp16.fnpUs)} and returns the same bytes.`,
    big: times(fp16.speedup),
    small: "float16 matmul, 256 × 256",
    show: race(fp16.numpyUs, fp16.fnpUs),
  },
  {
    name: "Multiply integer matrices",
    href: "#scorecard",
    today: `BLAS has no integer routines. An int64 256 × 256 \`np.matmul\` takes ${took(i64.numpyUs)} in NumPy.`,
    after: `A Rust integer kernel takes ${took(i64.fnpUs)}, with exact integer results.`,
    big: times(i64.speedup),
    small: "int64 matmul, 256 × 256",
    show: race(i64.numpyUs, i64.fnpUs),
  },
  {
    name: "Test membership in big arrays",
    href: "#scorecard",
    today: `\`np.isin\` on 16 million float64 values against 65,536 takes ${took(isin.numpyUs)}.`,
    after: `fnp_python returns the same boolean mask in ${took(isin.fnpUs)}.`,
    big: times(isin.speedup),
    small: "isin, 16M against 65,536",
    show: race(isin.numpyUs, isin.fnpUs),
  },
  {
    name: "Transform strings in bulk",
    href: "#scorecard",
    today: `\`np.strings.translate\` over 65,536 strings of 16 characters takes ${took(translate.numpyUs)}.`,
    after: `The Rust kernel takes ${took(translate.fnpUs)}, character for character the same.`,
    big: times(translate.speedup),
    small: "strings.translate",
    show: race(translate.numpyUs, translate.fnpUs),
  },
  {
    name: "Reproduce a random stream anywhere",
    href: "#rng",
    today: "A seeded NumPy stream can only be drawn again by NumPy. A Rust service, or a second implementation, draws other numbers.",
    after: `fnp-random draws NumPy’s streams bit for bit for all ${oracle.rng.bitgens.length} bit generators, from Python or from pure Rust.`,
    big: "64 / 64",
    small: "bits per draw, compared",
    show: lines(
      "The same stream from Python and from Rust",
      "# Python, with NumPy or fnp_python",
      "np.random.Generator(np.random.PCG64DXSM(12345)).standard_normal(3)",
      "// Rust, with fnp-random and no Python",
      "Generator::from_pcg64_dxsm(12345)?.standard_normal(3)",
      `= ${firstDraws.join(", ")}`,
    ),
  },
  {
    name: "Open .npy files you didn’t write",
    href: "#hostile",
    today: `\`np.load\` takes the header at its word. A crafted ${overflowBytes}-byte file asked NumPy for ${overflowAsk}.`,
    after: "fnp-io checks the header length, rank, element count and payload size before it allocates, and refuses with a named reason. Hardened mode puts the same checks in front of `np.load`. Try it with a file of your own: it is read in this tab and never uploaded.",
    big: overflowAsk,
    small: `asked for by a ${overflowBytes}-byte file`,
    show: lines(
      "The same crafted file, read by each library",
      "# NumPy",
      ">>> numpy.load(f, allow_pickle=False)",
      `! ${overflow?.numpy.exception ?? "MemoryError"}: ${overflow?.numpy.message ?? ""}`,
      "// fnp-io",
      "fnp_io::load_auto(&bytes)",
      "= Err(HeaderSchemaInvalid(\"shape element-count overflowed\"))",
    ),
  },
  {
    name: "Cap memory in a long-running service",
    href: "#modes",
    today: "`np.zeros(10**10)` asks the OS for 80 GB. Under Linux overcommit that usually succeeds, and the process dies later, when the pages are touched.",
    after: "In hardened mode the call raises MemoryError at once, naming the cap and the variable that sets it, `FNP_HARDENED_MAX_ARRAY_BYTES`.",
    big: "4 GiB",
    small: "default admission cap",
    show: lines(
      "The same call in hardened mode",
      ">>> import fnp_python as np",
      '>>> np.set_runtime_mode("hardened")',
      ">>> np.zeros(10**10)",
      "! MemoryError: zeros: requested array of 80000000000 bytes exceeds the hardened admission cap of 4294967296 bytes (FNP_HARDENED_MAX_ARRAY_BYTES)",
    ),
  },
  {
    name: "Use NumPy’s rules from Rust",
    href: "#code",
    today: "Rust array crates pick their own broadcasting and promotion rules, so matching NumPy means re-deriving its tables by hand.",
    after: `\`broadcast_shape\`, \`promote\` and \`fnp_io::save\` give NumPy’s shapes, its ${oracle.promotion.dtypes.length ** 2}-pair promotion table and numpy.save’s bytes, with no Python.`,
    big: `${oracle.promotion.dtypes.length ** 2} / ${oracle.promotion.dtypes.length ** 2}`,
    small: "promotion pairs match",
    show: lines(
      "NumPy's rules as Rust functions",
      "// fnp-ndarray and fnp-dtype, no Python",
      "assert_eq!(broadcast_shape(&[3, 1, 5], &[4, 5])?, vec![3, 4, 5]);",
      "assert_eq!(promote(DType::U64, DType::I8), DType::F64);",
    ),
  },
  {
    name: "Get NumPy’s answers, minus its bugs",
    href: "#ledger",
    today: "A compatible library either copies the original’s bugs or drifts from it in ways you find out about later.",
    after: `Every deliberate change from NumPy’s behavior is a ledger row that CI checks: ${hardenedOnly} safety guards, ${deliberate - hardenedOnly} rules that give the same bytes on every machine, and ${divergences.length - deliberate} NumPy bugs fixed.`,
    big: String(divergences.length - deliberate),
    small: "NumPy bugs fixed, on the record",
    show: `<div class="ledger-bar" role="img" aria-label="${ledgerBar.map(([l, n]) => `${n} ${l}`).join(", ")}">${ledgerBar
      .map(([, n, k]) => `<i class="lb-${k}" style="flex:${n}">${n}</i>`)
      .join("")}</div><ul class="legend ledger-key">${ledgerBar.map(([l, , k]) => `<li class="lb-${k}">${l}</li>`).join("")}</ul>`,
  },
];

const jobsFigure = `<div class="fig jobfig reveal" id="fig-jobs" data-fig="jobs"><div class="job-rail"><ol class="job-list">${jobs
  .map(
    (j, i) =>
      `<li><a href="${j.href}" data-job="${i}"${i ? "" : ' aria-current="true"'}><span class="num">${String(i + 1).padStart(2, "0")}</span><b>${escape(j.name)}</b><small>${escape(j.big)}</small></a></li>`,
  )
  .join("")}</ol></div><div class="job-stage">${jobs
  .map(
    (j, i) =>
      `<article class="job${i ? "" : " on"}" data-panel="${i}" aria-labelledby="job-${i}"><div class="job-top"><h3 id="job-${i}">${escape(j.name)}</h3><p class="job-big"><b class="num">${escape(j.big)}</b><span>${escape(j.small)}</span></p></div><div class="ba"><div class="before"><p class="micro">Today</p><p>${copy(j.today)}</p></div><div class="after"><p class="micro">With FrankenNumPy</p><p>${copy(j.after)}</p></div></div><div class="job-show">${j.show}</div><a class="more" href="${j.href}">See the evidence${icon("right")}</a></article>`,
  )
  .join(
    "",
  )}<div class="job-nav"><button type="button" class="btn sm" data-prev>${icon("left")}Previous</button><span class="num" data-at>1 of ${jobs.length}</span><button type="button" class="btn sm" data-next>Next${icon("right")}</button></div></div></div>`;

export const intro = () => `
<section class="why" id="why" aria-labelledby="why-title"><div class="wrap">
<div class="sec-head reveal"><p class="kick small"><span class="joint on" aria-hidden="true"></span>What it is</p>
<h2 class="d2" id="why-title">${title("A rewrite you can *check against the original*.")}</h2></div>
${strip}${bento}</div></section>
<section class="why jobs-sec" id="for-you" aria-labelledby="for-you-title"><div class="wrap">
<div class="sec-head reveal"><p class="kick small"><span class="joint on" aria-hidden="true"></span>What changes for you</p>
<h2 class="d2" id="for-you-title">${title(`${["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"][jobs.length]} jobs it’s *built for*.`)}</h2>
<p class="kicker">Everyday NumPy problems, how they go today, and how they go with FrankenNumPy. Each one links to the measurement behind it.</p></div>
${jobsFigure}</div></section>`;
