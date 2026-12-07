import type { Urls } from "../build";
import { code, crateStats, engine, toolchain } from "../data";
import { docHref } from "../docs";
import { cardHtml, FIRST, mapHtml } from "../figures/crates";
import { rustArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, seg, type Chapter } from "../parts";

export const rust: Chapter = {
  id: "rust",
  number: "07",
  label: "Rust",
  short: "Rust",
  colour: "#f2884b",
  title: "NumPy’s rules, *as Rust crates*.",
  thesis: `fnp_python is the crate Python imports. The ones under it need no Python and no C, so a Rust program gets NumPy’s linear algebra, FFTs, random streams, .npy files and broadcasting rules directly. ${engine.crates.length} of them run this page, in your browser.`,
  sections: [
    ["crates", "The crates", String(code.crates), `crates on crates.io, ${Math.round(code.lines / 1000)}k lines of Rust`],
    ["code", "In code", grouped(code.pubFns), "public functions, and four short examples to start from"],
    ["engine", "In this page", `${Math.round(engine.gzip / 1024)} KB`, "compressed: one download of the same crates runs every live figure here"],
  ],
  art: rustArt(),
};

/** Tiny syntax colouring for the four Rust examples: comments, strings, numbers, keywords, calls, types. */
function rustHtml(src: string) {
  const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return src
    .split("\n")
    .map((line) => {
      const at = line.indexOf("//");
      const body = at >= 0 ? line.slice(0, at) : line;
      const comment = at >= 0 ? `<span class="c">${esc(line.slice(at))}</span>` : "";
      const coloured = esc(body)
        .replace(/("[^"]*")/g, '<span class="s">$1</span>')
        .replace(/\b(use|let|mut|fn|for|in|true|false)\b/g, '<span class="k">$1</span>')
        .replace(/\b(assert_eq|vec)!/g, '<span class="k">$1!</span>')
        .replace(/\b([A-Z][A-Za-z0-9]+)\b/g, '<span class="t">$1</span>')
        .replace(/\b(\d[\d_.]*)\b/g, '<span class="n">$1</span>')
        .replace(/\.([a-z_][a-z0-9_]*)\(/g, '.<span class="f">$1</span>(')
        .replace(/::([a-z_][a-z0-9_]*)\(/g, '::<span class="f">$1</span>(');
      return coloured + comment;
    })
    .join("\n");
}

const examples: [id: string, label: string, crates: string, src: string][] = [
  [
    "random",
    "Random streams",
    "fnp-random",
    `use fnp_random::{BitGenerator, BitGeneratorKind, Generator, SeedSequence};

// The stream numpy.random.Generator(numpy.random.PCG64DXSM(12345)) draws
let mut rng = Generator::from_pcg64_dxsm(12345)?;
let normals = rng.standard_normal(1000);
let counts = rng.binomial(1000, 0.5, 100)?;        // n·p > 30: BTPE, as in NumPy

// Eight independent, reproducible streams for eight workers
let mut root = SeedSequence::new(&[42])?;
for child in root.spawn(8)? {
    let bits = BitGenerator::from_seed_sequence(BitGeneratorKind::Pcg64Dxsm, &child)?;
    let mut worker = Generator::from_bit_generator(bits);
    let _sample = worker.standard_normal(10_000);
}`,
  ],
  [
    "npy",
    ".npy files",
    "fnp-io",
    `use fnp_io::{load, save, IOSupportedDType};

// Bounded parsing: the header, rank, element count and payload length
// are checked before anything is allocated.
let bytes = std::fs::read("input.npy")?;
let (shape, values, _dtype) = load(&bytes)?;

// The bytes numpy.save writes for the same array
let out = save(&shape, &values, IOSupportedDType::F64)?;
std::fs::write("copy.npy", out)?;`,
  ],
  [
    "arrays",
    "Arrays",
    "fnp-ufunc",
    `use fnp_dtype::DType;
use fnp_ufunc::{BinaryOp, UFuncArray};

let a = UFuncArray::new(vec![2, 2], vec![3.0, 1.0, 1.0, 2.0], DType::F64)?;
let b = UFuncArray::new(vec![2], vec![9.0, 8.0], DType::F64)?;
let x = a.solve(&b)?;                              // [2.0, 3.0]

// A (4, 1) column plus a (3,) row broadcasts to (4, 3), as in NumPy
let col = UFuncArray::new(vec![4, 1], vec![0.0, 1.0, 2.0, 3.0], DType::F64)?;
let row = UFuncArray::new(vec![3], vec![10.0, 20.0, 30.0], DType::F64)?;
let grid = col.elementwise_binary(&row, BinaryOp::Add)?;
let total = grid.cumsum(None)?;`,
  ],
  [
    "rules",
    "Shapes and dtypes",
    "fnp-ndarray, fnp-dtype",
    `use fnp_dtype::{promote, DType};
use fnp_ndarray::{broadcast_shape, contiguous_strides, fix_unknown_dimension, MemoryOrder};

assert_eq!(broadcast_shape(&[3, 1, 5], &[4, 5])?, vec![3, 4, 5]);
assert_eq!(fix_unknown_dimension(&[-1, 4], 24)?, vec![6, 4]);
assert_eq!(contiguous_strides(&[2, 3, 4], 8, MemoryOrder::C)?, vec![96, 32, 8]);

// No integer type holds both 2^64 - 1 and -1, so NumPy goes to float64
assert_eq!(promote(DType::U64, DType::I8), DType::F64);`,
  ],
];

/** The figures the engine runs, in page order. */
const liveFigures: [label: string, href: string][] = [
  ["Broadcasting, at the top", "#fig-lattice"],
  ["Linear algebra", "#linalg"],
  ["Signal to spectrum", "#spectrum"],
  ["A million draws", "#draws"],
  ["The sorting race", "#race"],
  ["Random streams", "#rng"],
  ["Type promotion", "#promotion"],
  [".npy bytes", "#npy"],
  ["Crafted files", "#hostile"],
];

export function renderRust(urls: Urls) {
  void urls;
  const crates = crateStats.map((c) => ({ name: c.name, lines: c.lines, tests: c.tests, pubFns: c.pubFns, safe: c.forbidsUnsafe, deps: c.deps, role: c.role }));
  return (
    chapterOpen(rust) +
    section({
      id: "crates",
      eyebrow: "The crates",
      title: `${code.crates} crates, *one job each*.`,
      kicker: "Each crate depends only on the ones below it, and fnp-conformance runs the crates beneath it against NumPy. Pick one to see how to add it.",
      more: ["Workspace and crate map", docHref("workspace-and-crate-map")],
      body: figure({
        name: "crates",
        result: `*${code.crates}* crates · *${Math.round(code.lines / 1000)}k* lines of Rust · *${grouped(code.pubFns)}* public functions`,
        hint: "Pick a crate; grab its cargo add.",
        kind: "repo",
        source: ["tree"],
        body: `<div class="crates" data-crates><div class="crate-map" data-map>${mark(mapHtml(crates, FIRST), "data-js")}</div><div class="crate-card" data-card aria-live="polite">${mark(cardHtml(crates, FIRST), "data-js")}</div></div>${embed(
          "crates",
          crates,
        )}`,
        caption: "Arrows run from each crate to the crates it uses.",
        chips: ["edition 2024", toolchain, "crates.io"],
        how: `Counted from the repository when this page was built: ${code.lines.toLocaleString("en-US")} lines of Rust in the crates’ \`src/\`, ${code.pubFns.toLocaleString("en-US")} public functions and ${code.tests.toLocaleString("en-US")} tests, edition 2024 on the pinned \`${toolchain}\` toolchain. Arrows are the fnp crates each manifest depends on. All ${code.crates} crates are published to crates.io with each tagged release.`,
      }),
    }) +
    section({
      id: "code",
      eyebrow: "In code",
      title: "NumPy’s answers, *from a Rust binary*.",
      kicker: "Four short examples, one per job. Each compiles against the published crates; the README’s cookbook has longer ones.",
      more: ["Cookbook", docHref("cookbook")],
      body: `<div class="codetabs reveal" data-codetabs data-fig="codetabs">${seg(
        "example",
        "Example",
        examples.map(([id, label]) => [id, label] as [string, string]),
        "random",
      )}${examples
        .map(
          // Every pane is in the markup unhidden, so all four read without JavaScript; with it,
          // rust.css shows the first until codetabs.ts takes over.
          ([id, , crates, src]) =>
            `<div class="codepane" data-pane="${id}"><p class="micro">${crates}</p><pre class="code">${rustHtml(src)}</pre></div>`,
        )
        .join("")}</div>`,
    }) +
    section({
      id: "engine",
      eyebrow: "In this page",
      title: "The same crates, *running in your browser*.",
      more: ["Workspace and crate map", docHref("workspace-and-crate-map")],
      body: figure({
        name: "calls",
        result: `*${engine.crates.length}* crates, unchanged · one WebAssembly file · *${Math.round(engine.gzip / 1024)} KB*`,
        hint: "Play with any figure; watch the count climb.",
        kind: "live",
        source: ["tree"],
        body: `<div class="engine"><ol class="engine-flow">
<li><p class="micro"><span class="ef-n">1</span>The crates</p><p class="ef-chips">${engine.crates.map((c) => `<code>${c}</code>`).join("")}</p><p class="ef-note">the source PyPI and crates.io ship</p></li>
<li><p class="micro"><span class="ef-n">2</span>Compiled</p><p class="ef-cmd"><code><span>cargo build</span> <span>--target wasm32-wasip1</span></code></p><p class="ef-note">one request in, one answer out</p></li>
<li class="ef-big"><p class="micro"><span class="ef-n">3</span>Downloaded once</p><p class="ef-size"><b class="num">${Math.round(engine.gzip / 1024)}</b> KB</p><p class="ef-note">compressed · ${grouped(Math.round(engine.bytes / 1024))} KB unpacked</p></li>
<li><p class="micro"><span class="ef-n">4</span>Runs here</p><ul class="ef-uses">${liveFigures.map(([label, href]) => `<li><a href="${href}">${label}</a></li>`).join("")}</ul></li>
</ol>
<p class="ef-count"><span class="ef-live" aria-hidden="true"></span><span class="ef-n2 num" data-js><span data-calls>0</span></span><span class="ef-what" data-js>requests answered by fnp crates on this page, in a worker of your browser</span><span class="ef-what" data-nojs>With JavaScript on, every live figure here runs these crates in your browser.</span></p></div>`,
        caption: "Every live figure on this page runs these crates.",
        chips: ["wasm32-wasip1", toolchain, "one Web Worker", "cached a year"],
        how: `The engine is \`web/engine\`: ${engine.crates.join(", ")}, unchanged, built for \`wasm32-wasip1\` on the pinned \`${toolchain}\` toolchain, with a small wrapper that reads one JSON request on stdin and writes one answer. The page downloads it once (${grouped(engine.gzip)} bytes compressed, ${grouped(engine.bytes)} unpacked, measured when this page was built) and runs it in a Web Worker. The count is every request the crates have answered since this page opened, each request of a batch counted once.`,
      }),
    }) +
    chapterClose
  );
}
