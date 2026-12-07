import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Urls } from "../build";
import { code, crateStats, divergences, fuzz, hardenedError, oracle, pyUnsafe } from "../data";
import { docHref } from "../docs";
import { blob, escape } from "../layout";
import { answer } from "../answers";
import { type Budgets, cardHtml, fnpLine, numpySaid, xrayHtml } from "../figures/hostile";
import { barList, HINT, ordered } from "../figures/unsafe";
import { hardenedArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, section, seg, type Chapter } from "../parts";
import { hostile as hostileVerdicts } from "../verified";

/** The crafted files of src/oracle/capture.py, in the order the figure lists them. */
const files: [id: string, label: string, what: string][] = [
  ["valid", "A well-formed file", "A 2 × 3 float64 array, saved by numpy.save. The control: both readers load it."],
  ["header_bomb", "A header that claims 200 MB", "A version 2.0 file whose four-byte header length says 200,000,000. Only 74 bytes follow: a 58-byte header and 16 bytes of data."],
  ["size_overflow", "A shape whose size overflows", "Shape (4294967295, 4294967295, 4294967295): each dimension fits in 32 bits, but their product does not fit in 64."],
  ["truncated", "A payload shorter than its shape", "The header declares a million float64 values; the file ends 16 bytes later."],
  ["negative_dim", "A negative dimension", "Shape (-1, 2) in the header dictionary."],
  ["pickle", "An object array", "dtype object: the payload is a Python pickle, which can run code when it is loaded."],
  ["future_version", "Format version 9.0", "The magic string is right, but no version 9.0 of the format exists."],
  ["bad_descr", "An unknown dtype", "descr '<q16', which names no NumPy type."],
  ["npz_members", "An archive claiming 65,535 members", "A ZIP whose end record promises 65,535 members and contains none."],
  ["npz_declared_3gib", "A member that claims 3 GiB", "A one-member .npz whose headers declare 3 GiB uncompressed for a 160-byte member."],
];

/**
 * The crafted files as cards, the well-formed control left out (the samples show files that load): first the ones
 * NumPy took at their word, then the ones both refuse, each in the order above. fnp-io's line on each is its answer at
 * build time (answers.ts), with about the run time a reader's browser shows; the script writes the tab's own.
 */
const cards = await Promise.all(
  files
    .filter(([id]) => id !== "valid")
    .sort(([a], [b]) => Number(numpySaid(oracle.hostile[b]!.numpy).trusted) - Number(numpySaid(oracle.hostile[a]!.numpy).trusted))
    .map(async ([id, label]) => cardHtml(id, label, oracle.hostile[id]!, mark(fnpLine(await answer("npy_load", { hex: oracle.hostile[id]!.hex, allow_pickle: false }, 0.6)), "data-frame", true))),
);

/** fnp-io's budgets, as crates/fnp-io/src/lib.rs declares them (a product of factors, such as 2 * 1024 * 1024 * 1024). */
const fnpIo = readFileSync(join(import.meta.dir, "../../../crates/fnp-io/src/lib.rs"), "utf8");
const budget = (name: string) => {
  const m = new RegExp(`const ${name}: usize = ([\\d_ *]+);`).exec(fnpIo);
  if (!m) throw Error(`crates/fnp-io/src/lib.rs no longer declares ${name}`);
  return m[1]!.split("*").reduce((n, f) => n * Number(f.trim().replaceAll("_", "")), 1);
};
const budgets: Budgets = { header: budget("MAX_HEADER_BYTES"), rank: budget("MAX_NPY_NDIM"), members: budget("MAX_ARCHIVE_MEMBERS"), archive: budget("MAX_ARCHIVE_UNCOMPRESSED_BYTES") };

/** The real files the X-ray offers, from static/samples/manifest.json (src/oracle/samples.py wrote it). */
const manifest = JSON.parse(readFileSync(join(import.meta.dir, "../../static/samples/manifest.json"), "utf8")) as {
  samples: { file: string; bytes: number; sha256: string; shape: number[]; dtype: string; credit: string; source: { url: string; sha256: string; licence: string; licence_url: string; about: string } }[];
};
const SAMPLES: [file: string, label: string][] = [
  ["apollo11-bootprint-128.npy", "Bootprint"],
  ["apollo11-eagle.npy", "Eagle audio"],
  ["penguins.npy", "Penguins"],
];
const samples = SAMPLES.map(([file, label]) => {
  const m = manifest.samples.find((s) => s.file === file);
  if (!m) throw Error(`static/samples/manifest.json has no ${file}`);
  return { ...m, label, data: readFileSync(join(import.meta.dir, "../../static/samples", file)) };
});
// The X-ray opens on the first sample, read by fnp-io at build time: the script reads it again in the tab.
const xrayFirst = xrayHtml(samples[0]!.file, new Uint8Array(samples[0]!.data), await answer("npy_load", { b64: samples[0]!.data.toString("base64"), allow_pickle: false }, 0.6), budgets);

/**
 * The memory picture: what NumPy asked for when it read the file whose shape overflows (its own message), against
 * an 8 GB laptop's memory, drawn to scale, and fnp-io's allocation for the same file: none, as it refused first.
 * The laptop is a reference line, not a measurement.
 */
const overflow = oracle.hostile.size_overflow!;
const asked = /Unable to allocate ([\d.]+) (MiB|GiB|TiB)/.exec(overflow.numpy.message ?? "");
if (!asked) throw Error("The oracle no longer records NumPy's allocation for the size-overflow file");
const askedBytes = Number(asked[1]) * 2 ** { MiB: 20, GiB: 30, TiB: 40 }[asked[2] as "GiB"];
const LAPTOP_GB = 8;
const overflowCode = hostileVerdicts.find((h) => h.id === "size_overflow")!;
if (!overflowCode.refused) throw Error("fnp-io no longer refuses the size-overflow file");
const ramHtml = `<div class="ram" role="img" aria-label="Reading the ${overflow.hex.length / 2}-byte file whose shape overflows, NumPy ${escape(oracle.captured_with.numpy)} asked for ${asked[1]} ${asked[2]}, ${Math.round(askedBytes / (LAPTOP_GB * 2 ** 30))} times an ${LAPTOP_GB} GB laptop’s memory; fnp-io asked for no memory for the array and refused it with ${escape(overflowCode.code)}."><p class="ram-k"><b>One ${overflow.hex.length / 2}-byte file</b> <code>size_overflow.npy</code></p><div class="ram-row np"><span class="ram-who">NumPy ${escape(oracle.captured_with.numpy)}</span><span class="ram-track"><i></i><span class="ram-line" style="left:${((LAPTOP_GB * 2 ** 30) / askedBytes) * 100}%"><span>${LAPTOP_GB} GB laptop</span></span></span><span class="ram-v"><b>${asked[1]} ${asked[2]}</b> ${escape(overflow.numpy.exception ?? "")}</span></div><div class="ram-row fnp"><span class="ram-who">fnp-io</span><span class="ram-track"><i></i></span><span class="ram-v"><b>0 bytes</b> refused first</span></div></div>`;

/** The admission cap's default, in bytes, as the ledger row states it ("default 4 GiB"). */
const capGiB = Number(divergences.find((d) => d.id === "DIV-HARDENED-ADMISSION-CAP")?.affected.match(/default (\d+) GiB/)?.[1]);
if (!capGiB) throw Error("docs/DIVERGENCES.md no longer gives the admission cap's default in GiB");
/** np.zeros(10**10) of float64: its size in bytes. */
const zerosBytes = 10 ** 10 * 8;
/** The reason fnp-io gives for a payload shorter than its header declares; the load row lists it. */
const shortPayload = "io_read_payload_incomplete";
if (!divergences.find((d) => d.id === "DIV-HARDENED-LOAD-BOUNDS")?.hardened.includes(shortPayload)) throw Error(`DIV-HARDENED-LOAD-BOUNDS no longer lists ${shortPayload}`);

/** The four hardened guards, as docs/DIVERGENCES.md records their behavior in each mode, with each guard's own message. */
const guards: [id: string, call: string, strict: string, hardened: string][] = [
  [
    "DIV-HARDENED-LINALG-NONFINITE",
    "np.linalg.solve(A, b)  # A holds a NaN",
    "NumPy’s answer, unchecked: a NaN-filled result with a RuntimeWarning.",
    hardenedError("DIV-HARDENED-LINALG-NONFINITE", { OP: "solve" }),
  ],
  [
    "DIV-HARDENED-ADMISSION-CAP",
    `np.zeros(10**10)  # ${zerosBytes / 1e9} GB of float64`,
    "NumPy asks the OS for the memory. Under Linux overcommit it usually gets it, and the process dies later when the pages are touched.",
    hardenedError("DIV-HARDENED-ADMISSION-CAP", { OP: "zeros", N: String(zerosBytes), M: String(capGiB * 2 ** 30) }),
  ],
  [
    "DIV-HARDENED-LOAD-BOUNDS",
    'np.load("crafted.npy")  # 2^40 elements declared, 16 bytes stored',
    "NumPy reads the header and allocates the declared array before reading the payload: an 8 TiB request.",
    hardenedError("DIV-HARDENED-LOAD-BOUNDS", { REASON: shortPayload, DETAIL: "…" }),
  ],
  [
    "DIV-HARDENED-SPAWN-BUDGET",
    "np.random.SeedSequence(0).spawn(10_000)",
    "10,000 child seed sequences, exactly as NumPy spawns them.",
    hardenedError("DIV-HARDENED-SPAWN-BUDGET", { N: "10000" }),
  ],
];

export const hardened: Chapter = {
  id: "hardened",
  number: "05",
  label: "Hardened",
  short: "Hardened",
  colour: "#fb7185",
  title: "Hostile input gets *a named refusal*.",
  thesis: `fnp-io is safe Rust that checks fixed budgets before it allocates: a ${budgets.header / 1024} KiB header, rank ${budgets.rank}, ${grouped(budgets.members)} archive members, ${budgets.archive / 2 ** 30} GiB decoded. Every refusal has a stable reason code.`,
  sections: [
    // One of the files is the well-formed control.
    ["hostile", "Crafted files", String(files.length - 1), "files built to break a parser, refused in your tab"],
    ["modes", "Strict and hardened", String(guards.length), "opt-in guards in front of NumPy’s behavior"],
    ["unsafe", "Memory safety", `${code.safeCrates} / ${code.crates}`, `crates forbid unsafe code; ${fuzz.targets} fuzz targets run against them`],
  ],
  art: hardenedArt(files.map(([id, label]) => [id, label])),
};

/** The crafted files fnp-io refuses, as this page's engine read them when the page was built (verified.ts). */
const crafted = hostileVerdicts.filter((h) => h.id !== "valid");
const refused = crafted.filter((h) => h.refused);

export function renderHardened(urls: Urls) {
  const python = crateStats.find((c) => c.name === "fnp-python")!;
  const unsafeCrates = crateStats.map((c) => ({ name: c.name, lines: c.lines, tests: c.tests, safe: c.forbidsUnsafe, unsafe: c.name === "fnp-python" ? pyUnsafe.count : 0 }));
  return (
    chapterOpen(hardened) +
    section({
      id: "hostile",
      eyebrow: "Crafted files",
      title: `${crafted.length} hostile files, *${refused.length} named refusals*.`,
      kicker: "NumPy trusts the sizes a file declares. fnp-io checks each against a budget first.",
      more: ["The threat model", docHref("threat-model")],
      body: figure({
        name: "hostile",
        result: `*${refused.length} / ${crafted.length}* crafted files refused, each with *a named reason*`,
        hint: "Drop in your own file.",
        kind: "live",
        source: ["io", "numpy"],
        body: `<div class="hostile" data-hostile data-src="${urls.hostile}">${ramHtml}<ol class="hcards" role="list">${cards.join("")}</ol><div class="xr" data-xray><div class="xr-in"><p class="xr-title">Drop any .npy here; it never leaves this tab</p><div class="xr-pick"><label class="xr-open"><input type="file" accept=".npy,.npz" data-own-input class="sr">Open a file</label><span class="xr-or">or try a real one</span>${samples
          .map((s, i) => `<button type="button" class="xr-s" data-sample="${s.file}" aria-pressed="${i === 0}">${escape(s.label)}</button>`)
          .join("")}</div></div><div class="xr-out"><div class="xr-pic"><canvas data-xr-pic aria-hidden="true"></canvas><div class="xr-table" data-xr-table></div></div><div class="xr-facts" data-xr>${mark(xrayFirst, "data-frame", true)}</div></div></div><details class="xr-src"><summary>Where the samples come from</summary><ul>${samples
          .map(
            (s) =>
              `<li><b>${escape(s.file)}</b> ${escape(s.credit)} <a class="txt" href="${escape(s.source.about)}">Source</a> · <a class="txt" href="${escape(s.source.licence_url)}">${escape(s.source.licence)}</a><code>SHA-256 ${s.sha256}</code></li>`,
          )
          .join("")}</ul><p>How each file was made, with its source file’s SHA-256: <a class="txt" href="/samples/SOURCES.md">SOURCES.md</a>.</p></details><p class="sr" data-said aria-live="polite"></p></div>${embed("budgets", budgets)}`,
        caption: "Real bytes, read in your tab.",
        chips: ["fnp_io::load_auto", "allow_pickle=False", `NumPy ${oracle.captured_with.numpy}`],
        how: `The crafted files are built by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}), which also records what \`numpy.load(..., allow_pickle=False)\` does with each one on NumPy ${oracle.captured_with.numpy}; a card quotes NumPy’s own message. fnp-io’s verdict comes from \`fnp_io::load_auto\`, compiled to a 32-bit WebAssembly target here; on a 64-bit machine the same checks run with 64-bit sizes. Its budgets (a ${grouped(budgets.header)}-byte header, rank ${budgets.rank}, ${grouped(budgets.members)} archive members, ${grouped(budgets.archive / 2 ** 30)} GiB decoded) are read from \`crates/fnp-io/src/lib.rs\`. The memory bar draws NumPy’s request to scale against an ${LAPTOP_GB} GB laptop, a reference line. A well-formed control file loads in both libraries; so do the samples, which src/oracle/samples.py made from public-domain and CC0 sources. A file you open is read with the browser’s FileReader and handed to the engine’s worker; it is never sent over the network. The header counts the files this page’s engine refused when the page was built.`,
      }),
    }) +
    section({
      id: "modes",
      eyebrow: "Strict and hardened",
      title: "NumPy’s behavior by default, *guards when you ask*.",
      kicker: 'Strict, the default, matches NumPy. `fnp_python.set_runtime_mode("hardened")` adds the guards.',
      more: ["The dual-mode runtime", docHref("dual-mode-runtime-fnp-runtime")],
      body: figure({
        name: "modes",
        result: `*${guards.length}* hardened guards, *one switch*, each a ledger row`,
        hint: "Flip the switch to hardened.",
        kind: "example",
        source: ["ledger"],
        body: `<div class="controls">${seg(
          "mode",
          "Runtime mode",
          [
            ["strict", "Strict (default)"],
            ["hardened", "Hardened"],
          ],
          "strict",
        )}</div><p class="sr" data-mode-status aria-live="polite"></p><ol class="guards" data-mode="strict">${guards
          .map(
            ([id, call, strict, hard]) =>
              `<li class="guard"><div class="guard-head"><code class="call">${call.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</code><span class="row-id">${id}</span></div><p class="out strict"><span class="mode-tag">Strict</span>${strict}</p><p class="out hardened" hidden><span class="mode-tag">Hardened</span><code>${hard.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</code></p></li>`,
          )
          .join("")}</ol>`,
        caption: `${guards.length} calls, strict and hardened.`,
        chips: ["FNP_RUNTIME_MODE", `cap ${capGiB} GiB`, "DIVERGENCES.md"],
        how: `\`FNP_RUNTIME_MODE=hardened\` sets the mode for a whole process, and each decision is kept in a bounded ledger that \`get_runtime_decisions()\` returns. Outcomes and messages as \`docs/DIVERGENCES.md\` records them; the admission cap is ${capGiB} GiB unless \`FNP_HARDENED_MAX_ARRAY_BYTES\` sets another. An unknown value in \`FNP_RUNTIME_MODE\` fails the import rather than guessing.`,
      }),
    }) +
    section({
      id: "unsafe",
      eyebrow: "Memory safety",
      title: `*${code.safeCrates} of ${code.crates} crates* forbid unsafe code.`,
      kicker: `The numeric core is safe Rust. The ${pyUnsafe.count} audited unsafe blocks and items live in fnp-python, the zero-copy bridge to NumPy.`,
      more: ["The security model", docHref("security-model")],
      body: figure({
        name: "unsafe",
        result: `*${code.safeCrates} of ${code.crates}* crates forbid unsafe code · *${pyUnsafe.count}* audited blocks at the Python edge`,
        hint: "Hunt for the unsafe code.",
        kind: "repo",
        source: ["tree", "readme"],
        body: `<div class="crate-bars" data-bars>${mark(barList(ordered(unsafeCrates)), "data-js")}</div><p class="cb-detail" data-detail aria-hidden="true">${mark(HINT, "data-js")}</p><div class="cb-foot"><ul class="legend"><li class="k-ok">#![forbid(unsafe_code)]</li><li class="k-rust">The PyO3 boundary: audited unsafe</li></ul><p class="cb-scale">Bar length is the square root of the line count, so the smallest crates stay visible.</p></div>${embed(
          "crates",
          unsafeCrates,
        )}`,
        caption: "Each bar is one crate, as long as its source.",
        chips: ["#![forbid(unsafe_code)]", `CI ceiling ${pyUnsafe.ceiling}`, "codebase_hygiene.rs"],
        how: `Lines counted from each crate’s \`src/\`, and #[test] functions from its \`src/\` and \`tests/\`, when this page was built; ${python.name} has ${python.lines.toLocaleString("en-US")} lines. The ${pyUnsafe.count} unsafe blocks and items are counted as \`fnp_python_unsafe_blocks_are_encapsulated_and_documented\` in \`crates/fnp-conformance/tests/codebase_hygiene.rs\` counts them: lines of \`crates/fnp-python/src/\` that open an unsafe block, function, impl, trait or extern block.`,
      }),
    }) +
    chapterClose
  );
}
