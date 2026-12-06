import type { Urls } from "../build";
import { code, crateStats, divergences, fuzz, hardenedError, oracle, pyUnsafe } from "../data";
import { docHref } from "../docs";
import { blob } from "../layout";
import { answer } from "../answers";
import { fileHtml, numpyNameOf, request as hostileRequest, verdictOf } from "../figures/hostile";
import { barList, HINT, ordered } from "../figures/unsafe";
import { hardenedArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, mark, section, seg, type Chapter } from "../parts";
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

/** The file the figure opens on. */
const opening = 2;
// fnp-io's answer for it (answers.ts), with about the run time a reader's browser shows, and the figure's view of it
// with the dump at 16 bytes a row and at 8: hardened.css shows the one the script would write at the figure's width.
const firstFile = oracle.hostile[files[opening]![0]]!;
const firstVerdict = verdictOf(files[opening]![0], firstFile, await answer("npy_load", hostileRequest(firstFile), 0.7));
const firstView = (perRow: number) =>
  `<div class="per-${perRow}">${fileHtml(files[opening]!, firstFile, perRow, numpyNameOf(oracle.captured_with.numpy), firstVerdict.html, firstVerdict.note)}</div>`;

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
  thesis: `File parsers are where memory bugs live. fnp-io is safe Rust that checks fixed budgets before it allocates: a 64 KiB header, rank 32, 4,096 archive members, 2 GiB decoded. Every refusal carries a stable reason code.`,
  sections: [
    // One of the files is the well-formed control.
    ["hostile", "Crafted files", String(files.length - 1), "files built to break a parser, read live in your browser"],
    ["modes", "Strict and hardened", String(guards.length), "guards hardened mode adds in front of NumPy’s behavior"],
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
      title: "Ten files, *nine built to break a parser*.",
      kicker:
        "Real bytes. fnp-io reads each file in your browser, beside NumPy’s recorded outcome for the same bytes. Or open a .npy file of your own: it never leaves the tab.",
      more: ["The threat model", docHref("threat-model")],
      body: figure({
        name: "hostile",
        result: `*${refused.length} / ${crafted.length}* crafted files refused, each with *a named reason*`,
        hint: "Throw a hostile file at it.",
        kind: "live",
        source: ["io", "numpy"],
        body: `<div class="hostile" data-hostile data-src="${urls.hostile}" data-numpy="${oracle.captured_with.numpy}"><ol class="files" role="list">${files
          .map(
            ([id, label], i) =>
              `<li><button type="button" class="file" data-file="${id}" aria-pressed="${i === opening}"><span class="num">${String(i + 1).padStart(2, "0")}</span>${label}</button></li>`,
          )
          .join("")}<li class="own-li"><label class="file own"><input type="file" accept=".npy,.npz" data-own-input class="sr"><span class="num" aria-hidden="true">+</span>Open your own .npy or .npz</label></li></ol><div class="hostile-out" data-out>${mark(
          firstView(16) + firstView(8),
          "data-frame",
          true,
        )}</div><p class="sr" data-said aria-live="polite"></p></div>${embed("files", files)}`,
        caption: "Real bytes, read in your tab, beside NumPy’s recorded outcome.",
        chips: ["fnp_io::load_auto", "allow_pickle=False", `NumPy ${oracle.captured_with.numpy}`],
        how: `The files are built by [src/oracle/capture.py](${blob("web/src/oracle/capture.py")}), which also records what \`numpy.load(..., allow_pickle=False)\` does with each one on NumPy ${oracle.captured_with.numpy}. fnp-io’s verdict comes from \`fnp_io::load_auto\`, compiled to a 32-bit WebAssembly target here; on a 64-bit machine the same checks run with 64-bit sizes. The header counts the files this page’s engine refused when the page was built; the highlighted bytes are the ones each reader has to judge.`,
      }),
    }) +
    section({
      id: "modes",
      eyebrow: "Strict and hardened",
      title: "NumPy’s behavior by default, *guards when you ask*.",
      kicker:
        'Strict mode, the default, matches NumPy. `fnp_python.set_runtime_mode("hardened")` adds four guards, each a row in the divergence ledger.',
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
        caption: `The same ${guards.length} calls, in strict mode and in hardened mode.`,
        chips: ["FNP_RUNTIME_MODE", `cap ${capGiB} GiB`, "DIVERGENCES.md"],
        how: `\`FNP_RUNTIME_MODE=hardened\` sets the mode for a whole process, and each decision is kept in a bounded ledger that \`get_runtime_decisions()\` returns. Outcomes and messages as \`docs/DIVERGENCES.md\` records them; the admission cap is ${capGiB} GiB unless \`FNP_HARDENED_MAX_ARRAY_BYTES\` sets another. An unknown value in \`FNP_RUNTIME_MODE\` fails the import rather than guessing.`,
      }),
    }) +
    section({
      id: "unsafe",
      eyebrow: "Memory safety",
      title: `*${code.safeCrates} of ${code.crates} crates* forbid unsafe code.`,
      kicker: `The numeric core is safe Rust. fnp-python, the bridge that reads NumPy’s buffers without copying, holds the ${pyUnsafe.count} audited unsafe blocks and items, under a CI ceiling of ${pyUnsafe.ceiling}.`,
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
