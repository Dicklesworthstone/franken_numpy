import type { Urls } from "../build";
import { ciGates, code, divergences, fuzz, g3Cases, ledgerDate, ledgerFact } from "../data";
import { docHref } from "../docs";
import { escape } from "../layout";
import { chip, noteHtml } from "../figures/layers";
import { proofArt } from "../openers";
import { chapterClose, chapterOpen, embed, figure, grouped, mark, powers, section, type Chapter } from "../parts";

export const proof: Chapter = {
  id: "proof",
  number: "06",
  label: "Proof",
  short: "Proof",
  colour: "#c4a7ff",
  title: "Checked four ways, *gated nine times*.",
  thesis:
    "Four layers of tests, each aimed at its own kind of bug, including bugs NumPy itself has. Then nine CI gates decide whether a commit can ship.",
  sections: [
    ["layers", "Four layers", grouped(code.tests), `#[test] functions, plus ${fuzz.targets} fuzz targets`],
    ["gates", "Nine gates", String(ciGates.size), "CI gates, from formatting to the installed wheel"],
    ["ledger", "The divergence ledger", String(divergences.length), "ways FrankenNumPy is deliberately safer, more reproducible or more correct than NumPy"],
  ],
  art: proofArt(ciGates.size),
};

/** README, Conformance Methodology: which layer catches which kind of bug. */
const layers: [id: string, name: string, how: string][] = [
  ["differential", "Differential", "Run the same input through NumPy and FrankenNumPy; compare shape, dtype and value."],
  ["metamorphic", "Metamorphic", "Check identities that hold for any input: a + b == b + a, sum(a) == sum(sort(a)), ifft(fft(x)) ≈ x."],
  ["adversarial", "Adversarial", "Feed hostile input: NaN-filled arrays, shapes near usize::MAX, malformed headers, plus coverage-guided fuzzing."],
  ["witness", "Witness", "Pin exact outputs, such as the first draws of each distribution from a fixed seed, so any change shows up as a diff."],
];
const bugs: [id: string, label: string, example: string, caught: string, why: string][] = [
  ["value", "A wrong value", "ptp returns max − min + 1", "differential", "NumPy’s answer differs, so the differential layer fails."],
  ["shared", "A bug NumPy has too", "both libraries lose an element when a reduction restarts mid-array", "metamorphic", "The oracle agrees with the bug, so the differential layer passes it; sum(a) + sum(b) ≈ sum(concat(a, b)) does not hold."],
  ["crash", "A crash on hostile input", "a header with a 33-dimension shape panics the parser", "adversarial", "No ordinary fixture contains it; the adversarial fixtures and the fuzzers do."],
  ["drift", "A silent change to a random stream", "a refactor reorders two draws inside the binomial sampler", "witness", "Every value is still a valid binomial draw, so only the pinned witness values change."],
];

/** .github/workflows/ci.yml, in order: G2 to G8 one after another once G1 passes, and G9 beside them. */
const runs: [id: string, runs: string][] = [
  ["G1", "cargo fmt --check, cargo check and cargo clippy -D warnings across the workspace."],
  ["G2", `Every #[test] in the workspace, including the ${code.shards} fnp_python parity shards against live NumPy.`],
  ["G3", `Captures NumPy’s answers and runs ${g3Cases} fixture cases through the Rust engine. A pure-Python stand-in for NumPy is refused.`],
  ["G4", "The threat-matrix scenarios against the parser, I/O and shape-validation boundaries."],
  ["G5", "Every test logs the fields the contract requires: fixture, seed, mode, environment, artifacts and reason code."],
  ["G6", "Multi-step user workflows replayed end to end, with no retries and no flake budget."],
  ["G7", "This commit against its parent on the same runner. A decidable median regression above 7% fails."],
  ["G8", "RaptorQ sidecars for the evidence bundles: drop a symbol, decode, and match the SHA-256."],
  ["G9", "Builds the Python wheel, installs it and checks that the installed package exposes the whole module. It starts once G1 passes and runs beside G2 to G8, so it gives its own verdict whatever the chain does."],
];
/**
 * Each ledger row as one line a side: what NumPy does, and what FrankenNumPy does instead. A row's full text stays in
 * its disclosure. The numbers in these lines are read from the row itself (`ledgerFact`), and the build stops if a row
 * has no line here or a line has no row.
 */
const ZEROS_EXP = 10;
const SAID: Record<string, [numpy: string, fnp: string]> = {
  "DIV-HARDENED-LINALG-NONFINITE": ["NaN in a solver, inconsistent answers out", "LinAlgError before any work"],
  // np.zeros(10**10): float64 elements of 8 bytes each.
  "DIV-HARDENED-ADMISSION-CAP": [`np.zeros(10**${ZEROS_EXP}) asks the OS for ${(10 ** ZEROS_EXP * 8) / 1e9} GB`, "MemoryError naming the cap"],
  "DIV-HARDENED-LOAD-BOUNDS": ["allocates whatever a file’s header claims", "refused, with fnp-io’s reason code"],
  "DIV-HARDENED-SPAWN-BUDGET": ["spawns any number of children", `ValueError past ${grouped(Number(ledgerFact("DIV-HARDENED-SPAWN-BUDGET", "affected", /more than (\d+) children/)))} per call`],
  // The fast paths' own promise (the workspace's bit-reproducibility rule), not a promise about every call: cov's
  // path at 512+ variables runs only when NumPy's BLAS is serial, and every call outside a path is NumPy's own.
  "DIV-COV-GRAM-NO-FMA": ["cov bytes vary with the BLAS build", "one fixed sum order, no FMA"],
  "DIV-BATCHED-LINALG-NO-LAPACK": ["stacked solves vary with the BLAS build", "its own fixed order, lanes in parallel"],
  "DIV-EINSUM-FLOAT-NO-FMA": ["einsum bytes follow the CPU’s FMA lanes", "one fixed order, whatever the CPU"],
  "UD-F16-SORT-X86SIMDSORT": [`NumPy ${ledgerFact("UD-F16-SORT-X86SIMDSORT", "numpy", /^numpy ([\d.]+x)/)} on AVX-512 sorts float16 out of order`, "sorted correctly on every host"],
  "UD-LEGACY-ZIPF-LARGE-A": [`legacy zipf with a ≥ ${ledgerFact("UD-LEGACY-ZIPF-LARGE-A", "affected", /a >= (\d+)/)} never returns`, "returns 1 at once, as modern zipf does"],
  "UD-GEOMETRIC-SEARCH-STALL": ["geometric can search forever", "always terminates, same stream position"],
};
for (const d of divergences) if (!SAID[d.id]) throw Error(`The ledger card has no line for ${d.id}: add one to SAID in proof.ts`);
for (const id of Object.keys(SAID)) if (!divergences.some((d) => d.id === id)) throw Error(`SAID in proof.ts has a line for ${id}, which docs/DIVERGENCES.md no longer has`);

/** The ledger's three kinds, each a card: its picture, its name, its one-line promise. */
const KINDS: [key: "h" | "r" | "u", name: string, promise: string, icon: string][] = [
  ["h", "Safety guards", "Hardened mode refuses what NumPy would attempt.", '<path d="M12 3 4 6v6c0 4.5 3.4 8 8 9 4.6-1 8-4.5 8-9V6z"/><path d="m8.8 12.2 2.2 2.2 4.4-4.6"/>'],
  ["r", "Reproducible", "Fast paths without fused multiply-add, in one fixed order.", '<path d="M4 9h16M4 15h16"/><path d="M8 5v14M16 5v14"/>'],
  [
    "u",
    "NumPy bugs fixed",
    "Kept on record, so nobody copies a bug back.",
    '<path d="M8.5 9.5a3.5 3.5 0 0 1 7 0V14a3.5 3.5 0 0 1-7 0z"/><path d="M12 10.5V17M5 12.5h3.5M15.5 12.5H19M6 7.5l2.6 2M18 7.5l-2.6 2M6 18l2.6-2M18 18l-2.6-2"/>',
  ],
];

/** Each gate with the name ci.yml gives its job; the build stops if the two lists part ways. */
const gates = runs.map(([id, what]) => {
  const name = ciGates.get(id);
  if (!name) throw Error(`ci.yml has no job named ${id}`);
  return [id, name, what] as const;
});

export function renderProof(urls: Urls) {
  void urls;
  const intentional = divergences.filter((d) => d.disposition === "intentional");
  const upstream = divergences.filter((d) => d.disposition !== "intentional");
  const hardenedOnly = intentional.filter((d) => d.id.startsWith("DIV-HARDENED-"));
  // The deliberate rows that are not hardened guards are the rounding bounds (DIV-…-NO-FMA, DIV-…-NO-LAPACK);
  // a new kind of deliberate row stops the build until the summary bar learns its name.
  const rounding = intentional.filter((d) => /-NO-(FMA|LAPACK)$/.test(d.id)).length;
  if (hardenedOnly.length + rounding !== intentional.length) throw Error("docs/DIVERGENCES.md has a deliberate row that is neither a hardened guard nor a rounding bound");
  return (
    chapterOpen(proof) +
    section({
      id: "layers",
      eyebrow: "Four layers",
      title: "Plant a bug, *see what catches it*.",
      kicker:
        "Each layer catches a kind of bug the others miss: wrong values, bugs NumPy shares, crashes on hostile input and silent drift. A bug has to slip past all four.",
      more: ["Conformance methodology", docHref("conformance-methodology-deep-dive")],
      body: figure({
        name: "layers",
        result: `*${layers.length}* layers · *${grouped(code.tests)}* tests · *${fuzz.targets}* fuzz targets`,
        hint: "Plant a bug; watch it get caught.",
        kind: "example",
        source: ["readme"],
        body: `<div class="layers" data-layers><div class="bugs" role="group" aria-label="Bugs to plant">${bugs
          .map(([id, label], i) => `<button type="button" class="preset" data-bug="${id}" aria-pressed="${i === 1}">${label}</button>`)
          .join("")}</div><ol class="layer-list">${layers
          .map(([id, name, how]) => `<li data-layer="${id}" class="${id === bugs[1]![3] ? "caught" : "passed"}"><b>${name}</b><p>${escape(how)}</p><span class="verdict-chip" data-chip>${mark(chip(id === bugs[1]![3]), "data-js")}</span></li>`)
          .join("")}</ol><p class="bug-note" data-note aria-live="polite">${mark(noteHtml(bugs[1]!), "data-js")}</p></div>${embed("bugs", bugs)}`,
        caption: "Each layer catches a kind of bug the others miss.",
        chips: ["the README’s methodology", "crates/*/tests"],
        how: `The mapping is the README’s: a bug NumPy shares passes the differential layer and fails the metamorphic one; a plausible wrong value fails the differential layer; a crash fails the adversarial layer; a shifted random stream fails the witnesses. Behind them: ${code.tests.toLocaleString("en-US")} #[test] functions and ${fuzz.targets} fuzz targets.`,
      }),
    }) +
    section({
      id: "gates",
      eyebrow: "Nine gates",
      title: "From formatting *to the installed wheel*.",
      kicker:
        "G1 to G8 run in order, cheapest first, and a failure stops the rest; G9 builds the wheel beside them. A release is tagged only when all nine pass for that commit.",
      more: ["CI gate topology", docHref("ci-gate-topology")],
      body: figure({
        name: "gates",
        result: `*${ciGates.size}* CI gates, from *formatting* to the *installed wheel*`,
        hint: "Walk a commit through the gates.",
        kind: "repo",
        source: ["ci"],
        body: `<div class="pipe" data-pipe><ol class="pipe-nodes" role="list">${gates
          .map(
            ([id, name], i) =>
              `<li class="pipe-node${id === "G9" ? " beside" : ""}" style="--i:${i}"><button type="button" data-gate="${i}" aria-pressed="${i === 0}"><span class="num">${id}</span><b>${escape(name)}</b>${id === "G9" ? '<small class="pn-note">starts when G1 passes, beside G2 to G8</small>' : ""}</button></li>`,
          )
          .join("")}</ol><div class="pipe-detail" data-detail aria-live="polite">${gates
          .map(
            ([id, name, runs], i) =>
              `<div class="gd${i ? "" : " on"}" data-panel="${i}"><p class="gd-id"><span class="num">${id}</span>${escape(name)}</p><p class="gd-runs">${escape(runs)}</p></div>`,
          )
          .join("")}</div></div>`,
        caption: "G1–G8 in order, cheapest first; G9 builds the wheel beside them.",
        chips: ["ci.yml", "run_ci_gate_topology.sh", "release_gate.sh"],
        how: "From `.github/workflows/ci.yml`. G1 to G8 also run locally in order with `scripts/e2e/run_ci_gate_topology.sh`. G3 checks the Rust engine against NumPy; the Python module is checked by the parity shards in G2 and by NumPy’s own test suite, which `scripts/release_gate.sh` also requires to pass through an fnp_python built from the release commit.",
      }),
    }) +
    section({
      id: "ledger",
      eyebrow: "The divergence ledger",
      title: "Stricter than NumPy, *on the record*.",
      kicker: "Every deliberate change from NumPy is a ledger row that CI checks.",
      more: ["Divergence ledger", docHref("divergence-ledger")],
      body: figure({
        name: "ledger",
        result: `*${hardenedOnly.length}* safety guards · *${rounding}* reproducible rules · *${upstream.length}* NumPy bugs fixed`,
        hint: "Open a row for its full ledger entry.",
        kind: "repo",
        source: ["ledger"],
        body: `<div class="lcards">${KINDS.map(([k, name, promise, path]) => {
          const rows = k === "h" ? hardenedOnly : k === "u" ? upstream : intentional.filter((d) => !hardenedOnly.includes(d));
          return `<div class="lcard lb-${k}"><p class="lc-head"><span class="lc-i" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${path}</svg></span><b>${name}</b><span class="lc-n num">${rows.length}</span></p><p class="lc-promise">${promise}</p><div class="ledger">${rows
            .map(
              (d) =>
                `<details class="row"><summary><code>${escape(d.id)}</code><span class="lc-np"><span class="lc-who">NumPy</span> ${escape(SAID[d.id]![0])}</span><span class="lc-fnp"><span class="lc-who">FrankenNumPy</span> ${escape(SAID[d.id]![1])}</span></summary><dl><dt>Where</dt><dd>${cell(d.surface)}</dd><dt>When</dt><dd>${cell(d.affected)}</dd><dt>NumPy</dt><dd>${cell(d.numpy)}</dd><dt>Strict mode</dt><dd>${cell(d.strict)}</dd><dt>Hardened mode</dt><dd>${cell(d.hardened)}</dd></dl></details>`,
            )
            .join("")}</div></div>`;
        }).join("")}</div>`,
        caption: "Every deliberate improvement on NumPy, with what each mode does.",
        chips: ["docs/DIVERGENCES.md", ...(ledgerDate ? [`as of ${ledgerDate}`] : []), "checked in CI G2"],
        how: "Read from `docs/DIVERGENCES.md` when this page was built. `repository_markers_and_ledger_rows_agree` runs in CI G2: it fails when an ignored test or expected failure cites no live row, or when a row’s probe test no longer exists.",
      }),
    }) +
    chapterClose
  );
}

/** A ledger cell as HTML: escaped, with `code` spans set as code and 2^18 raised. */
const cell = (s: string) => powers(escape(s)).replace(/`([^`]+)`/g, "<code>$1</code>");
