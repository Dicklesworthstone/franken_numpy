/**
 * The README as a book: one page per `## ` section, grouped into parts, cross-linked, with
 * the README's own anchors resolved to the page that holds them. Pagefind indexes these pages.
 */
import MarkdownIt from "markdown-it";
import { readme } from "./data";
import { blob, escape, repo } from "./layout";
import { icon } from "./parts";

const md = new MarkdownIt({ html: false, linkify: true, typographer: false });

/** GitHub's anchor for a heading. */
export const anchor = (text: string) =>
  text
    .trim()
    .toLowerCase()
    .replace(/<[^>]+>/g, "")
    .replace(/[^\p{L}\p{N}\s_-]/gu, "")
    .replace(/\s/g, "-");
/** A page's own short address: the heading without its parenthetical or subtitle. */
const pageSlug = (text: string) =>
  anchor(text.replace(/\(.*?\)/g, "").replace(/:.*$/, "").replace(/"/g, ""))
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");

/** The parts of the book, each starting at the named section. */
const PARTS: [first: string, name: string][] = [
  ["The Problem", "Overview"],
  ["Architecture", "Architecture"],
  ["Numerical Stability and Precision Notes", "Numerics"],
  ["Versioning and Compatibility Promises", "Guarantees and recipes"],
  ["Reading the Evidence Ledger", "Evidence"],
  ["Comparison with Other Rust Array Libraries", "Context"],
];
/** Each part's colour, on the docs index and on its pages' share cards. */
export const partColour: Record<string, string> = {
  Overview: "#5cc8f2",
  Architecture: "#f2884b",
  Numerics: "#4ade80",
  "Guarantees and recipes": "#2dd4bf",
  Evidence: "#c4a7ff",
  Context: "#fbbf24",
};

interface Section {
  heading: string;
  slug: string;
  url: string;
  part: string;
  body: string;
  subs: { text: string; id: string }[];
}

const lines = readme.split("\n");
const sections: Section[] = [];
{
  let current: Section | undefined;
  let part = PARTS[0]![1];
  let fence = false;
  for (const line of lines) {
    if (/^```/.test(line)) fence = !fence;
    const h2 = !fence && line.match(/^## (.+)$/);
    if (h2) {
      const heading = h2[1]!.trim();
      const found = PARTS.find(([first]) => heading === first || heading.startsWith(first));
      if (found) part = found[1];
      current = heading === "Table of Contents" ? undefined : { heading, slug: pageSlug(heading), url: "", part, body: "", subs: [] };
      if (current) {
        current.url = `/docs/${current.slug}/`;
        sections.push(current);
      }
      continue;
    }
    if (!current) continue;
    const h3 = !fence && line.match(/^###\s+(.+)$/);
    if (h3) current.subs.push({ text: h3[1]!.replace(/`/g, "").trim(), id: anchor(h3[1]!.replace(/`/g, "")) });
    current.body += line + "\n";
  }
}
const slugs = new Set<string>();
for (const s of sections) {
  if (slugs.has(s.slug)) throw Error(`Two README sections share the address ${s.slug}`);
  slugs.add(s.slug);
}

/** Every README anchor, resolved to the page that holds it. */
const anchors = new Map<string, string>();
for (const s of sections) {
  anchors.set(anchor(s.heading), s.url);
  for (const sub of s.subs) anchors.set(sub.id, `${s.url}#${sub.id}`);
  for (const m of s.body.matchAll(/^####\s+(.+)$/gm)) anchors.set(anchor(m[1]!.replace(/`/g, "")), `${s.url}#${anchor(m[1]!.replace(/`/g, ""))}`);
}

/** The reader's address for a README anchor; the build stops on an anchor the README does not have. */
export function docHref(readmeAnchor: string) {
  const url = anchors.get(readmeAnchor);
  if (!url) throw Error(`The README has no heading with the anchor #${readmeAnchor}`);
  return url;
}

function resolveHref(href: string) {
  if (href.startsWith("#")) return anchors.get(href.slice(1)) ?? "/docs/";
  if (/^[a-z]+:/i.test(href)) return href;
  // A path in the repository: open it on GitHub.
  const [path, frag] = href.split("#");
  return blob(path!.replace(/^\.\//, "")) + (frag ? `#${frag}` : "");
}

// Headings carry GitHub's ids, and step down one level: the section's own title is the page's h1.
md.renderer.rules.heading_open = (tokens, i) => {
  const t = tokens[i]!;
  const text = tokens[i + 1]!.content.replace(/`/g, "");
  const level = Math.min(6, Number(t.tag.slice(1)) - 1);
  return `<h${level} id="${escape(anchor(text))}">`;
};
md.renderer.rules.heading_close = (tokens, i) => `</h${Math.min(6, Number(tokens[i]!.tag.slice(1)) - 1)}>`;
md.renderer.rules.link_open = (tokens, i, options, _env, self) => {
  const t = tokens[i]!;
  const href = String(t.attrGet("href") ?? "");
  const to = resolveHref(href);
  t.attrSet("href", to);
  t.attrSet("class", "txt");
  if (/^https?:/.test(to) && !to.startsWith("https://franken-numpy.com")) t.attrSet("rel", "noopener");
  return self.renderToken(tokens, i, options);
};
md.renderer.rules.fence = (tokens, i) => {
  const t = tokens[i]!;
  const lang = t.info.trim().split(/\s+/)[0] ?? "";
  // The block scrolls sideways when it is wider than the page, so it takes keyboard focus.
  return `<div class="code"${lang ? ` data-lang="${escape(lang)}"` : ""}><button type="button" class="copy" hidden>Copy</button><pre tabindex="0"><code>${escape(t.content)}</code></pre></div>`;
};
// A wide table scrolls sideways, so it is a focusable region, named by its number on the page and its columns.
md.renderer.rules.table_open = (tokens, i, _options, raw) => {
  const env = (raw ?? {}) as { tables?: number };
  env.tables = (env.tables ?? 0) + 1;
  const columns: string[] = [];
  for (let j = i + 1; j < tokens.length && tokens[j]!.type !== "thead_close"; j++) {
    if (tokens[j]!.type === "inline") columns.push(tokens[j]!.content.replace(/[`*]/g, "").trim());
  }
  const named = columns.filter(Boolean).join(", ");
  return `<div class="table" tabindex="0" role="region" aria-label="${escape(`Table ${env.tables}${named ? `: ${named}` : ""}`)}"><table>`;
};
md.renderer.rules.table_close = () => "</table></div>";
md.renderer.rules.image = (tokens, i) => `<span class="img-note">[image: ${escape(tokens[i]!.content)}]</span>`;

const plain = (s: string) =>
  s
    .replace(/```[\s\S]*?```/g, "")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
/** The section's first sentence-bearing paragraph; for a section that is only a table or a list, its first row or item. */
function summary(body: string) {
  const prose = body.replace(/```[\s\S]*?```/g, "");
  const blocks = prose.split(/\n\s*\n/).map((p) => p.trim());
  let para = blocks.find((p) => /^[A-Za-z*`"]/.test(p) && !/^(#|\||[-*] |\d+\.)/.test(p)) ?? "";
  if (!para) {
    // A table's first data row: the line after the |---|---| separator, not the header above it.
    const all = prose.split("\n");
    const sep = all.findIndex((l) => /^\|\s*:?-{3,}/.test(l));
    const row = sep > 0 ? all[sep + 1] : undefined;
    const item = all.find((l) => /^\s*([-*]|\d+\.)\s/.test(l));
    para = row && row.startsWith("|") ? row.split("|").map((c) => c.trim()).filter(Boolean).join(" · ") : (item ?? "").replace(/^\s*([-*]|\d+\.)\s/, "");
  }
  const text = plain(para);
  return text.length > 180 ? text.slice(0, text.lastIndexOf(" ", 176)) + "…" : text;
}
/**
 * One line per page, shorter than its first sentence: under each title in the docs index and on
 * the page's share card. Keyed by the page's address; a page without one shows its summary.
 */
export const taglines: Record<string, string> = {
  "the-problem": "Scientific Python rests on 30 years of C and Cython",
  "the-solution": "NumPy’s behavior, rebuilt from scratch in safe Rust",
  "who-this-is-for": "Who gains from it first, and why",
  "why-frankennumpy": "NumPy and FrankenNumPy, side by side",
  "quick-example": "A first program, start to finish",
  "more-worked-examples": "Stride tricks and other worked examples",
  "design-philosophy": "Parity debt, not feature cuts",
  installation: "Build the workspace on the pinned nightly",
  "api-surface": "What the crates and fnp_python expose",
  architecture: "The layers, from the user API down to dtypes",
  "workspace-and-crate-map": "Eleven crates, one job each",
  "how-it-works": "A deep dive, crate by crate",
  "algorithm-catalog": "FFT, sorting, linear algebra and the rest",
  "numerical-stability-and-precision-notes": "Compensated sums, rounding and bit-exact output",
  "determinism-guarantees": "Which results are bit-identical, and where",
  "complete-distribution-list": "Every distribution on Generator",
  "array-manipulation-toolkit": "Building, reshaping and combining arrays",
  "shared-memory-and-views": "NumPy-style views with overlap detection",
  "float-error-state-machine": "seterr, errstate and the floating-point flags",
  "error-taxonomy": "A typed error for every way a call can fail",
  "threading-and-concurrency-model": "Parallel per operation, where it measured faster",
  "versioning-and-compatibility-promises": "What stays stable from release to release",
  "reproducibility-recipe": "Bit-reproducible from a fresh checkout",
  "multi-agent-development-process": "The agent tooling behind the repository",
  "sce-invariants-in-detail": "The Stride Calculus Engine’s five contracts",
  "nan-semantics-cheat-sheet": "How each operation treats NaN",
  "memory-footprint-and-allocation-patterns": "Bytes per element, and when memory is allocated",
  "how-to-investigate-a-parity-issue": "A runbook for when the two disagree",
  "numpy-submodule-coverage-matrix": "How each numpy.* submodule is answered",
  cookbook: "Recipes for common Rust tasks",
  "migrating-from-numpy": "A checklist for moving a codebase over",
  "common-pitfalls": "What looks broken but isn’t, and the reverse",
  "reading-the-evidence-ledger": "The audit trail of every runtime decision",
  "security-model": "More than memory safety",
  "threat-model": "Each threat class, mapped to its control",
  "phase2c-extraction-packets": "Nine packets, one domain of NumPy each",
  "test-coverage": "Where the tests are, crate by crate",
  "conformance-methodology-deep-dive": "Four layers that catch different bugs",
  "ci-gate-topology": "Nine gates, from formatting to the wheel",
  "conformance-pipeline": "Capture real NumPy, then compare",
  performance: "Measured against NumPy, lever by lever",
  "artifact-durability": "RaptorQ sidecars for the evidence",
  "divergence-ledger": "Every known difference from NumPy, written down",
  fuzzing: "Fuzz crates, targets and their seed corpora",
  "parity-status": "Parity with NumPy, family by family",
  "comparison-with-other-rust-array-libraries": "ndarray, nalgebra, polars, burn and candle",
  "repository-layout": "Where everything lives",
  limitations: "Today’s scope, and what comes next",
  roadmap: "The Phase 3 streams after full surface parity",
  "anti-goals": "What FrankenNumPy deliberately is not",
  "performance-levers-applied-so-far": "Each optimization, and what it bought",
  "what-clean-room-means-here": "What was read, and what was written new",
  "f-order-vs-c-order-in-practice": "Row-major, column-major and the strides between",
  "reading-the-source-code": "Where to start in the source",
  "inspirations-and-prior-art": "The projects it learned from",
  "algorithm-references-and-citations": "The papers behind the kernels",
  glossary: "The project’s vocabulary",
  "project-timeline-at-a-glance": "Milestones in the order they landed",
  faq: "Is it a drop-in replacement? And other questions",
  "about-contributions": "How to report a bug, and how fixes land",
  license: "MIT with an OpenAI/Anthropic rider",
};

/**
 * A page's description: its summary, unless that is a lead-in cut off at its colon or a table
 * row, in which case its tagline; or a plain sentence for a section that is only code.
 */
const describe = (slug: string, heading: string, body: string) => {
  const s = summary(body);
  if (s && !/:$/.test(s) && !s.includes(" · ")) return s;
  return taglines[slug] ? `${taglines[slug]}.` : s || `${heading}, from the FrankenNumPy README.`;
};

const parts = PARTS.map(([, name]) => ({ name, pages: sections.filter((s) => s.part === name) }));
const rail = (current?: Section) =>
  `<nav class="rail part" aria-label="The docs">${parts
    .map(
      (p) =>
        `<p class="micro">${escape(p.name)}</p><ul>${p.pages
          .map((s) => `<li><a href="${s.url}"${s === current ? ' aria-current="page"' : ""}>${escape(s.heading.replace(/\s*\(.*\)$/, ""))}</a></li>`)
          .join("")}</ul>`,
    )
    .join("")}</nav>`;

export const docs = sections.map((s, i) => {
  const prev = sections[i - 1];
  const next = sections[i + 1];
  const toc = s.subs.length
    ? `<nav class="rail toc" aria-label="On this page"><p class="micro">On this page</p><ul>${s.subs
        .map((sub) => `<li><a href="#${escape(sub.id)}">${escape(sub.text)}</a></li>`)
        .join("")}</ul></nav>`
    : `<div class="rail toc"></div>`;
  const html = `<div class="reader wrap">${rail(s)}
<article class="reading" data-pagefind-body data-pagefind-meta="part:${escape(s.part)}" style="--part:${partColour[s.part] ?? "#5cc8f2"}"><p class="crumb"><a href="/docs/">Docs</a><span>/</span><b class="part">${escape(s.part)}</b><span>·</span>§${sections.indexOf(s) + 1}</p>
<h1 class="d3">${escape(s.heading)}</h1>${taglines[s.slug] ? `<p class="deck">${escape(taglines[s.slug]!)}.</p>` : ""}${
    s.subs.length
      ? `<details class="toc-m"><summary>On this page <span>${s.subs.length} sections</span></summary><ul>${s.subs
          .map((sub) => `<li><a href="#${escape(sub.id)}">${escape(sub.text)}</a></li>`)
          .join("")}</ul></details>`
      : ""
  }${md.render(s.body, {})}
<p class="source"><a class="txt" href="${repo}#${escape(anchor(s.heading))}">This section in the README on GitHub</a></p>
<nav class="turn" aria-label="Previous and next">${prev ? `<a href="${prev.url}" class="prev"><small>${icon("left")}Previous</small><b>${escape(prev.heading)}</b></a>` : "<span></span>"}${next ? `<a href="${next.url}" class="next"><small>Next${icon("right")}</small><b>${escape(next.heading)}</b></a>` : "<span></span>"}</nav></article>${toc}</div>`;
  return { url: s.url, title: s.heading, summary: describe(s.slug, s.heading, s.body), html };
});

/** Each page's place in the book, for its share card (src/stills.ts): its address, part and number. */
export const pages = sections.map((s, i) => ({ slug: s.slug, heading: s.heading, part: s.part, n: i + 1 }));
/** The names of the book's parts, in order. */
export const partNames = PARTS.map(([, name]) => name);

export const docsIndex = `<div class="docs-home wrap"><p class="kick"><span class="joint on" aria-hidden="true"></span>The README, as a book</p><h1 class="d2">Docs</h1>
<p class="lede">Every section of the FrankenNumPy README, ${sections.length} pages in ${parts.length} parts. The README in the repository is the source; these pages are rebuilt from it with each deploy. Press <kbd>/</kbd> to search them.</p>
${parts
  .map(
    (p) =>
      `<section class="shelf" style="--part:${partColour[p.name] ?? "#5cc8f2"}"><h2 class="micro">${escape(p.name)}<span>${p.pages.length} pages</span></h2><ul class="cards">${p.pages
        .map(
          (s) =>
            `<li><a class="card" href="${s.url}"><small class="n">§${sections.indexOf(s) + 1}</small><b>${escape(s.heading)}</b><span>${escape(taglines[s.slug] ?? docs[sections.indexOf(s)]!.summary)}</span></a></li>`,
        )
        .join("")}</ul></section>`,
  )
  .join("")}</div>`;

export const searchPage = `<div class="search-page wrap"><h1 class="d2">Search the docs</h1>
<form class="search-form" role="search"><label class="sr" for="query">Search the docs</label>${icon("search")}<input id="query" type="search" name="q" placeholder="A function, a crate, a term" autocomplete="off" spellcheck="false"></form>
<p id="status" class="micro" aria-live="polite"></p><div id="results" class="results"></div></div>`;

export const missing = `<div class="search-page wrap"><p class="kick"><span class="joint on" aria-hidden="true"></span>404</p><h1 class="d2">No page here.</h1><p class="lede">The address may have moved. The <a class="txt" href="/">overview</a>, the <a class="txt" href="/docs/">docs</a> and <a class="txt" href="/search/">search</a> are the places to start.</p></div>`;
