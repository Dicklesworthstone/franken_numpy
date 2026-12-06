import { escape } from "./layout";

/** The tag on a figure: `live` runs FrankenNumPy's own crates in the page, `data` draws recorded measurements, `example` is a worked example. */
export type Kind = "live" | "data" | "repo" | "example";
const KIND: Record<Kind, string> = { live: "Runs in your browser", data: "Measured data", repo: "From the repository", example: "Worked example" };

/**
 * Where the numbers in a figure come from. Every figure names its sources, so that
 * nothing on the page is a mock-up of the engine or a number without a file behind it.
 */
export type Source = "ndarray" | "dtype" | "random" | "io" | "linalg" | "ufunc" | "numpy" | "scorecard" | "lossmap" | "dropin" | "ledger" | "tree" | "readme" | "ci";
const SOURCE: Record<Source, [string, string]> = {
  ndarray: ["fnp-ndarray", "the Stride Calculus Engine crate, unchanged, compiled to WebAssembly and run in this tab"],
  dtype: ["fnp-dtype", "the dtype and promotion crate, unchanged, compiled to WebAssembly and run in this tab"],
  random: ["fnp-random", "the random-generation crate, unchanged, compiled to WebAssembly and run in this tab"],
  io: ["fnp-io", "the NPY/NPZ reader and writer, unchanged, compiled to WebAssembly and run in this tab"],
  linalg: ["fnp-linalg", "the linear-algebra crate, unchanged, compiled to WebAssembly and run in this tab"],
  ufunc: ["fnp-ufunc", "the array-engine crate, unchanged, compiled to WebAssembly and run in this tab"],
  numpy: ["NumPy 2.4.3", "NumPy's own answers, recorded from NumPy 2.4.3 on Linux x86-64 by src/oracle/capture.py and shipped with this page"],
  scorecard: ["perf scorecard", "artifacts/perf-scorecard-2026-10-08.json: both libraries timed in one process, with an A/A null"],
  lossmap: ["loss map", "artifacts/loss-map-2026-10-08-*.json: every function FrankenNumPy implements, timed against NumPy"],
  dropin: ["drop-in run", "artifacts/dropin-numpy-suite-2026-10-08.json: NumPy's own test suite with fnp_python swapped in"],
  ledger: ["DIVERGENCES.md", "docs/DIVERGENCES.md, the project's only divergence ledger, read when this page was built"],
  tree: ["source tree", "counted from crates/ in the repository when this page was built"],
  readme: ["README", "as the README documents it"],
  ci: [".github/workflows", "the CI gate topology, read from ci.yml"],
};

export const icon = (name: keyof typeof ICONS) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
export const ICONS = {
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  right: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  left: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  out: '<path d="M8 6h10v10M18 6 6 18"/>',
  menu: '<path d="M4 8h16M4 16h16"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  cross: '<path d="M6 6l12 12M18 6 6 18"/>',
  star: '<path d="m12 3.6 2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
  redo: '<path d="M4 12a8 8 0 1 0 2.6-5.9M4 4v5h5"/>',
  shuffle: '<path d="M4 7h3.5c4.5 0 4.5 10 9 10H20M4 17h3.5c1.6 0 2.6-1.3 3.4-3M13.1 10c.8-1.7 1.8-3 3.4-3H20M17 4l3 3-3 3M17 14l3 3-3 3"/>',
  file: '<path d="M6 3h9l4 4v14H6zM15 3v4h4M9 12h7M9 16h7"/>',
  shield: '<path d="M12 3 4 6v6c0 4.5 3.4 8 8 9 4.6-1 8-4.5 8-9V6z"/><path d="m8.8 12.2 2.2 2.2 4.4-4.6"/>',
  bolt: '<path d="m13 2-7 11h5l-1 9 8-12h-5.5z"/>',
  cube: '<path d="M12 3 20 7.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5 12 12l8-4.5M12 12v9"/>',
  python: '<path d="M12 3c-4 0-4 1.6-4 3v2h4v1H6c-2 0-3 1.4-3 4s1 4 3 4h2v-2.6c0-1.6 1.2-2.4 2.6-2.4h3.8c1.4 0 2.6-1 2.6-2.4V6c0-1.6-1.6-3-6-3z"/><path d="M12 21c4 0 4-1.6 4-3v-2h-4v-1h6c2 0 3-1.4 3-4s-1-4-3-4h-2"/><circle cx="10" cy="5.6" r=".6"/><circle cx="14" cy="18.4" r=".6"/>',
  crab: '<path d="M7 14c0-3 2.2-5 5-5s5 2 5 5-2.2 4-5 4-5-1-5-4z"/><path d="M5 9 3.5 6.5M5 9 7.5 7.5M19 9l1.5-2.5M19 9l-2.5-1.5M7 15l-3 1.5M17 15l3 1.5M8.5 17.5 7 20M15.5 17.5 17 20"/>',
  scale: '<path d="M12 4v16M5 20h14M6 8h12M6 8l-3 6a3 3 0 0 0 6 0zM18 8l-3 6a3 3 0 0 0 6 0z"/>',
  gauge: '<path d="M4 18a8 8 0 1 1 16 0"/><path d="m12 18 4-6"/>',
  ledger: '<path d="M5 4h14v16H5zM9 4v16M12 8h4M12 12h4M12 16h4"/>',
} as const;

/** A heading with one phrase picked out: `Same seed, *same bits*.` */
export const title = (s: string) => escape(s).replace(/\*(.+?)\*/g, '<em class="g">$1</em>');

/** Inline copy: `code`, **bold** and [links](url). The text is ours, and is escaped all the same. */
/**
 * Powers of two and the like, 2^64, set as 2<sup>64</sup> (the fonts carry no superscript digits
 * past ³), with hidden words so a screen reader does not read "264". figures/lib.ts has the same.
 */
export const powers = (html: string) => html.replace(/(\d)\^(\d+)/g, '$1<span class="sr"> to the power </span><sup>$2</sup>');

export const copy = (s: string) =>
  powers(escape(s))
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(.+?)\]\((.+?)\)/g, (_, text, to) => `<a class="txt" href="${to}">${text}</a>`);

export interface Chapter {
  id: string;
  number: string;
  label: string;
  short: string;
  colour: string;
  title: string;
  thesis: string;
  /** The chapter's sections, each with the number it stands on: the opener's three tiles link to them. */
  sections: [id: string, label: string, value: string, caption: string][];
  /** The opener's picture of the chapter's evidence, drawn from data when the page is built (openers.ts). */
  art?: string;
}

/**
 * A number that rolls up to its value once, the hero's `.odo` in a shorter form for the opener tiles: each digit is an
 * `<i>`, a column of 0–9 that CSS slides to the digit (home.css `.odo-t`), so only a transform moves and nothing is laid
 * out again; each run of other characters is a `<b>`. The digits are drawn by CSS, so the text a reader copies or a
 * screen reader reads is the plain number beside them. Spaces are no-break spaces, which a box keeps. A value with
 * no digits, or with a raised power, keeps its plain form.
 */
export const odo = (text: string) =>
  text.includes("^") || !/\d/.test(text)
    ? powers(escape(text))
    : `<span class="odo-t" aria-hidden="true">${text
        .match(/\d|\D+/g)!
        .map((p) => (/\d/.test(p) ? `<i style="--d:${p}"></i>` : `<b>${escape(p).replaceAll(" ", "&nbsp;")}</b>`))
        .join("")}</span><span class="sr">${escape(text)}</span>`;

/**
 * A chapter's opener: its number, title and thesis, its picture (on the right from 1000 px, under the tiles below
 * that), and three tiles, one per section, each the number that section stands on, rolling up the first time the
 * tiles are seen (home.css). The chapter's number stands large behind the picture.
 */
export const chapterOpen = (c: Chapter) => `
<div class="chapter" data-chapter="${c.id}" style="--chapter:${c.colour}">
<section class="opener" aria-labelledby="${c.id}-title"><div class="wrap op-grid${c.art ? "" : " bare"}" id="${c.id}">
<div class="op-copy reveal"><p class="kick"><span class="joint on" aria-hidden="true"></span><span class="num">${c.number}</span>${escape(c.label)}</p>
<h2 class="d2" id="${c.id}-title">${title(c.title)}</h2><p class="lede">${copy(c.thesis)}</p></div>
${c.art ? `<div class="op-side reveal" data-num="${c.number}">${c.art}</div>` : ""}
<ul class="opener-facts reveal">${c.sections
  .map(
    ([id, label, value, caption]) =>
      `<li><a href="#${id}"><span class="of-name">${escape(label)}${icon("down")}</span><b>${odo(value)}</b><span class="of-cap">${copy(caption)}</span></a></li>`,
  )
  .join("")}</ul></div></section>`;
export const chapterClose = "</div>";

export function section(o: {
  id: string;
  eyebrow: string;
  title: string;
  kicker?: string;
  /** A link into the docs or the repository: what it says, and where it goes. */
  more?: [text: string, href: string];
  body: string;
  layout?: "wide" | "split";
}) {
  const head = `<p class="kick small"><span class="joint on" aria-hidden="true"></span>${escape(o.eyebrow)}</p><h3 class="d3" id="${o.id}-title">${title(o.title)}</h3>`;
  const more = o.more ? `<a class="more" href="${o.more[1]}">${escape(o.more[0])}${icon("right")}</a>` : "";
  const kicker = o.kicker ? `<p class="kicker">${copy(o.kicker)}</p>` : "";
  return o.layout === "split"
    ? `<section class="sec split" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap split-grid"><div class="sec-head reveal">${head}${kicker}${more}</div><div class="sec-body">${o.body}</div></div></section>`
    : `<section class="sec" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap"><div class="sec-head wide reveal"><div>${head}${kicker}</div>${more}</div><div class="sec-body">${o.body}</div></div></section>`;
}

const SHORT: Record<Kind, string> = { live: "Live", data: "Measured", repo: "Repository", example: "Example" };
/**
 * The figure's tags as one chip, which a phone shows in place of the separate ones (home.css): "Live · fnp-random vs
 * NumPy 2.4.3". It says the same things, with every source's description in its title.
 */
function oneTag(kind: Kind | undefined, source: Source[]) {
  if (!kind && !source.length) return "";
  const names = source.map((s) => SOURCE[s][0]);
  const ours = source.filter((s) => s !== "numpy").map((s) => SOURCE[s][0]);
  const what = kind === "live" && source.includes("numpy") && ours.length ? `${ours.join(" · ")} vs ${SOURCE.numpy[0]}` : names.join(" · ");
  const text = [kind ? SHORT[kind] : "", what].filter(Boolean).join(" · ");
  const title = source.map((s) => `${SOURCE[s][0]}: ${SOURCE[s][1]}`).join("; ");
  return `<span class="tag-one${kind ? ` ${kind}` : ""}"${title ? ` title="${escape(title)}"` : ""}>${escape(text)}</span>`;
}

/** Words in a line of copy, as a reader counts them: markup and `code` and **bold** marks aside. */
const wordCount = (s: string) => s.replace(/<[^>]*>|[`*]/g, " ").split(/\s+/).filter(Boolean).length;

/**
 * A figure, result first. Its header states what the figure shows, worked out from the data (`*24* operations beat
 * NumPy · best *201×*`, the starred parts in the chapter's colour), with a hint of what to do with it in a few words,
 * and where its numbers come from. Its foot is a caption of at most 12 words, the method as short chips, and the whole
 * method in a "How we measured" disclosure that starts closed: the figure's height is final with it closed, and it
 * opens only on a reader's click.
 */
export function figure(o: {
  name: string;
  /** What the figure shows, computed from the data the figure draws: never a typed number. */
  result: string;
  /** What to do with it, in a few playful words: "Race your browser." */
  hint: string;
  kind?: Kind;
  source?: Source[];
  /** The footnote: at most 12 words. */
  caption?: string;
  /** How the numbers were made, as a few short chips. */
  chips?: string[];
  /** The method in full, every fact the footnote used to carry: inside the closed disclosure. */
  how?: string;
  body: string;
  className?: string;
}) {
  if (o.caption && wordCount(o.caption) > 12) throw Error(`The ${o.name} figure's caption has ${wordCount(o.caption)} words; a caption has at most 12`);
  const sources = (o.source ?? [])
    .map((s) => `<span class="src" title="${escape(SOURCE[s][1])}"><i></i>${escape(SOURCE[s][0])}</span>`)
    .join("");
  const chips = o.chips?.length ? `<ul class="fig-chips" aria-label="Method">${o.chips.map((c) => `<li>${powers(escape(c))}</li>`).join("")}</ul>` : "";
  const how = o.how ? `<details class="fig-how"><summary>How we measured</summary><p class="fig-how-body">${copy(o.how)}</p></details>` : "";
  const foot = o.caption || chips || how ? `\n<figcaption class="fig-foot">${o.caption ? `<p class="cap">${copy(o.caption)}</p>` : ""}${chips}${how}</figcaption>` : "";
  return `<figure class="fig reveal ${o.className ?? ""}" id="fig-${o.name}" data-fig="${o.name}">
<header class="fig-head"><div class="fig-lead"><p class="result">${powers(title(o.result)).replace(/`(.+?)`/g, "<code>$1</code>")}</p><p class="hint">${escape(o.hint)}</p></div><div class="fig-tags">${sources}${o.kind ? `<span class="tagged ${o.kind}">${KIND[o.kind]}</span>` : ""}${oneTag(o.kind, o.source ?? [])}</div></header>
<div class="fig-body">${o.body}</div>${foot}</figure>`;
}

export const seg = (name: string, label: string, options: [value: string, text: string][], on: string) =>
  `<div class="seg" role="group" aria-label="${escape(label)}" data-seg="${name}">${options
    .map(([v, text]) => `<button type="button" data-v="${escape(v)}" aria-pressed="${v === on}">${escape(text)}</button>`)
    .join("")}</div>`;

export const select = (name: string, label: string, options: [value: string, text: string][], on: string) =>
  `<label class="pick" data-pick="${name}"><span>${escape(label)}</span><select aria-label="${escape(label)}">${options
    .map(([v, text]) => `<option value="${escape(v)}"${v === on ? " selected" : ""}>${escape(text)}</option>`)
    .join("")}</select></label>`;

export const toggle = (name: string, label: string, on = false) =>
  `<button type="button" class="toggle" data-toggle="${name}" aria-pressed="${on}"><i></i>${escape(label)}</button>`;

export const read = (name: string, label: string, value: string, note = "") =>
  `<div class="read" data-read="${name}"><small>${escape(label)}</small><b>${escape(value)}</b><span>${escape(note)}</span></div>`;

const VOID = new Set(["area", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"]);
/**
 * Marks markup that a figure's script writes, written here by the build so the figure has its final height before
 * the script runs (home.css): the attribute goes on each top-level element, and top-level text is put in a span that
 * carries it. With `lean`, the attributes that only name, describe or give a role (aria-label, title, role) are left
 * out: a frame is never seen or read, and the script writes its own.
 */
export function mark(html: string, attr: "data-js" | "data-nojs" | "data-frame", lean = false) {
  let out = "";
  let depth = 0;
  for (let i = 0; i < html.length; ) {
    if (html[i] !== "<") {
      const end = html.includes("<", i) ? html.indexOf("<", i) : html.length;
      const text = html.slice(i, end);
      out += depth === 0 && text.trim() ? `<span ${attr}>${text}</span>` : text;
      i = end;
      continue;
    }
    // The tag runs to its closing bracket, past any quoted attribute value (this markup escapes < and > in them).
    let j = i + 1;
    let quote = "";
    while (j < html.length && (quote || html[j] !== ">")) {
      if (quote) quote = html[j] === quote ? "" : quote;
      else if (html[j] === '"' || html[j] === "'") quote = html[j]!;
      j++;
    }
    let tag = html.slice(i, j + 1);
    i = j + 1;
    if (lean) tag = tag.replace(/ (?:aria-label|title|role)="[^"]*"/g, "");
    if (tag.startsWith("</")) {
      depth--;
      out += tag;
      continue;
    }
    const name = /^<([a-zA-Z][\w-]*)/.exec(tag)?.[1]?.toLowerCase() ?? "";
    out += depth === 0 ? tag.replace(/^<[\w-]+/, (open) => `${open} ${attr}`) : tag;
    if (!VOID.has(name) && !tag.endsWith("/>")) depth++;
  }
  return out;
}

/** Embeds data for a figure's script in its markup, so the figure needs no second request. */
export const embed = (name: string, data: unknown) =>
  `<script type="application/json" data-embed="${name}">${JSON.stringify(data).replaceAll("<", "\\u003c")}</script>`;

export const grouped = (n: number) => n.toLocaleString("en-US");
