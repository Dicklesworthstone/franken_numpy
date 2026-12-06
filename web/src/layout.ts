import { best, dropin, head, headDate, oracle, version } from "./data";
import { icon } from "./parts";

export const origin = "https://franken-numpy.com";
/** Where this build is served. Link previews are fetched from here; the canonical address is always `origin`. */
export const host = process.env.SITE_ORIGIN?.replace(/\/$/, "") || origin;
export const repo = "https://github.com/Dicklesworthstone/franken_numpy";
export const blob = (path: string) => `${repo}/blob/main/${path}`;
export const pypi = "https://pypi.org/project/frankennumpy/";
export const crates = "https://crates.io/search?q=fnp-";
export const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

/** The cube's outlines, in the order the mark paints them. */
const cube = {
  top: "M16 3.5 27 9.8 16 16.1 5 9.8z",
  left: "M5 9.8 16 16.1V28.7L5 22.4z",
  right: "M27 9.8 16 16.1V28.7l11-6.3z",
  seam: "M7.6 13.6 16 18.4l8.4-4.8",
  stitch: "M9.4 12.3 9.1 16.1M12.7 14.2l-.3 3.8M19.6 14.2l.3 3.8M22.9 12.3l.3 3.8",
};

/**
 * The mark: one cell of an array drawn as an isometric cube, in NumPy's blues, with a
 * stitched seam across it. site.js lights the faces in turn while the page scrolls.
 */
export const mark = `<svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><path class="f f-top" d="${cube.top}"/><path class="f f-left" d="${cube.left}"/><path class="f f-right" d="${cube.right}"/><path class="seam" d="${cube.seam}"/><path class="stitch" d="${cube.stitch}"/></svg>`;

/** The faces' colours and the colour of a lit face, as site.css paints them (.mark .f-top, …, .mark .f.lit). */
const shade = { top: [0x8e, 0xdc, 0xfa], left: [0x4f, 0xb3, 0xe0], right: [0x4d, 0x77, 0xcf] };
const lit = [0xd7, 0xf4, 0xff];

/**
 * A lamp: the light one face of the header's mark takes, as a layer of its own that site.css adds onto the mark
 * (mix-blend-mode: plus-lighter) and fades with opacity, so the light changes without repainting the header.
 * The face is drawn red on black and everything the mark paints after it in black, so the red left in a pixel is
 * how much of the face shows there. The filter turns that into the lit colour less the face's own, with that much
 * alpha: added to the mark at full opacity, it gives exactly the mark with that face lit.
 */
function lamp(face: "top" | "left" | "right", after: ("left" | "right")[]) {
  const [r, g, b] = lit.map((c, i) => +((c - shade[face][i]!) / 255).toFixed(5));
  const later = after.map((f) => `<path stroke-opacity=".9" d="${cube[f]}"/>`).join("");
  return `<svg class="lamp" viewBox="0 0 32 32" aria-hidden="true"><filter id="lamp-${face}" x="0" y="0" width="32" height="32" filterUnits="userSpaceOnUse" color-interpolation-filters="sRGB"><feColorMatrix values="0 0 0 0 ${r} 0 0 0 0 ${g} 0 0 0 0 ${b} 1 0 0 0 0"/></filter><g filter="url(#lamp-${face})" stroke="#000" stroke-width=".6" stroke-linejoin="round" stroke-linecap="round"><rect width="32" height="32" stroke="none"/><path fill="#f00" stroke-opacity=".9" d="${cube[face]}"/>${later}<path fill="none" stroke-width="1.2" d="${cube.seam}"/><path fill="none" stroke-width="1" d="${cube.stitch}"/></g></svg>`;
}
const lamps = lamp("top", ["left", "right"]) + lamp("left", ["right"]) + lamp("right", []);

export interface Shell {
  title: string;
  path: string;
  body: string;
  description?: string;
  /** The middle of the header: the chapters of the home page, or the site's sections. */
  nav?: string;
  head?: string;
  /** A solid header from the first pixel, for pages without a hero. */
  solid?: boolean;
  /** The page's share card, with its content hash, and what it shows. */
  share: { src: string; wide?: string; alt: string };
  /** Font files that the page's figures print once they mount, beyond what the body shows (see `fonts`). */
  figureFaces?: Face[];
  version: (file: string) => string;
}

/** A file of the web fonts in site.css: one family (Inter, or JetBrains Mono as "mono"), cut to one script by unicode-range. */
export type Face = "inter-latin" | "inter-greek" | "mono-latin" | "mono-greek";

/**
 * The font files a page preloads, so that every face it uses is in hand by its first layout. Left to itself the
 * browser fetches a face only when text first needs it, and shows that text in the fallback type until it arrives.
 * Worse, while any face of a family has not loaded, text in that family counts as set with a stand-in, and when a
 * face of the family arrives Chrome lays all of that text out again ("Fonts changed"): for Inter, the whole page.
 * Every page sets Latin in both families. Greek has files of its own: a page whose body has Greek in code (JetBrains
 * Mono) or elsewhere (Inter) preloads that file as well, and so do pages whose figures print Greek. Those go after
 * the Latin files, at the same priority: with fetchpriority="low" the home page's first paint came ~330 ms later on
 * a phone-speed CPU (median of 18 loads at 4× throttle), at the default priority no later.
 */
function fonts(body: string, figures: Face[] = []) {
  // The Greek files' unicode-range, U+0370–03FF, over the text of some HTML (tags dropped).
  const greek = (html: string) => [...html.replace(/<[^>]*>/g, "")].some((c) => c.codePointAt(0)! >= 0x370 && c.codePointAt(0)! <= 0x3ff);
  const page = body.replace(/<(script|style|template)\b[^>]*>[\s\S]*?<\/\1>/g, "");
  // Code, which site.css and docs.css set in JetBrains Mono (docs bodies use no other mono markup).
  const code = /<(pre|code|kbd)\b[^>]*>[\s\S]*?<\/\1>/g;
  const faces = new Set<Face>(["inter-latin", "mono-latin"]);
  if (greek(page.replace(code, ""))) faces.add("inter-greek");
  if ((page.match(code) ?? []).some(greek)) faces.add("mono-greek");
  for (const f of figures) faces.add(f);
  return [...faces].map((f) => `<link rel="preload" href="/fonts/${f}.woff2" as="font" type="font/woff2" crossorigin>`).join("");
}

const site = (path: string) =>
  [
    ["/", "Overview"],
    ["/docs/", "Docs"],
  ]
    .map(
      ([to, label]) =>
        `<a href="${to}"${path === to || (to === "/docs/" && path.startsWith("/docs/")) ? ' aria-current="page"' : ""}><span class="joint" aria-hidden="true"></span>${label}</a>`,
    )
    .join("");

export const DESCRIPTION = `NumPy, rebuilt from scratch in memory-safe Rust. Swap one import: all ${oracle.surface.length} names in numpy.__all__ answer, ${((dropin.swapPass / dropin.numpyPass) * 100).toFixed(1)}% of NumPy's own tests pass, and Rust kernels run up to ${Math.round(best.speedup)}× faster with the same results.`;

export function shell(o: Shell) {
  const description = o.description || DESCRIPTION;
  const full = o.path === "/" ? o.title : `${o.title} · FrankenNumPy`;
  // The error page is served at whatever address was missing: it names no canonical address and asks not to be indexed.
  const where = o.path === "/404/" ? '<meta name="robots" content="noindex">' : `<link rel="canonical" href="${origin + o.path}">`;
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#03070c"><title>${escape(full)}</title><meta name="description" content="${escape(description)}">${where}<meta property="og:type" content="website"><meta property="og:site_name" content="FrankenNumPy"><meta property="og:title" content="${escape(full)}"><meta property="og:description" content="${escape(description)}"><meta property="og:url" content="${host + o.path}"><meta property="og:image" content="${host + o.share.src}"><meta property="og:image:type" content="image/jpeg"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="${escape(o.share.alt)}"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="${escape(full)}"><meta name="twitter:description" content="${escape(description)}"><meta name="twitter:image" content="${host + (o.share.wide ?? o.share.src)}"><meta name="twitter:image:alt" content="${escape(o.share.alt)}"><link rel="icon" href="/icon.svg" type="image/svg+xml"><link rel="apple-touch-icon" href="/apple-touch-icon.png">${fonts(o.body, o.figureFaces)}<link rel="stylesheet" href="${o.version("/site.css")}">${o.head ?? ""}<script type="module" src="${o.version("/site.js")}"></script></head>
<body${o.solid ? ' class="solid"' : ""}><a class="skip" href="#main">Skip to content</a><header class="top"><div class="bar"><a href="/" class="brand" aria-label="FrankenNumPy, home"><span class="cube">${mark}${lamps}</span><span>FrankenNumPy</span></a><nav class="chapters" aria-label="${o.nav ? "Chapters" : "Site"}">${o.nav ?? site(o.path)}</nav><div class="tools"><a class="find" href="/search/" data-palette aria-label="Search the docs">${icon("search")}<span>Search</span><kbd>/</kbd></a>${o.nav ? '<a class="btn sm docs-link" href="/docs/">Docs</a>' : ""}<a class="btn go sm" href="${repo}">GitHub${icon("out")}</a><details class="menu"><summary aria-label="Menu">${icon("menu")}</summary><nav aria-label="Menu">${o.nav ? o.nav + site("") : site(o.path)}<a class="btn go" href="${repo}">GitHub${icon("out")}</a></nav></details></div></div><span class="progress" aria-hidden="true"><i></i></span></header>
<main id="main">${o.body}</main>${footer}</body></html>`;
}

/** The footer's columns: a heading and its links. */
const columns: [heading: string, links: [label: string, href: string][]][] = [
  [
    "Start",
    [
      ["Installation", "/docs/installation/"],
      ["Quick example", "/docs/quick-example/"],
      ["Migrating from NumPy", "/docs/migrating-from-numpy/"],
      ["Cookbook", "/docs/cookbook/"],
    ],
  ],
  [
    "Evidence",
    [
      ["Conformance method", "/docs/conformance-methodology-deep-dive/"],
      ["Divergence ledger", "/docs/divergence-ledger/"],
      ["Performance", "/docs/performance/"],
      ["Security model", "/docs/security-model/"],
    ],
  ],
  [
    "Get it",
    [
      ["PyPI", pypi],
      ["crates.io", crates],
      ["GitHub", repo],
      ["Changelog", blob("CHANGELOG.md")],
    ],
  ],
];

/**
 * Every page's footer: the project in a line with its install command, three columns of links (where to start, the
 * evidence, where to get it), and the license and the commit the page was built from.
 */
const footer = `<footer class="end"><div class="wrap"><div class="end-top"><div class="end-brand"><a href="/" class="brand">${mark}<span>FrankenNumPy</span></a><p>NumPy, rebuilt in Rust. Same answers, checked against NumPy itself.</p><p class="end-cmd"><code>pip install frankennumpy</code><code>cargo add fnp-random</code></p></div><nav class="end-cols" aria-label="Footer">${columns
  .map(([h, links]) => `<div><h2 class="micro">${h}</h2><ul>${links.map(([label, href]) => `<li><a href="${href}">${label}</a></li>`).join("")}</ul></div>`)
  .join("")}</nav></div><div class="end-base"><span>Open source · MIT with an OpenAI/Anthropic rider · <a href="/docs/license/">License</a></span><span class="built">v${version}, built from <a href="${repo}/commit/${head}">${head}</a> (${headDate})</span></div></div></footer>`;
