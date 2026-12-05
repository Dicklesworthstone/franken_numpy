/**
 * The share cards in media/share/: one for the home page, one for every docs page, the docs index
 * and search, each drawn at 1200 × 630 for Open Graph and 1200 × 600 (`-wide`) for Twitter. The
 * art in them is the site's own figures, photographed in Chrome from the build in out/, so a card
 * shows the same lattice, table or hex dump the page does. Also renders the phone home-screen icon.
 *
 *   bun run build && bun run stills     # the cards whose markup changed, or that are missing
 *   bun run stills --all                # every card
 *   bun run stills --only=home,faq      # these cards, and their -wide twins
 *
 * A card is redrawn when its markup changes; a change to a figure alone needs --all.
 */
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { chromium, type Page } from "playwright-core";
import { best, dropin, oracle, version } from "./data";
import { docs, pages, partColour, partNames, taglines } from "./docs";
import { escape, mark } from "./layout";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
const dir = join(root, "media/share");
mkdirSync(dir, { recursive: true });
const all = process.argv.includes("--all");
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
if (!existsSync(join(out, "index.html"))) throw Error("out/ has no build: run `bun run build` first");

// The build, served on a free port, so the photographs and the fonts come from the same files that deploy.
const server = Bun.serve({
  port: 0,
  hostname: "127.0.0.1",
  fetch(req) {
    let path = join(out, decodeURIComponent(new URL(req.url).pathname));
    if (statSync(path, { throwIfNoEntry: false })?.isDirectory()) path = join(path, "index.html");
    // The cards are drawn in a page of their own, so the fonts they fetch from here are cross-origin.
    return statSync(path, { throwIfNoEntry: false })?.isFile()
      ? new Response(Bun.file(path), { headers: { "access-control-allow-origin": "*" } })
      : new Response("Not found", { status: 404 });
  },
});
const base = `http://127.0.0.1:${server.port}`;
const browser = await chromium.launch({ executablePath: chrome, headless: true });

/* ---------- The home-screen icon ---------- */
{
  const page = await browser.newPage({ viewport: { width: 180, height: 180 }, deviceScaleFactor: 1 });
  const svg = await Bun.file(join(root, "static/icon.svg")).text();
  await page.setContent(`<style>html,body{margin:0;background:#03070c}svg{width:180px;height:180px;display:block}</style>${svg}`);
  await page.screenshot({ path: join(root, "static/apple-touch-icon.png"), type: "png" });
  await page.close();
}

/* ---------- Photographs of the figures ---------- */
/** Hides the page around a figure: the fixed header, and the entrance animations. */
const QUIET = `.top,.skip,.progress{display:none!important}html{scroll-behavior:auto!important}.reveal{opacity:1!important;transform:none!important;filter:none!important}`;

interface Shot {
  path: string;
  /** The element photographed; its top-left corner, cut to at most `aspect` × its width in height. */
  sel: string;
  /** The figure that has to have mounted first, by its `data-fig` name. */
  fig?: string;
  aspect?: number;
  css?: string;
  before?: (page: Page) => Promise<void>;
}
const SHOTS: Record<string, Shot> = {
  // The hero's lattice, alone on a stage as large as the card's right half.
  lattice: {
    path: "/",
    sel: ".lattice-stage",
    fig: "lattice",
    aspect: 1,
    css: ".lattice-stage{position:fixed!important;left:0!important;top:0!important;width:940px!important;max-width:none!important;height:780px!important;aspect-ratio:auto!important;margin:0!important;z-index:99999;background:#03070c}.lattice-stage canvas{inset:0!important;height:100%!important}.lattice-key{display:none!important}",
  },
  promotion: { path: "/", sel: "#fig-promotion .promo-table", fig: "promotion" },
  scorecard: { path: "/", sel: "#fig-scorecard [data-bars]", fig: "scorecard", aspect: 0.62 },
  linalg: { path: "/", sel: "#fig-linalg .la", fig: "linalg", aspect: 0.62 },
  spectrum: { path: "/", sel: "#fig-spectrum .sp-plots", fig: "spectrum", aspect: 0.62 },
  draws: { path: "/", sel: "#fig-draws [data-hist]", fig: "draws", aspect: 0.62 },
  hostile: { path: "/", sel: "#fig-hostile .hexdump", fig: "hostile" },
  crates: { path: "/", sel: "#fig-crates .crate-map", fig: "crates" },
  suite: { path: "/", sel: "#fig-suite .fig-body", fig: "suite", aspect: 0.62 },
  gates: { path: "/", sel: "#fig-gates .fig-body", fig: "gates", aspect: 0.62 },
  routing: { path: "/", sel: "#fig-routing .fig-body", fig: "routing", aspect: 0.62 },
  rng: { path: "/", sel: "#fig-rng [data-draws]", fig: "rng", aspect: 0.62 },
  npy: { path: "/", sel: "#fig-npy .npy-dump", fig: "npy" },
  unsafe: { path: "/", sel: "#fig-unsafe .crate-bars", fig: "unsafe" },
  surface: { path: "/", sel: "#fig-surface .surface-grid", fig: "surface", aspect: 0.62 },
  layers: { path: "/", sel: "#fig-layers .fig-body", fig: "layers", aspect: 0.62 },
  // The ledger is markup with no script behind it, so it has nothing to wait for.
  ledger: { path: "/", sel: "#fig-ledger .ledger", aspect: 0.62 },
  modes: { path: "/", sel: "#fig-modes .fig-body", fig: "modes", aspect: 0.62 },
  code: { path: "/", sel: ".codetabs .codepane:not([hidden]) pre", fig: "codetabs" },
  docs: { path: "/docs/", sel: ".docs-home", aspect: 0.62 },
};
/** Art to use when a card's own picture could not be taken: the figures most likely to be there. */
const FALLBACK = ["lattice", "promotion", "scorecard", "crates", "suite", "hostile"];

const photos = new Map<string, string | null>();
/** A figure as a PNG data URL, taken once per run; null when the page no longer has it. */
async function photo(name: string): Promise<string | null> {
  if (photos.has(name)) return photos.get(name)!;
  const s = SHOTS[name];
  let found: string | null = null;
  if (s) {
    const page = await browser.newPage({ viewport: { width: 980, height: 900 }, deviceScaleFactor: 2 });
    try {
      await page.emulateMedia({ reducedMotion: "reduce" });
      await page.goto(base + s.path, { waitUntil: "networkidle" });
      await page.addStyleTag({ content: QUIET + (s.css ?? "") });
      // When a figure's inner markup has changed, its whole body is the picture.
      let el = page.locator(s.sel).first();
      if (s.fig && !(await el.count())) el = page.locator(`[data-fig="${s.fig}"] .fig-body`).first();
      if (s.fig) {
        const fig = page.locator(`[data-fig="${s.fig}"]`).first();
        await fig.scrollIntoViewIfNeeded({ timeout: 5000 });
        await page.waitForSelector(`[data-fig="${s.fig}"][data-ready]`, { timeout: 15000 });
      }
      // A stage pinned to the viewport by `css` is already in view.
      if (!s.css) await el.scrollIntoViewIfNeeded({ timeout: 5000 });
      await s.before?.(page);
      // Engines answer, tables fill in and the lattice settles; reduced motion keeps it to one frame.
      await page.evaluate(() => dispatchEvent(new Event("resize")));
      await page.waitForTimeout(1600);
      const box = (await el.boundingBox())!;
      const height = Math.min(box.height, box.width * (s.aspect ?? 0.8));
      const png = await page.screenshot({ type: "png", clip: { x: box.x, y: box.y, width: box.width, height } });
      found = `data:image/png;base64,${png.toString("base64")}`;
      // STILLS_ART=<dir> keeps the photographs, to look at what the cards are made from.
      if (process.env.STILLS_ART) writeFileSync(join(process.env.STILLS_ART, `${name}.png`), png);
    } catch (error) {
      console.warn(`No picture of ${name}: ${(error as Error).message.split("\n")[0]}`);
    }
    await page.close();
  }
  photos.set(name, found);
  return found;
}
/** The card's own art if it can be photographed, or the first fallback that can. */
async function artFor(name: string) {
  for (const n of [name, ...FALLBACK]) {
    const p = await photo(n);
    if (p) return p;
  }
  throw Error("None of the figures could be photographed: is out/ a complete build?");
}

/* ---------- What each card says ---------- */
/** Pages whose subject is one of the home page's chapters take that chapter's colour. */
const TOPIC_COLOUR: Record<string, string> = {
  "security-model": "#fb7185",
  "threat-model": "#fb7185",
  fuzzing: "#fb7185",
  performance: "#fbbf24",
  "performance-levers-applied-so-far": "#fbbf24",
  "determinism-guarantees": "#4ade80",
  "complete-distribution-list": "#4ade80",
  "reproducibility-recipe": "#4ade80",
};
/** The figure each page's card shows, by subject. Pages not listed take one in turn. */
const ART: Record<string, string> = {
  "the-problem": "hostile",
  "the-solution": "lattice",
  "who-this-is-for": "surface",
  "why-frankennumpy": "scorecard",
  "quick-example": "code",
  "more-worked-examples": "code",
  "design-philosophy": "layers",
  installation: "code",
  "api-surface": "surface",
  architecture: "crates",
  "workspace-and-crate-map": "crates",
  "how-it-works": "lattice",
  "algorithm-catalog": "spectrum",
  "numerical-stability-and-precision-notes": "linalg",
  "determinism-guarantees": "rng",
  "complete-distribution-list": "draws",
  "array-manipulation-toolkit": "lattice",
  "shared-memory-and-views": "lattice",
  "float-error-state-machine": "modes",
  "error-taxonomy": "hostile",
  "threading-and-concurrency-model": "scorecard",
  "versioning-and-compatibility-promises": "ledger",
  "reproducibility-recipe": "rng",
  "multi-agent-development-process": "suite",
  "sce-invariants-in-detail": "lattice",
  "nan-semantics-cheat-sheet": "promotion",
  "memory-footprint-and-allocation-patterns": "npy",
  "how-to-investigate-a-parity-issue": "layers",
  "numpy-submodule-coverage-matrix": "routing",
  cookbook: "code",
  "migrating-from-numpy": "surface",
  "common-pitfalls": "modes",
  "reading-the-evidence-ledger": "ledger",
  "security-model": "unsafe",
  "threat-model": "hostile",
  "phase2c-extraction-packets": "suite",
  "test-coverage": "suite",
  "conformance-methodology-deep-dive": "layers",
  "ci-gate-topology": "gates",
  "conformance-pipeline": "suite",
  performance: "scorecard",
  "artifact-durability": "npy",
  "divergence-ledger": "ledger",
  fuzzing: "hostile",
  "parity-status": "suite",
  "comparison-with-other-rust-array-libraries": "crates",
  "repository-layout": "crates",
  limitations: "linalg",
  roadmap: "crates",
  "anti-goals": "modes",
  "performance-levers-applied-so-far": "scorecard",
  "what-clean-room-means-here": "promotion",
  "f-order-vs-c-order-in-practice": "npy",
  "reading-the-source-code": "code",
  "inspirations-and-prior-art": "surface",
  "algorithm-references-and-citations": "rng",
  glossary: "promotion",
  "project-timeline-at-a-glance": "suite",
  faq: "lattice",
  "about-contributions": "unsafe",
  license: "crates",
};

interface Card {
  id: string;
  eyebrow: string;
  title: string;
  sub: string;
  /** The first pill: the page's section number, or what the page is. */
  tag: string;
  numeral: string;
  colour: string;
  art: string;
}
/** "How It Works: Per-Crate Deep Dive" → "How It Works"; "Roadmap (Phase 3 …)" → "Roadmap"; quotes curled. */
const shortTitle = (heading: string) =>
  heading
    .replace(/\s*\(.*\)\s*$/, "")
    .replace(/:.*$/, "")
    .replace(/"([^"]+)"/g, "“$1”")
    .trim();
/** The title as markup: its last word in the card's colour, and a hyphenated word never split across lines. */
const titleHtml = (title: string) =>
  escape(title)
    .replace(/(\S+)$/, "<em>$1</em>")
    .replace(/[“]?\b\w+-\w+\b[”]?/g, '<span class="k">$&</span>');
const turn = ["lattice", "promotion", "scorecard", "crates", "suite", "hostile", "rng", "npy"];
const cards: Card[] = pages.map((p, i) => {
  const sub = taglines[p.slug] ?? docs[i]!.summary.split(/(?<=[.:])\s/)[0]!.replace(/[.:]$/, "");
  return {
    id: p.slug,
    eyebrow: `Docs · ${p.part}`,
    title: shortTitle(p.heading),
    sub,
    tag: `§${p.n}`,
    numeral: String(p.n),
    colour: TOPIC_COLOUR[p.slug] ?? partColour[p.part] ?? "#5cc8f2",
    art: ART[p.slug] ?? turn[i % turn.length]!,
  };
});
cards.push(
  { id: "docs", eyebrow: "The README, as a book", title: "Docs", sub: `${pages.length} pages in ${partNames.length} parts, rebuilt from the README with each deploy`, tag: `${pages.length} pages`, numeral: "", colour: "#5cc8f2", art: "docs" },
  { id: "search", eyebrow: "Search", title: "Search the docs", sub: "Every page of the README, indexed. Press / anywhere on the site", tag: `${pages.length} pages`, numeral: "", colour: "#6f95ff", art: "surface" },
);

/* ---------- The cards ---------- */
// The chapter colours of the home page, in its order, for the line along each card's foot.
const LINE = "linear-gradient(90deg,#5cc8f2,#fbbf24 20%,#4ade80 40%,#fb7185 60%,#c4a7ff 80%,#f2884b)";
const css = `@font-face{font-family:Inter;src:url(${base}/fonts/inter-latin.woff2);font-weight:100 900}@font-face{font-family:Mono;src:url(${base}/fonts/mono-latin.woff2);font-weight:100 800}
*{box-sizing:border-box;margin:0;padding:0}body{width:1200px;overflow:hidden;background:#03070c;color:#fff;font-family:Inter;font-optical-sizing:auto;-webkit-font-smoothing:antialiased}
.card{position:relative;width:1200px;height:var(--h);overflow:hidden;background:radial-gradient(860px 600px at 86% 50%,color-mix(in srgb,var(--c) 22%,transparent),transparent 70%),radial-gradient(640px 420px at 0% 0%,color-mix(in srgb,var(--c) 10%,transparent),transparent 70%),#03070c}
.card::before{content:"";position:absolute;inset:0;background:linear-gradient(rgb(170 205 240/.04) 1px,transparent 1px) 0 0/48px 48px,linear-gradient(90deg,rgb(170 205 240/.04) 1px,transparent 1px) 0 0/48px 48px;-webkit-mask:radial-gradient(820px 560px at 78% 45%,#000,transparent 75%)}
.brand{position:absolute;left:64px;top:48px;display:flex;align-items:center;gap:14px;font-size:30px;font-weight:800;letter-spacing:-.035em;z-index:3}
.mark{width:44px;height:44px;overflow:visible;filter:drop-shadow(0 6px 18px rgb(92 200 242/.35))}.mark .f{stroke:rgb(4 9 15/.9);stroke-width:.6;stroke-linejoin:round}.mark .f-top{fill:#8edcfa}.mark .f-left{fill:#4fb3e0}.mark .f-right{fill:#4d77cf}.mark .seam,.mark .stitch{fill:none;stroke:#041019;stroke-width:1.2;stroke-linecap:round;stroke-linejoin:round}.mark .stitch{stroke-width:1}
.eyebrow{display:flex;align-items:center;gap:13px;font:600 18px/1.2 Mono;letter-spacing:.13em;text-transform:uppercase;color:var(--c)}
.eyebrow::before{content:"";flex:none;width:11px;height:11px;border-radius:50%;background:var(--c);box-shadow:0 0 0 5px color-mix(in srgb,var(--c) 22%,transparent)}
.pill{font:600 19px/1 Mono;padding:12px 17px;border-radius:13px;border:1px solid color-mix(in srgb,var(--c) 44%,transparent);background:color-mix(in srgb,var(--c) 13%,#03070c);color:color-mix(in srgb,var(--c) 55%,#fff);white-space:nowrap}
.pill.b{border-color:rgb(255 255 255/.14);background:rgb(255 255 255/.05);color:#bfccda;font-weight:500}
.line{position:absolute;inset:auto 0 0;height:7px;background:${LINE};z-index:4}
.tick{position:absolute;width:20px;height:20px;border:2px solid rgb(255 255 255/.2);z-index:3}
.tick.a{left:24px;top:24px;border-right:0;border-bottom:0}.tick.b{right:24px;top:24px;border-left:0;border-bottom:0}`;

const brand = `<div class="brand">${mark}FrankenNumPy</div>`;

/** A docs page: the part, a title as large as fits, one line under it, and its figure on a tilted panel. */
const pageCard = (c: Card, h: number) => `<div class="card" style="--c:${c.colour};--h:${h}px"><style>
.num{position:absolute;right:${c.numeral.length > 1 ? 40 : 70}px;bottom:-60px;font-size:430px;line-height:1;font-weight:800;letter-spacing:-.07em;color:transparent;-webkit-text-stroke:2px color-mix(in srgb,var(--c) 28%,transparent)}
.stage{position:absolute;right:-150px;top:${h > 615 ? 86 : 78}px;width:780px;perspective:1500px}
.shot{display:block;width:100%;border-radius:22px;padding:14px;background:linear-gradient(180deg,rgb(255 255 255/.05),transparent 40%),rgb(6 12 20/.92);border:1px solid color-mix(in srgb,var(--c) 34%,rgb(255 255 255/.1));box-shadow:0 40px 110px rgb(0 0 0/.65),0 0 0 1px rgb(0 0 0/.4),0 0 90px color-mix(in srgb,var(--c) 18%,transparent);transform:rotateY(-19deg) rotateX(7deg) rotateZ(-1.5deg);transform-origin:0 50%;-webkit-mask:linear-gradient(180deg,#000 62%,transparent 98%)}
.shot img{display:block;width:100%;height:${h > 615 ? 470 : 450}px;object-fit:${c.art === "lattice" ? "contain;object-position:40% 50%" : "cover;object-position:left top"};border-radius:12px}
.veil{position:absolute;inset:0;background:linear-gradient(90deg,#03070c 6%,rgb(3 7 12/.9) 40%,rgb(3 7 12/.25) 62%,transparent 76%),linear-gradient(0deg,rgb(3 7 12/.85),transparent 30%)}
.copy{position:absolute;left:64px;top:${h > 615 ? 124 : 118}px;bottom:${h > 615 ? 120 : 112}px;width:650px;display:flex;flex-direction:column;justify-content:center;z-index:2}.copy>*{flex:none}
h1{margin-top:22px;font-weight:800;letter-spacing:-.05em;line-height:1;text-wrap:balance;padding-bottom:.08em}
h1 em{font-style:normal;background:linear-gradient(100deg,color-mix(in srgb,var(--c) 55%,#fff),var(--c) 70%);-webkit-background-clip:text;color:transparent;padding-right:.06em;margin-right:-.06em}h1 .k{white-space:nowrap}
.sub{margin-top:18px;font-size:28px;line-height:1.32;font-weight:450;letter-spacing:-.017em;color:#c6d3e0;text-wrap:balance;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.foot{position:absolute;left:64px;bottom:${h > 615 ? 44 : 38}px;display:flex;gap:12px;z-index:3}
</style>${c.numeral ? `<span class="num">${c.numeral}</span>` : ""}<div class="stage"><div class="shot"><img src="{{art}}" alt=""></div></div><div class="veil"></div><i class="tick a"></i><i class="tick b"></i>${brand}<div class="copy"><p class="eyebrow">${escape(c.eyebrow)}</p><h1 data-fit>${titleHtml(c.title)}${/[?.!]$/.test(c.title) ? "" : "."}</h1>${c.sub ? `<p class="sub">${escape(c.sub)}</p>` : ""}</div><div class="foot"><span class="pill">${escape(c.tag)}</span><span class="pill b">NumPy, rebuilt in Rust</span><span class="pill b">franken-numpy.com</span></div><i class="line"></i></div>`;

/** Rows of a real .npy file numpy.save wrote, as a hex dump: the texture behind the home card's lattice. */
const hexRows = (() => {
  const bytes = oracle.npy_save.map((c) => c.hex).join("").match(/../g) ?? [];
  const rows: string[] = [];
  for (let r = 0; r < 24; r++) rows.push(`${(r * 16).toString(16).padStart(4, "0")}  ${bytes.slice(r * 16, r * 16 + 16).join(" ")}`);
  return rows;
})();
const names = oracle.surface.length;
const counts = [`${names} / ${names} numpy names`, `${dropin.swapPass.toLocaleString("en-US")} of ${dropin.numpyPass.toLocaleString("en-US")} NumPy tests`, `up to ${Math.round(best.speedup)}× faster`];

/** The home page: the headline, the one-line swap, three numbers, and the hero's lattice over a hex dump. */
const homeCard = (h: number) => `<div class="card" style="--c:#5cc8f2;--h:${h}px"><style>
.card{background:radial-gradient(700px 520px at 76% 52%,rgb(92 200 242/.2),transparent 70%),radial-gradient(520px 380px at 100% 0%,rgb(111 149 255/.16),transparent 70%),radial-gradient(560px 400px at 0% 0%,rgb(92 200 242/.08),transparent 70%),#03070c}
.hex{position:absolute;right:-24px;top:${h > 615 ? 22 : 14}px;font:500 17px/1.52 Mono;letter-spacing:.06em;color:rgb(142 220 250/.075);white-space:pre;-webkit-mask:radial-gradient(560px 400px at 60% 50%,#000 10%,transparent 78%)}
.art{position:absolute;right:${h > 615 ? -4 : 6}px;top:${h > 615 ? 78 : 72}px;width:${h > 615 ? 580 : 560}px;mix-blend-mode:screen;-webkit-mask:linear-gradient(90deg,transparent,#000 8%,#000 92%,transparent),linear-gradient(180deg,transparent,#000 6%,#000 92%,transparent);-webkit-mask-composite:source-in}
.veil{position:absolute;inset:0;background:linear-gradient(90deg,#03070c 4%,rgb(3 7 12/.9) 36%,rgb(3 7 12/.2) 52%,transparent 60%)}
.where{position:absolute;right:54px;top:52px;font:500 19px Mono;color:rgb(255 255 255/.86);letter-spacing:-.01em;padding:8px 15px;border:1px solid rgb(255 255 255/.16);border-radius:12px;background:rgb(3 7 12/.7);z-index:3}
.copy{position:absolute;left:64px;top:${h > 615 ? 122 : 112}px;width:640px;z-index:2}
h1{margin-top:22px;font-size:${h > 615 ? 82 : 78}px;font-weight:800;letter-spacing:-.058em;line-height:.95;text-shadow:0 6px 40px rgb(3 7 12/.8)}
h1 em{font-style:normal;background:linear-gradient(96deg,#b8eeff 0%,#5cc8f2 40%,#6f95ff 92%);-webkit-background-clip:text;color:transparent;padding:0 .06em .1em 0;margin-right:-.06em;text-shadow:none}
.swap{margin-top:${h > 615 ? 26 : 20}px;display:inline-flex;flex-direction:column;gap:5px;padding:12px 18px;border-radius:14px;border:1px solid rgb(255 255 255/.12);background:rgb(5 11 19/.82);font:500 20px/1.3 Mono;letter-spacing:-.01em}
.swap .del{color:#fb7185}.swap .del span{text-decoration:line-through;text-decoration-color:rgb(251 113 133/.7)}.swap .ins{color:#4ade80}
.foot{position:absolute;left:64px;bottom:${h > 615 ? 46 : 38}px;display:flex;gap:12px;z-index:3}
</style><pre class="hex">${hexRows.join("\n")}</pre><img class="art" src="{{art}}" alt=""><div class="veil"></div>${brand}<span class="where">franken-numpy.com</span><div class="copy"><p class="eyebrow">NumPy in Rust · v${escape(version)}</p><h1>NumPy, rebuilt<br>in Rust.<br><em>Same answers.</em></h1><div class="swap"><span class="del">− <span>import numpy as np</span></span><span class="ins">+ import fnp_python as np</span></div></div><div class="foot">${counts.map((t) => `<span class="pill">${escape(t)}</span>`).join("")}</div><i class="line"></i></div>`;

/* ---------- Drawing ---------- */
const manifestPath = join(dir, "manifest.json");
const manifest: Record<string, string> = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, "utf8")) : {};
const key = (html: string) => Bun.hash((css + html).replaceAll(base, "")).toString(16);

interface Job {
  name: string;
  height: number;
  art: string;
  html: string;
}
const jobs: Job[] = [
  { name: "home", height: 630, art: "lattice", html: homeCard(630) },
  { name: "home-wide", height: 600, art: "lattice", html: homeCard(600) },
];
for (const c of cards) {
  jobs.push({ name: c.id, height: 630, art: c.art, html: pageCard(c, 630) });
  jobs.push({ name: `${c.id}-wide`, height: 600, art: c.art, html: pageCard(c, 600) });
}
// `--only=home,cookbook` redraws just those cards (and their -wide twins), whatever the manifest says.
const only = process.argv.find((a) => a.startsWith("--only="))?.slice(7).split(",");
const due = jobs.filter((j) =>
  only ? only.includes(j.name.replace(/-wide$/, "")) : all || manifest[j.name] !== key(j.html) || !existsSync(join(dir, `${j.name}.jpg`)),
);

const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
for (const j of due) {
  const art = await artFor(j.art);
  await page.setViewportSize({ width: 1200, height: j.height });
  await page.setContent(`<!doctype html><meta charset="utf-8"><style>${css}</style>${j.html.replace("{{art}}", art)}`, { waitUntil: "load" });
  await page.evaluate(async () => {
    await document.fonts.ready;
    await Promise.all([...document.images].map((i) => i.decode()));
    // The largest title, up to three lines, that keeps its longest word whole and the whole block
    // inside its column. The column is measured top-aligned, so an overflow shows in scrollHeight.
    const t = document.querySelector<HTMLElement>("[data-fit]");
    const box = t?.parentElement;
    if (t && box) {
      box.style.justifyContent = "flex-start";
      for (let s = 116; s >= 44; s -= 2) {
        t.style.fontSize = `${s}px`;
        if (t.scrollWidth <= box.clientWidth && box.scrollHeight <= box.clientHeight && t.offsetHeight <= s * 3.3) break;
      }
      box.style.justifyContent = "";
    }
  });
  await page.screenshot({ path: join(dir, `${j.name}.jpg`), type: "jpeg", quality: j.name.startsWith("home") ? 90 : 82 });
  manifest[j.name] = key(j.html);
}
await page.close();
writeFileSync(manifestPath, JSON.stringify(Object.fromEntries(Object.entries(manifest).sort()), null, 1) + "\n");

const size = jobs.reduce((n, j) => n + statSync(join(dir, `${j.name}.jpg`)).size, 0);
console.log(`${due.length} cards drawn; ${jobs.length} in media/share, ${(size / 1e6).toFixed(1)} MB.`);
await browser.close();
server.stop(true);
