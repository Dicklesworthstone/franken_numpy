import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import * as data from "./data";
import { docs, docsIndex, missing, searchPage } from "./docs";
import { home, homeNav } from "./home";
import { DESCRIPTION, origin, shell, type Shell } from "./layout";
import { fingerprintOracle } from "./verified";

const root = resolve(import.meta.dir, "..");
const out = resolve(root, process.env.OUT_DIR ?? "out");
rmSync(out, { recursive: true, force: true });

function emit(path: string, bytes: string | Uint8Array) {
  const dest = join(out, path);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, bytes);
}
const hash = (bytes: string | Uint8Array) => Bun.hash(bytes).toString(16).padStart(16, "0").slice(0, 10);

/* ---------- The engine ---------- */
// Built by `bun run wasm` (engine/build.sh); content-hashed so that a deploy never mixes two versions.
const engineFile = join(root, "engine/dist/fnp-web.wasm");
if (!existsSync(engineFile)) throw Error(`${engineFile} is missing: run \`bun run wasm\` first.`);
const engineBytes = readFileSync(engineFile);
const engineUrl = `/wasm/fnp-web.${hash(engineBytes)}.wasm`;
emit(engineUrl, engineBytes);

/* ---------- Data the figures fetch when they come near ---------- */
/** Writes a JSON file under /data/ with its content hash in its name, and returns its address. */
function dataFile(name: string, value: unknown) {
  const text = JSON.stringify(value);
  const url = `/data/${name}.${hash(text)}.json`;
  emit(url, text);
  return url;
}
const urls = {
  engine: engineUrl,
  rng: dataFile("rng", data.oracle.rng),
  surface: dataFile("surface", data.oracle.surface.map((s) => [s.name, s.kind, data.tiers[s.name]!])),
  npy: dataFile("npy", data.oracle.npy_save),
  hostile: dataFile("hostile", data.oracle.hostile),
  // The rest of what the hero's console checks (client/verify.ts) beside the three files above.
  extra: dataFile("verify", { numpy: data.oracle.captured_with.numpy, promotion: data.oracle.promotion, hist: data.oracle.hist }),
  // NumPy's SHA-256 of a million draws for each bit generator and method the fingerprint figure offers.
  fingerprint: dataFile("fingerprint", fingerprintOracle),
};
export type Urls = typeof urls;

/* ---------- Styles ---------- */
// The shared components, then one file per chapter or figure, so that each can be written on its own.
const styles = join(root, "src/styles");
const css = [
  readFileSync(join(root, "static/home.css"), "utf8"),
  ...(existsSync(styles) ? readdirSync(styles) : [])
    .filter((f) => f.endsWith(".css"))
    .sort()
    .map((f) => `/* ---------- ${f} ---------- */\n` + readFileSync(join(styles, f), "utf8")),
].join("\n");
const homeCss = `/home.${hash(css)}.css`;
emit(homeCss, css);
const docsCssText = readFileSync(join(root, "static/docs.css"), "utf8");
const docsCss = `/docs.${hash(docsCssText)}.css`;
emit(docsCss, docsCssText);

const versions = new Map<string, string>();
/** A static file's address, with its content hash. */
function asset(file: string) {
  if (!versions.has(file)) versions.set(file, `${file}?v=${hash(readFileSync(join(root, "static", file)))}`);
  return versions.get(file)!;
}

/* ---------- Scripts ---------- */
// Every module in src/figures/ draws the figure of the same name, except lib.ts and files starting with _.
const figureDir = join(root, "src/figures");
const figureNames = readdirSync(figureDir)
  .filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts") && !f.startsWith("_") && f !== "lib.ts")
  .map((f) => f.slice(0, -3))
  .sort();
const figuresModule = `export const figures = {\n${figureNames
  .map((n) => `  ${JSON.stringify(n)}: () => import(${JSON.stringify(join(figureDir, `${n}.ts`))}),`)
  .join("\n")}\n};\n`;
// Long work runs in dedicated workers: plain scripts of their own, content-hashed like the figures, whose
// addresses the page gets at build time and starts only when a figure needs them.
async function workerScript(entry: string, what: string) {
  const built = await Bun.build({
    entrypoints: [join(root, entry)],
    target: "browser",
    format: "iife",
    minify: true,
    naming: { entry: "[name]-[hash].[ext]" },
  });
  if (!built.success) throw new AggregateError(built.logs, `${what} did not bundle`);
  const file = built.outputs[0]!;
  const url = `/assets/${file.path.replace(/^\.?\//, "")}`;
  emit(url, new Uint8Array(await file.arrayBuffer()));
  return url;
}
// The engine (FNP_WEB_WORKER), the browser's lane of the sorting race (FNP_SORT_WORKER), and the hero's scene, which
// draws on its own thread (FNP_HERO_WORKER).
const workerUrl = await workerScript("src/client/engine-worker.ts", "The engine's worker");
const sortWorkerUrl = await workerScript("src/client/browser-sort-worker.ts", "The race's worker");
const heroWorkerUrl = await workerScript("src/client/hero-worker.ts", "The hero's worker");
const bundle = await Bun.build({
  plugins: [
    {
      name: "figures",
      setup(b) {
        b.onResolve({ filter: /^virtual:figures$/ }, () => ({ path: "virtual:figures", namespace: "figures" }));
        b.onLoad({ filter: /.*/, namespace: "figures" }, () => ({ contents: figuresModule, loader: "js" }));
      },
    },
  ],
  entrypoints: [join(root, "src/client/home.ts")],
  target: "browser",
  format: "esm",
  splitting: true,
  minify: true,
  naming: { entry: "[name]-[hash].[ext]", chunk: "[name]-[hash].[ext]" },
  define: {
    FNP_WEB_WASM: JSON.stringify(engineUrl),
    FNP_WEB_WORKER: JSON.stringify(workerUrl),
    FNP_SORT_WORKER: JSON.stringify(sortWorkerUrl),
    FNP_HERO_WORKER: JSON.stringify(heroWorkerUrl),
  },
});
if (!bundle.success) throw new AggregateError(bundle.logs, "The figures did not bundle");
let client = "";
for (const file of bundle.outputs) {
  const path = `/assets/${file.path.replace(/^\.?\//, "")}`;
  if (file.kind === "entry-point") client = path;
  emit(path, new Uint8Array(await file.arrayBuffer()));
}

/* ---------- Pages ---------- */
function share(name: string, alt: string): Shell["share"] {
  const file = (n: string) => {
    const path = `/media/share/${n}.jpg`;
    const disk = join(root, path);
    return existsSync(disk) ? `${path}?v=${hash(readFileSync(disk))}` : undefined;
  };
  return { src: file(name) ?? file("home") ?? "/media/share/home.jpg", wide: file(`${name}-wide`) ?? file("home-wide"), alt };
}
const HOME_ALT =
  "An isometric lattice of array cells broadcasting a 4 by 1 array against a length-3 row, beside the headline: NumPy, rebuilt in Rust. Same answers.";
// On a load of a link to a part of the home page (/#ledger), the first paint waits until the page is parsed: the
// browser scrolls to the target only when parsing ends, so an earlier paint shows the top of the page and then jumps.
// `#fnp-parsed` names no element, so the wait ends when parsing does. Browsers without `rel=expect` paint as before.
// The same on a reload or a return to the page that was left scrolled down, and there the block being read is put back
// in place (from what home.ts kept on leaving: its Place and blocks()) as soon as the page is parsed, in the same task,
// before anything is painted: home.ts runs only once its file has come, which may be a frame or two later, and until
// then the page would show its top. home.ts then holds the block there while the figures start.
const js = `<script>document.documentElement.classList.add("js");(function(){var p,d=document;try{p=performance.getEntriesByType("navigation")[0].type!=="navigate"&&JSON.parse(sessionStorage.getItem("fnp-place:"+history.state.fnpEntry))}catch(e){}p=p&&p[5]&&p;if(!p&&location.hash.length<2)return;var l=d.createElement("link");l.rel="expect";l.href="#fnp-parsed";l.setAttribute("blocking","render");d.head.append(l);if(p)d.addEventListener("readystatechange",function(){try{for(var s=d.querySelectorAll("link[rel=stylesheet]"),i=0;i<s.length;i++)if(!s[i].sheet)return;var b=[],n,y;d.querySelectorAll("main, body > footer").forEach(function(r){var w=d.createTreeWalker(r,1,{acceptNode:function(n){return n.parentElement.hasAttribute("data-fig")?2:1}});while(n=w.nextNode())b.push(n)});n=b[p[0]];if(b.length!==p[2]||!n||n.tagName!==p[3]||p[6]&&!(n=d.getElementById(p[6])))return scrollTo({top:p[4],behavior:"instant"});y=n.getBoundingClientRect().top-p[1];scrollTo({top:scrollY+y,behavior:"instant"})}catch(e){}},{once:true})})()</script>`;
const homeHead = `${js}<link rel="stylesheet" href="${homeCss}"><link rel="modulepreload" href="${client}"><link rel="preload" href="${engineUrl}" as="fetch" type="application/wasm" crossorigin><script type="module" src="${client}" onerror="document.documentElement.classList.remove('js')"></script>`;
const docsHead = `<link rel="stylesheet" href="${docsCss}">`;
const page = (o: Omit<Shell, "version">) => emit(`${o.path}index.html`, shell({ ...o, version: asset }));

page({
  path: "/",
  title: "FrankenNumPy · NumPy, rebuilt in Rust",
  description: DESCRIPTION,
  share: share("home", HOME_ALT),
  nav: homeNav,
  head: homeHead,
  body: home(urls),
  // The linear-algebra figure's readout prints σ₁ / σ₂ in Inter.
  figureFaces: ["inter-greek"],
});
for (const d of docs) {
  page({
    path: d.url,
    title: d.title,
    description: d.summary,
    // Each page has its own card (src/stills.ts), named by the page's address.
    share: share(d.url.split("/")[2]!, `${d.title}: a page of the FrankenNumPy docs, on a card with one of the site’s figures.`),
    head: docsHead,
    solid: true,
    body: d.html,
  });
}
page({ path: "/docs/", title: "Docs", description: `The FrankenNumPy handbook: installation, architecture, guarantees and evidence, in ${docs.length} searchable pages.`, share: share("docs", "The FrankenNumPy README, set as a book."), head: docsHead, solid: true, body: docsIndex });
page({ path: "/search/", title: "Search the docs", share: share("search", "Search the FrankenNumPy docs."), head: docsHead, solid: true, body: searchPage });
emit("404.html", shell({ path: "/404/", title: "Page not found", share: share("home", HOME_ALT), head: docsHead, solid: true, body: missing, version: asset }));

/* ---------- Files ---------- */
cpSync(join(root, "static"), out, { recursive: true, filter: (f) => !/home\.css$|docs\.css$/.test(f) });
if (existsSync(join(root, "media"))) cpSync(join(root, "media"), join(out, "media"), { recursive: true });
for (const [font, pkg, file] of [
  ["inter-latin", "inter", "inter-latin-opsz-normal"],
  ["inter-greek", "inter", "inter-greek-opsz-normal"],
  ["mono-latin", "jetbrains-mono", "jetbrains-mono-latin-wght-normal"],
  ["mono-greek", "jetbrains-mono", "jetbrains-mono-greek-wght-normal"],
] as const) {
  const dir = join(root, "node_modules/@fontsource-variable", pkg);
  emit(`fonts/${font}.woff2`, readFileSync(join(dir, "files", `${file}.woff2`)));
  if (!existsSync(join(out, `fonts/${pkg}-license.txt`))) emit(`fonts/${pkg}-license.txt`, readFileSync(join(dir, "LICENSE")));
}
emit(
  "sitemap.xml",
  `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${["/", "/docs/", ...docs.map((d) => d.url)]
    .map((p) => `<url><loc>${origin}${p}</loc></url>`)
    .join("")}</urlset>`,
);
emit("robots.txt", `User-agent: *\nAllow: /\nSitemap: ${origin}/sitemap.xml\n`);
// Cache lifetimes are set by worker.js, only on found files: a _headers file would also mark 404s immutable.
console.log(
  `Built FrankenNumPy ${data.version} at ${data.head}: ${figureNames.length} figures, ${docs.length} docs pages, engine ${engineBytes.length} bytes.`,
);
