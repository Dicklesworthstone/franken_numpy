/**
 * The workspace as a dependency map: eleven crates in four layers, each depending only on
 * crates below it. Picking one lights what it uses and what uses it.
 */
import { $, $$, embedded, escape, quietUntilUsed } from "./lib";

interface Crate {
  name: string;
  lines: number;
  tests: number;
  pubFns: number;
  safe: boolean;
  deps: string[];
  role: string;
}

const LAYERS: [title: string, names: string[]][] = [
  ["The Python module and the NumPy oracle", ["fnp-python", "fnp-conformance"]],
  ["The array engine", ["fnp-ufunc"]],
  ["Iteration, I/O, linear algebra, random", ["fnp-iter", "fnp-io", "fnp-linalg", "fnp-random"]],
  ["Foundations", ["fnp-dtype", "fnp-ndarray", "fnp-random-core", "fnp-runtime"]],
];
const SVG = "http://www.w3.org/2000/svg";
const k = (n: number) => (n >= 10_000 ? `${Math.round(n / 1000)}k` : n.toLocaleString("en-US"));
const COPY = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg>`;
const CHECK = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>`;

export default function mount(root: HTMLElement) {
  const crates = embedded<Crate[]>(root, "crates");
  const byName = new Map(crates.map((c) => [c.name, c]));
  const map = $(root, "[data-map]");
  const card = $(root, "[data-card]");
  quietUntilUsed(root, card);
  const usedBy = (name: string) => crates.filter((c) => c.deps.includes(name)).map((c) => c.name);

  map.innerHTML = `<svg class="crate-lines" aria-hidden="true"></svg>${LAYERS.map(
    ([title, names]) =>
      `<div class="crate-layer"><p class="micro">${escape(title)}</p><div class="crate-row">${names
        .map((n) => {
          const c = byName.get(n)!;
          return `<button type="button" class="crate-tile${c.safe ? "" : " boundary"}" data-crate="${n}" aria-pressed="false"><b>${n}</b><span class="meta"><span class="num">${k(c.lines)}</span> lines · <span class="num">${k(c.tests)}</span> tests</span><span class="rel" aria-hidden="true"></span></button>`;
        })
        .join("")}</div></div>`,
  ).join("")}`;
  const svg = $<SVGSVGElement>(map, "svg");
  const tiles = $$<HTMLButtonElement>(map, ".crate-tile");
  let current = "fnp-ndarray";
  const stacked = matchMedia("(max-width: 719px)");

  function lines() {
    // Everything is measured before the first write: a tile measured after a line is appended would cost
    // a forced layout per line. The lines are absolutely placed, so writing them moves no tile.
    const box = map.getBoundingClientRect();
    // On a narrow screen the tiles stack as a list (rust.css) and there are no lines to draw.
    // The breakpoint is the viewport's, not the map's: beside the card on a wide screen the map is narrower.
    const at = stacked.matches ? undefined : new Map(tiles.map((t) => [t.dataset.crate!, t.getBoundingClientRect()]));
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    svg.replaceChildren();
    if (!at) return;
    const ordered = crates.flatMap((c) => c.deps.map((d) => [c.name, d] as const));
    const lit = (a: string, b: string) => a === current || b === current;
    for (const [from, to] of [...ordered.filter(([a, b]) => !lit(a, b)), ...ordered.filter(([a, b]) => lit(a, b))]) {
      const a = at.get(from)!;
      const b = at.get(to)!;
      const x1 = a.left + a.width / 2 - box.left;
      const y1 = a.bottom - box.top;
      const x2 = b.left + b.width / 2 - box.left;
      const y2 = b.top - box.top;
      const mid = (y1 + y2) / 2;
      const p = document.createElementNS(SVG, "path");
      p.setAttribute("d", `M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}`);
      p.setAttribute("class", from === current ? "uses" : to === current ? "usedby" : "");
      svg.append(p);
    }
  }

  function select(name: string) {
    current = name;
    const c = byName.get(name)!;
    const deps = new Set(c.deps);
    const users = new Set(usedBy(name));
    for (const t of tiles) {
      const n = t.dataset.crate!;
      t.setAttribute("aria-pressed", String(n === name));
      t.dataset.state = n === name ? "on" : deps.has(n) ? "dep" : users.has(n) ? "user" : "";
      $(t, ".rel").textContent = deps.has(n) ? "used by it" : users.has(n) ? "uses it" : "";
    }
    const install = name === "fnp-python" ? "pip install frankennumpy" : `cargo add ${name}`;
    const users2 = [...users];
    card.innerHTML = `<p class="micro">${c.safe ? "#![forbid(unsafe_code)]" : "The PyO3 boundary"}</p><h4>${escape(name)}</h4><p class="role">${escape(c.role)}.</p>
<dl class="crate-stats"><div><dt>Lines</dt><dd class="num">${c.lines.toLocaleString("en-US")}</dd></div><div><dt>Tests</dt><dd class="num">${c.tests.toLocaleString("en-US")}</dd></div><div><dt>Public fns</dt><dd class="num">${c.pubFns.toLocaleString("en-US")}</dd></div></dl>
<p class="links-to"><span>Uses</span> ${c.deps.length ? c.deps.map((d) => `<code>${d}</code>`).join(" ") : "no other fnp crate"}</p>
<p class="links-to"><span>Used by</span> ${users2.length ? users2.map((d) => `<code>${d}</code>`).join(" ") : "no other fnp crate"}</p>
<p class="safety">${
      c.safe
        ? "No unsafe code: the crate declares <code>#![forbid(unsafe_code)]</code>, and a hygiene test keeps it that way."
        : "Holds the workspace’s audited unsafe: borrowed views of NumPy buffers, unchecked indexing in a few kernels and the libm declarations, each with a <code>SAFETY</code> comment."
    }</p>
<div class="install-chip"><span>${escape(install)}</span><button type="button" class="copy-btn" data-copy="${escape(install)}" aria-label="Copy ${escape(install)}"><span class="cp">${COPY}</span><span class="ok">${CHECK}</span></button></div>
<p class="crate-links"><a class="txt" href="https://crates.io/crates/${name}">crates.io</a><a class="txt" href="https://docs.rs/${name}">docs.rs</a></p>`;
    const copy = $<HTMLButtonElement>(card, ".copy-btn");
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(copy.dataset.copy!);
        copy.dataset.done = "";
        setTimeout(() => delete copy.dataset.done, 1600);
      } catch {
        // Without clipboard access the command stays selectable.
      }
    });
    lines();
  }

  for (const t of tiles) t.addEventListener("click", () => select(t.dataset.crate!));
  let lastW = 0;
  new ResizeObserver(() => {
    const w = map.clientWidth;
    if (w === lastW) return;
    lastW = w;
    lines();
  }).observe(map);
  select(current);
}
