/**
 * NumPy's own test suite with fnp_python swapped in: one tile per test module, grouped by
 * NumPy package, each tile's area following the number of tests that pass on NumPy.
 */
import { $, $$, embedded, escape, grouped } from "./lib";

interface Mod {
  m: string;
  a: number;
  s: number;
  d: number;
}
interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Squarified treemap (Bruls, Huizing, van Wijk): rows laid along the short side, kept close to square. */
function squarify<T>(items: { v: number; item: T }[], box: Box): (Box & { item: T })[] {
  const out: (Box & { item: T })[] = [];
  const total = items.reduce((s, i) => s + i.v, 0);
  if (!total || box.w <= 0 || box.h <= 0) return out;
  const scale = (box.w * box.h) / total;
  let rest = items.map((i) => ({ item: i.item, area: i.v * scale })).sort((a, b) => b.area - a.area);
  let { x, y, w, h } = box;
  const worst = (row: { area: number }[], side: number) => {
    const sum = row.reduce((s, e) => s + e.area, 0);
    let max = 0;
    let min = Infinity;
    for (const e of row) {
      max = Math.max(max, e.area);
      min = Math.min(min, e.area);
    }
    return Math.max((side * side * max) / (sum * sum), (sum * sum) / (side * side * min));
  };
  while (rest.length) {
    const side = Math.min(w, h);
    const row = [rest[0]!];
    let i = 1;
    while (i < rest.length && worst([...row, rest[i]!], side) <= worst(row, side)) row.push(rest[i++]!);
    rest = rest.slice(i);
    const sum = row.reduce((s, e) => s + e.area, 0);
    const thick = sum / side;
    let along = 0;
    for (const e of row) {
      const len = e.area / thick;
      out.push(w >= h ? { item: e.item, x, y: y + along, w: thick, h: len } : { item: e.item, x: x + along, y, w: len, h: thick });
      along += len;
    }
    if (w >= h) {
      x += thick;
      w -= thick;
    } else {
      y += thick;
      h -= thick;
    }
  }
  return out;
}

/** `_core.tests.test_umath` → package `_core`, file `test_umath`. */
function split(m: string) {
  const at = m.indexOf("tests.");
  const pkg = at <= 0 ? "numpy" : m.slice(0, at - 1);
  const file = m.slice(at + "tests.".length);
  return { pkg, file };
}

/** The four numbers over the map. The build writes them into the page (dropin.ts), so the figure has its height before this script runs. */
export function tallyHtml(mods: Mod[]) {
  const numpyPass = mods.reduce((s, m) => s + m.a, 0);
  const swapPass = mods.reduce((s, m) => s + m.s, 0);
  const diffs = mods.reduce((s, m) => s + m.d, 0);
  const withDiffs = mods.filter((m) => m.d > 0).length;
  return `<div class="read big"><small>Passing with fnp_python</small><b>${grouped(swapPass)}<span> / ${grouped(numpyPass)}</span></b><span>tests that pass on NumPy itself</span></div><div class="read"><small>Differences</small><b>${diffs}</b><span>in ${withDiffs} modules, each owned by a bead</span></div><div class="read"><small>Test modules</small><b>${mods.length}</b><span>${mods.length - withDiffs} pass every test with the swap</span></div><div class="read"><small>Pass rate</small><b>${((swapPass / numpyPass) * 100).toFixed(2)}%</b><span>of NumPy’s passing tests</span></div>`;
}

export default function suite(root: HTMLElement) {
  const mods = embedded<Mod[]>(root, "suite");
  const map = $(root, "[data-map]");
  const numpyPass = mods.reduce((s, m) => s + m.a, 0);

  // Packages, largest first; inside each, its modules.
  const packages = new Map<string, Mod[]>();
  for (const m of mods) {
    const { pkg } = split(m.m);
    packages.set(pkg, [...(packages.get(pkg) ?? []), m]);
  }
  const total = numpyPass;
  // A module with a handful of tests would vanish at true scale; give each a small minimum area.
  const weight = (m: Mod) => Math.max(m.a, total * 0.0011);

  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  document.body.append(tip);

  let tiles: HTMLButtonElement[] = [];
  let order: Mod[] = [];
  let active = 0;
  let width = 0;

  const draw = () => {
    const w = map.clientWidth;
    if (!w || w === width) return;
    width = w;
    // dropin.css gives the map the same height before this runs: a change here goes there too.
    const h = w < 600 ? Math.round(w * 1.25) : Math.round(Math.min(460, Math.max(340, w * 0.36)));
    map.style.height = `${h}px`;
    const head = 18;
    const pkgBoxes = squarify(
      [...packages].map(([pkg, list]) => ({ v: list.reduce((s, m) => s + weight(m), 0), item: { pkg, list } })),
      { x: 0, y: 0, w, h },
    );
    let html = "";
    // Redrawing replaces the tiles, so a focused tile is focused again afterwards. The layout
    // order does not depend on the width, so `active` still names the same module.
    const hadFocus = map.contains(document.activeElement);
    order = [];
    for (const p of pkgBoxes) {
      const showHead = p.w > 46 && p.h > 40;
      html += `<div class="pkg" style="left:${p.x}px;top:${p.y}px;width:${p.w}px;height:${p.h}px">${showHead ? `<span class="pkg-name">${escape(p.item.pkg)}</span>` : ""}</div>`;
      const inner = { x: p.x + 2, y: p.y + (showHead ? head : 2), w: p.w - 4, h: p.h - (showHead ? head + 2 : 4) };
      for (const t of squarify(p.item.list.map((m) => ({ v: weight(m), item: m })), inner)) {
        const m = t.item;
        const i = order.push(m) - 1;
        const { file } = split(m.m);
        const label = file.replace(/^test_/, "");
        const room = t.w > 64 && t.h > 22;
        const count = t.w > 64 && t.h > 40;
        const th = Math.max(0, t.h - 2);
        // The tests that differ, as a striped band at the foot of the tile: its share of the tile's
        // height, and never thinner than 5px so a single difference still shows.
        const band = m.d ? Math.min(th, Math.max(5, (th * m.d) / m.a)) : 0;
        // The accessible name is whatever the tile shows, then a hidden sentence with the rest.
        const more = `numpy.${m.m}, ${grouped(m.s)} of ${grouped(m.a)} pass with fnp_python${m.d ? `, ${m.d} differ` : ""}`;
        html += `<button type="button" class="st${m.d ? " warn" : ""}" data-i="${i}" tabindex="-1" style="left:${t.x + 1}px;top:${t.y + 1}px;width:${Math.max(0, t.w - 2)}px;height:${th}px"><span class="sr">${escape(more)} </span>${
          room ? `<span class="st-name">${escape(label)}</span>` : ""
        }${count ? `<span class="st-n">${grouped(m.a)}${m.d ? ` · ${m.d} differ` : ""}</span>` : ""}${band ? `<i class="st-diff" style="height:${band.toFixed(1)}px" aria-hidden="true"></i>` : ""}</button>`;
      }
    }
    map.innerHTML = html;
    tiles = $$<HTMLButtonElement>(map, ".st");
    active = Math.min(active, tiles.length - 1);
    if (tiles[active]) tiles[active]!.tabIndex = 0;
    if (hadFocus) tiles[active]?.focus({ preventScroll: true });
  };

  const show = (tile: HTMLElement, x?: number, y?: number) => {
    const m = order[Number(tile.dataset.i)]!;
    tip.innerHTML = `<b>numpy.${escape(m.m)}</b><br><span class="num">${grouped(m.a)}</span> pass on NumPy · <span class="num">${grouped(m.s)}</span> with fnp_python${m.d ? ` · <b>${m.d}</b> ${m.d === 1 ? "difference" : "differences"}` : " · every test passes"}`;
    tip.hidden = false;
    const box = tile.getBoundingClientRect();
    const px = x ?? box.left + box.width / 2;
    const py = y ?? box.top;
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    tip.style.left = `${Math.max(8, Math.min(innerWidth - tw - 8, px - tw / 2))}px`;
    tip.style.top = `${py - th - 12 < 8 ? py + 18 : py - th - 12}px`;
  };
  // Every scroll event, and every pointer move between tiles, calls this. Setting `hidden` on a tip
  // that is already hidden still invalidates its style, so it is written only when the tip is showing.
  const hide = () => {
    if (!tip.hidden) tip.hidden = true;
  };

  map.addEventListener("pointermove", (e) => {
    const tile = (e.target as HTMLElement).closest<HTMLElement>(".st");
    if (tile) show(tile, e.clientX, e.clientY);
    else hide();
  });
  map.addEventListener("pointerleave", hide);
  map.addEventListener("focusin", (e) => {
    const tile = (e.target as HTMLElement).closest<HTMLButtonElement>(".st");
    if (!tile) return;
    tiles[active]!.tabIndex = -1;
    active = tiles.indexOf(tile);
    tile.tabIndex = 0;
    show(tile);
  });
  map.addEventListener("focusout", hide);
  map.addEventListener("click", (e) => {
    const tile = (e.target as HTMLElement).closest<HTMLElement>(".st");
    if (tile) show(tile);
  });
  map.addEventListener("keydown", (e) => {
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (e.key === "Escape") return hide();
    if (!step) return;
    e.preventDefault();
    const next = tiles[(active + step + tiles.length) % tiles.length]!;
    next.focus({ preventScroll: true });
  });
  addEventListener("scroll", hide, { passive: true });

  // The tally is already in the page, written by the build, and the map already has the height drawn here (see
  // .suite-map in dropin.css), so drawing it moves nothing.
  draw();
  new ResizeObserver(() => draw()).observe(map);
}
