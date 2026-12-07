/**
 * The perf scorecard: the eight widest margins as big bars, speedup on a log scale from the 1× line, each in its
 * family's colour; under them one small chart per family, every win of that family on the same log scale; then the
 * widest margin again on a linear clock, where 201× looks like 201×; and the whole list, grouped by family, behind a
 * "Show all" disclosure that opens only on a click. The build writes all of it (speed.ts); this script only adds each
 * bar's tooltip, with both stopwatches.
 */
import { $$, embedded, escape, powers } from "./lib";

export interface Cell {
  group: string;
  cell: string;
  speedup: number;
  ratio: number;
  q25: number;
  q75: number;
  nul: number;
  numpyUs: number;
  fnpUs: number;
  equal: boolean;
  rounds: number;
}

const LO = 0.7;
const HI = 300;
const TICKS = [1, 2, 5, 10, 20, 50, 100, 200];
const pos = (v: number) => ((Math.log(Math.min(HI, Math.max(LO, v))) - Math.log(LO)) / (Math.log(HI) - Math.log(LO))) * 100;
const TIE = 1.1;

/**
 * The families' colours, in the order the scorecard lists its families: a categorical palette checked for colour-blind
 * separation and 3:1 contrast on the figure's surface. A family keeps its colour wherever it shows.
 */
const PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"];
export function familyColours(families: string[]) {
  if (families.length > PALETTE.length) throw Error(`The scorecard has ${families.length} families; the palette has ${PALETTE.length} colours`);
  return new Map(families.map((f, i) => [f, PALETTE[i]!]));
}

/** `matmul f16 256x256` reads better as `matmul f16 256×256`, and `2^20` as 2 with a raised 20. */
const label = (s: string) =>
  powers(
    escape(s)
      .replace(/(\d)x(\d)/g, "$1×$2")
      .replace(/ x /g, " × "),
  );
const us = (v: number) => (v >= 1000 ? `${(v / 1000).toLocaleString("en-US", { maximumFractionDigits: 2 })} ms` : `${v.toLocaleString("en-US", { maximumFractionDigits: 1 })} µs`);
export const times = (v: number) => (v >= 10 ? `${Math.round(v)}×` : `${v.toFixed(v >= 2 ? 1 : 2)}×`);
/** A time in microseconds as a person would say it: 1.46 s, 7.47 ms. */
const took = (v: number) => (v >= 1e6 ? `${(v / 1e6).toFixed(2)} s` : v >= 1000 ? `${(v / 1000).toFixed(v >= 1e4 ? 1 : 2)} ms` : `${Math.round(v)} µs`);

/** The log axis over the bars' track: 1× (NumPy's speed) to 200×. */
const axis = () =>
  `<div class="sc-axis" aria-hidden="true"><span class="sc-label">Speedup over NumPy, log scale</span><span class="sc-track">${TICKS.map(
    (t) => `<span class="sc-tlabel${t === 1 ? " one" : ""}" style="left:${pos(t)}%">${t}×</span>`,
  ).join("")}</span></div>`;

/** The tick lines, drawn once under a whole chart's bars rather than in every row. */
const grid = () => `<div class="sc-grid" aria-hidden="true"><span class="sc-track">${TICKS.map((t) => `<i class="sc-tick${t === 1 ? " one" : ""}" style="left:${pos(t)}%"></i>`).join("")}</span></div>`;

/** One bar: a button whose name is the operation and its speedup, so a tooltip can show both stopwatches. */
function row(c: Cell, i: number, colour?: string) {
  const tie = c.speedup < TIE;
  const from = pos(Math.min(1, c.speedup));
  const to = pos(Math.max(1, c.speedup));
  const end = pos(c.speedup);
  const valueAt = end > 86 ? `right:${100 - end}%` : `left:${Math.max(end, pos(1))}%`;
  const value = tie ? `${c.speedup.toFixed(2)}× · no win at this shape` : `${times(c.speedup)} faster`;
  return `<button type="button" class="sc-row${tie ? " tie" : ""}${end > 86 ? " far" : ""}" data-i="${i}"${colour ? ` style="--fam:${colour}"` : ""}><span class="sc-label">${label(c.cell)}</span><span class="sc-track"><span class="sc-bar" style="left:${from}%;width:${Math.max(0.6, to - from)}%"></span><span class="sc-val" style="${valueAt}">${value}</span></span></button>`;
}

/** The `n` widest margins, largest first, each bar in its family's colour. */
export function top(cells: Cell[], n: number, colours: Map<string, string>) {
  const best = [...cells].sort((a, b) => b.speedup - a.speedup).slice(0, n);
  return `${axis()}${grid()}<div class="sc-top" role="list" aria-label="The ${n} widest margins">${best
    .map((c) => `<div role="listitem">${row(c, cells.indexOf(c), colours.get(c.group))}</div>`)
    .join("")}</div>`;
}

/**
 * One small chart per family: its wins as columns, tallest first, on the same log scale from 1× to the scorecard's
 * top (so a column's height means the same in every family), with the family's best and count over it.
 */
export function multiples(cells: Cell[], colours: Map<string, string>) {
  const peak = Math.max(...cells.map((c) => c.speedup));
  const h = (v: number) => (Math.log(Math.max(1, v)) / Math.log(peak)) * 100;
  const ten = h(10);
  return `<ul class="sc-fams">${[...colours]
    .map(([g, colour]) => {
      const rows = cells.filter((c) => c.group === g).sort((a, b) => b.speedup - a.speedup);
      if (!rows.length) return "";
      const said = `${g}: ${rows.map((c) => `${c.cell.split(" ")[0]} ${times(c.speedup)}`).join(", ")}`;
      return `<li style="--fam:${colour}"><p class="sc-fhead"><b>${escape(g)}</b><span>${rows.length} ${rows.length === 1 ? "win" : "wins"}</span></p><p class="sc-fbest"><b class="num">${times(rows[0]!.speedup)}</b> best</p><div class="sc-cols" role="img" aria-label="${escape(said)}"><i class="sc-ten" style="bottom:${ten.toFixed(1)}%"></i>${rows
        .map((c) => `<i class="sc-col" style="height:${h(c.speedup).toFixed(1)}%"></i>`)
        .join("")}</div></li>`;
    })
    .join("")}</ul>`;
}

/** The widest margin on a linear clock: NumPy's time and FrankenNumPy's as two bars on one scale, and the wait it saves. */
export function saved(c: Cell) {
  const name = c.cell.split(" ")[0]!;
  const share = (c.fnpUs / c.numpyUs) * 100;
  const gone = 100 - share;
  return `<div class="sc-saved" role="img" aria-label="${escape(`${name} on a linear clock: NumPy ${took(c.numpyUs)}, FrankenNumPy ${took(c.fnpUs)}; ${gone.toFixed(1)}% of the wait gone.`)}"><p class="sc-sv-head"><span><code>${escape(name)}</code> on a linear clock</span><b>${gone.toFixed(1)}% of the wait, gone</b></p><p class="sc-sv np"><span class="sc-sv-who">NumPy</span><span class="sc-sv-track"><i style="--w:100%"></i></span><span class="sc-sv-t num">${took(c.numpyUs)}</span></p><p class="sc-sv fnp"><span class="sc-sv-who">FrankenNumPy</span><span class="sc-sv-track"><i style="--w:${share.toFixed(2)}%"></i></span><span class="sc-sv-t num">${took(c.fnpUs)}</span></p></div>`;
}

/** Every win, grouped by family, each family's widest first: what "Show all" opens. */
export function bars(cells: Cell[], colours: Map<string, string>) {
  return (
    axis() +
    grid() +
    [...colours.keys()]
      .map((g) => {
        const rows = cells.filter((c) => c.group === g).sort((a, b) => b.speedup - a.speedup);
        if (!rows.length) return "";
        return `<div class="sc-group" role="list" aria-label="${escape(g)}" style="--fam:${colours.get(g)}"><p class="sc-gname"><b>${escape(g)}</b><span>${rows.length} ${rows.length === 1 ? "cell" : "cells"}</span></p>${rows
          .map((c) => `<div role="listitem">${row(c, cells.indexOf(c), colours.get(g))}</div>`)
          .join("")}</div>`;
      })
      .join("")
  );
}

export default function mount(root: HTMLElement) {
  const cells = embedded<Cell[]>(root, "scorecard");

  /* ---------- The tooltip ---------- */
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  tip.setAttribute("role", "tooltip");
  document.body.append(tip);
  // The tip is fixed to the window, so a scroll leaves it behind: the first scroll while it shows hides it. Nothing
  // listens to scrolling while it is hidden.
  const hide = () => {
    if (tip.hidden) return;
    tip.hidden = true;
    removeEventListener("scroll", hide);
  };
  const show = (el: HTMLElement, x?: number) => {
    const c = cells[Number(el.dataset.i)]!;
    const fast = c.speedup >= 1;
    tip.innerHTML = `<b>${label(c.cell)}</b><br><span class="num">NumPy ${us(c.numpyUs)} · FrankenNumPy ${us(c.fnpUs)}</span><br>${
      fast ? `${times(c.speedup)} faster` : `${(1 / c.speedup).toFixed(2)}× slower`
    }; the middle half of the ${c.rounds} rounds ran ${times(1 / c.q75)} to ${times(1 / c.q25)}.<br><span class="num">NumPy-against-NumPy null: ${c.nul.toFixed(3)} · outputs equal: ${c.equal ? "yes" : "no"}</span>`;
    if (tip.hidden) addEventListener("scroll", hide, { passive: true });
    tip.hidden = false;
    const box = el.getBoundingClientRect();
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    const left = Math.max(12, Math.min((x ?? box.left + box.width / 2) - w / 2, innerWidth - w - 12));
    const top = box.top - h - 10 > 8 ? box.top - h - 10 : box.bottom + 10;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  for (const el of $$<HTMLButtonElement>(root, ".sc-row")) {
    el.addEventListener("pointerenter", (e) => e.pointerType !== "touch" && show(el, e.clientX));
    el.addEventListener("pointermove", (e) => e.pointerType !== "touch" && show(el, e.clientX));
    el.addEventListener("pointerleave", hide);
    el.addEventListener("focus", () => show(el));
    el.addEventListener("blur", hide);
    // A tap also focuses the row, which has already shown the tip; a click must not take it away again.
    el.addEventListener("click", () => show(el));
  }
  window.addEventListener("keydown", (e: KeyboardEvent) => e.key === "Escape" && hide());
}
