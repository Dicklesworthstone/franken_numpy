/**
 * The perf scorecard: one bar per measured cell, speedup on a log scale from the 1× line,
 * grouped by family. Ties and losses stay in, drawn muted.
 */
import { $, $$, embedded, escape, powers, seg } from "./lib";

interface Cell {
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

/** `matmul f16 256x256` reads better as `matmul f16 256×256`, and `2^20` as 2 with a raised 20. */
const label = (s: string) =>
  powers(
    escape(s)
      .replace(/(\d)x(\d)/g, "$1×$2")
      .replace(/ x /g, " × "),
  );
const us = (v: number) => (v >= 1000 ? `${(v / 1000).toLocaleString("en-US", { maximumFractionDigits: 2 })} ms` : `${v.toLocaleString("en-US", { maximumFractionDigits: 1 })} µs`);
const times = (v: number) => (v >= 10 ? `${Math.round(v)}×` : `${v.toFixed(v >= 2 ? 1 : 2)}×`);

/** The bars of one family, or of all ("all"). The build writes those of all into the page (speed.ts), so the figure has its height before this script runs. */
export function bars(cells: Cell[], group: string) {
  const groups = [...new Set(cells.map((c) => c.group))];
  const ticks = TICKS.map((t) => `<i class="sc-tick${t === 1 ? " one" : ""}" style="left:${pos(t)}%"></i>`).join("");
  // The 1× line is NumPy's speed. Its name sits in the label column, which is empty on this row,
  // since a long tick label there would run into the 2× beside it on a narrow track.
  const axis = `<div class="sc-axis" aria-hidden="true"><span class="sc-label">Speedup over NumPy, log scale</span><span class="sc-track">${TICKS.map(
    (t) => `<span class="sc-tlabel${t === 1 ? " one" : ""}" style="left:${pos(t)}%">${t}×</span>`,
  ).join("")}</span></div>`;

  const row = (c: Cell) => {
    const i = cells.indexOf(c);
    const tie = c.speedup < TIE;
    const from = pos(Math.min(1, c.speedup));
    const to = pos(Math.max(1, c.speedup));
    const end = pos(c.speedup);
    const valueAt = end > 86 ? `right:${100 - end}%` : `left:${Math.max(end, pos(1))}%`;
    const value = tie ? `${c.speedup.toFixed(2)}× · no win at this shape` : `${times(c.speedup)} faster`;
    // The row's name is what it shows: the operation and its speedup. The ticks are for the eye only.
    return `<button type="button" class="sc-row${tie ? " tie" : ""}${end > 86 ? " far" : ""}" data-i="${i}"><span class="sc-label">${label(c.cell)}</span><span class="sc-track"><span aria-hidden="true">${ticks}</span><span class="sc-bar" style="left:${from}%;width:${Math.max(0.6, to - from)}%"></span><span class="sc-val" style="${valueAt}">${value}</span></span></button>`;
  };

  const shown = group === "all" ? groups : [group];
  return (
    axis +
    shown
      .map((g) => {
        const rows = cells.filter((c) => c.group === g).sort((a, b) => b.speedup - a.speedup);
        return `<div class="sc-group" role="list" aria-label="${escape(g)}"><p class="sc-gname"><b>${escape(g)}</b><span>${rows.length} ${rows.length === 1 ? "cell" : "cells"}</span></p>${rows
          .map((c) => `<div role="listitem">${row(c)}</div>`)
          .join("")}</div>`;
      })
      .join("")
  );
}

export default function mount(root: HTMLElement) {
  const cells = embedded<Cell[]>(root, "scorecard");
  const host = $(root, "[data-bars]");

  const draw = (group: string) => {
    host.innerHTML = bars(cells, group);
    wire();
  };

  /* ---------- The tooltip ---------- */
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  tip.setAttribute("role", "tooltip");
  document.body.append(tip);
  const show = (el: HTMLElement, x?: number) => {
    const c = cells[Number(el.dataset.i)]!;
    const fast = c.speedup >= 1;
    tip.innerHTML = `<b>${label(c.cell)}</b><br><span class="num">NumPy ${us(c.numpyUs)} · FrankenNumPy ${us(c.fnpUs)}</span><br>${
      fast ? `${times(c.speedup)} faster` : `${(1 / c.speedup).toFixed(2)}× slower`
    }; the middle half of the ${c.rounds} rounds ran ${times(1 / c.q75)} to ${times(1 / c.q25)}.<br><span class="num">NumPy-against-NumPy null: ${c.nul.toFixed(3)} · outputs equal: ${c.equal ? "yes" : "no"}</span>`;
    tip.hidden = false;
    const box = el.getBoundingClientRect();
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    const left = Math.max(12, Math.min((x ?? box.left + box.width / 2) - w / 2, innerWidth - w - 12));
    const top = box.top - h - 10 > 8 ? box.top - h - 10 : box.bottom + 10;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  // Every scroll event calls this. Setting `hidden` on a tip that is already hidden still
  // invalidates its style, so it is written only when the tip is showing.
  const hide = () => {
    if (!tip.hidden) tip.hidden = true;
  };
  function wire() {
    for (const el of $$<HTMLButtonElement>(host, ".sc-row")) {
      el.addEventListener("pointerenter", (e) => e.pointerType !== "touch" && show(el, e.clientX));
      el.addEventListener("pointermove", (e) => e.pointerType !== "touch" && show(el, e.clientX));
      el.addEventListener("pointerleave", hide);
      el.addEventListener("focus", () => show(el));
      el.addEventListener("blur", hide);
      // A tap also focuses the row, which has already shown the tip; a click must not take it away again.
      el.addEventListener("click", () => show(el));
    }
  }
  addEventListener("scroll", hide, { passive: true });
  window.addEventListener("keydown", (e: KeyboardEvent) => e.key === "Escape" && hide());

  seg(root, "group", draw);
  // The bars of all families are already in the page, written by the build.
  wire();
}
