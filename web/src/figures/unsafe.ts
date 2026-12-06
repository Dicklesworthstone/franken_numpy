/** One bar per crate, as long as the square root of its source lines; the safe ones and the one boundary. */
import { $, embedded, escape, grouped } from "./lib";

interface Crate {
  name: string;
  lines: number;
  tests: number;
  safe: boolean;
  /** Unsafe blocks and items, as the hygiene test counts them; counted for fnp-python only. */
  unsafe: number;
}

/** The crates as the bars list them, the longest first. */
export const ordered = (crates: Crate[]) => [...crates].sort((a, b) => b.lines - a.lines);

const describe = (c: Crate) =>
  `${c.name}: ${grouped(c.lines)} lines of source, ${grouped(c.tests)} tests. ${
    c.safe ? "Declares #![forbid(unsafe_code)]: the compiler rejects any unsafe block." : `The PyO3 boundary: ${c.unsafe} audited unsafe blocks and items, each with a SAFETY comment.`
  }`;

/** What the detail line says while no crate is picked. */
export const HINT = "Hover or focus a crate for its lines and tests.";

/** The bars, of crates in `ordered` order. The build writes them into the page (hardened.ts), so the figure has its height before this script runs. */
export function barList(crates: Crate[]) {
  const max = Math.sqrt(Math.max(...crates.map((c) => c.lines)));
  return `<ul class="cb-list">${crates
    .map(
      (c, i) => `<li class="cb ${c.safe ? "safe" : "edge"}" tabindex="0" data-i="${i}" aria-label="${escape(describe(c))}">
<span class="cb-name"><code>${escape(c.name)}</code>${
        c.safe ? '<span class="cb-badge">forbid(unsafe_code)</span>' : `<span class="cb-badge edge">${c.unsafe} audited unsafe blocks and items</span>`
      }</span>
<span class="cb-track" aria-hidden="true"><i style="width:${((Math.sqrt(c.lines) / max) * 100).toFixed(2)}%"></i></span>
<span class="cb-num num" aria-hidden="true">${grouped(c.lines)}</span></li>`,
    )
    .join("")}</ul>`;
}

export default function unsafeBars(root: HTMLElement) {
  const box = $(root, "[data-bars]");
  // Not a live region: each bar's own label already says what the detail line says.
  const detail = $(root, "[data-detail]");
  const crates = ordered(embedded<Crate[]>(root, "crates"));

  // The bars are already in the page, written by the build.
  const items = [...box.querySelectorAll<HTMLElement>(".cb")];
  const pick = (el: HTMLElement | null) => {
    for (const it of items) it.classList.toggle("on", it === el);
    detail.textContent = el ? describe(crates[Number(el.dataset.i)]!) : HINT;
  };
  // The pointer previews a crate; focus (keyboard or tap) holds it until focus moves on.
  const held = () => items.find((it) => it === document.activeElement) ?? null;
  for (const it of items) {
    it.addEventListener("pointerenter", () => pick(it));
    it.addEventListener("focus", () => pick(it));
    it.addEventListener("blur", () => pick(held()));
  }
  box.addEventListener("pointerleave", () => pick(held()));
  pick(null);
}
