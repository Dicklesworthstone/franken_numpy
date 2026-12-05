/** Small helpers shared by the figures. */

export const $ = <T extends Element = HTMLElement>(root: ParentNode, sel: string) => root.querySelector<T>(sel)!;
export const $$ = <T extends Element = HTMLElement>(root: ParentNode, sel: string) => [...root.querySelectorAll<T>(sel)];

/** The JSON a figure's markup carries (see `embed` in parts.ts). */
export const embedded = <T>(root: ParentNode, name: string): T =>
  JSON.parse(root.querySelector(`script[data-embed="${name}"]`)!.textContent!);

export const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

export const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/**
 * Keeps a figure's live regions silent until the reader first uses the figure. Figures mount
 * before they scroll into view, and what they write while mounting is not news to announce.
 */
export function quietUntilUsed(root: HTMLElement, ...regions: HTMLElement[]) {
  for (const r of regions) r.setAttribute("aria-live", "off");
  const wake = () => {
    for (const r of regions) r.setAttribute("aria-live", "polite");
    for (const kind of ["pointerdown", "keydown", "input"]) root.removeEventListener(kind, wake, true);
  };
  for (const kind of ["pointerdown", "keydown", "input"]) root.addEventListener(kind, wake, true);
}

/**
 * A failed engine reply as one sentence of plain text. A crate's refusal names the crate; an
 * engine that did not load or stopped says so, since no crate was asked anything.
 */
export function failure(reply: { error?: { kind: string; message: string } }, crate: string) {
  const e = reply.error;
  if (!e) return `${crate} gave no answer.`;
  if (e.kind === "engine" && e.message.startsWith("The engine did not load"))
    return `${e.message.replace(/\.?$/, ".")} Reloading the page usually brings it back.`;
  if (e.kind === "engine") return `The engine stopped: ${e.message}`;
  return `${crate} refused: ${e.message}`;
}

/** Wires a segmented control: calls `on(value)` when a button is pressed, and returns a setter. */
export function seg(root: ParentNode, name: string, on: (v: string) => void) {
  const group = $(root, `[data-seg="${name}"]`);
  const buttons = $$<HTMLButtonElement>(group, "button");
  const set = (v: string) => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.v === v));
  };
  for (const b of buttons)
    b.addEventListener("click", () => {
      set(b.dataset.v!);
      on(b.dataset.v!);
    });
  return set;
}

export function toggle(root: ParentNode, name: string, on: (v: boolean) => void) {
  const b = $<HTMLButtonElement>(root, `[data-toggle="${name}"]`);
  b.addEventListener("click", () => {
    const v = b.getAttribute("aria-pressed") !== "true";
    b.setAttribute("aria-pressed", String(v));
    on(v);
  });
}

export function pick(root: ParentNode, name: string, on: (v: string) => void) {
  const s = $<HTMLSelectElement>(root, `[data-pick="${name}"] select`);
  s.addEventListener("change", () => on(s.value));
  return s;
}

/** The dtype colors used everywhere a dtype is shown: by kind, so a table reads at a glance. */
export function dtypeKind(name: string) {
  if (name === "bool") return "b";
  if (name.startsWith("uint")) return "u";
  if (name.startsWith("int")) return "i";
  if (name.startsWith("float")) return "f";
  if (name.startsWith("complex")) return "c";
  return "o";
}

/** A canvas sized to its box at the device's pixel ratio. Returns the 2-D context and the CSS size. */
export function fit(canvas: HTMLCanvasElement) {
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { ctx, w, h };
}

/** 2^64 in escaped HTML, set as a raised 64 with hidden words for screen readers (as parts.ts `powers`). */
export const powers = (html: string) => html.replace(/(\d)\^(\d+)/g, '$1<span class="sr"> to the power </span><sup>$2</sup>');

export const fmtShape =(s: number[]) => `(${s.join(", ")}${s.length === 1 ? "," : ""})`;
// One formatter for every call: `n.toLocaleString("en-US")` gives the same string but builds a new
// formatter each time, which made it most of the script time of a figure that writes a few hundred counts.
const en = new Intl.NumberFormat("en-US");
export const grouped = (n: number) => en.format(n);
