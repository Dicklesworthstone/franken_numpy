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
 * Tells `on` whether `root` is worth animating: on screen (or within `margin` of it) while the tab is showing. It is
 * called once with the first answer, then on every change; nothing is measured, the browser reports both.
 */
export function shown(root: Element, on: (visible: boolean) => void, margin = "60px") {
  let near = false;
  let last: boolean | undefined;
  const tell = () => {
    const now = near && !document.hidden;
    if (now !== last) on((last = now));
  };
  new IntersectionObserver(
    ([entry]) => {
      near = !!entry?.isIntersecting;
      tell();
    },
    { rootMargin: margin },
  ).observe(root);
  document.addEventListener("visibilitychange", tell);
}

/** A frame loop that sleeps off screen: see `loop`. */
export interface Loop {
  /** Whether it draws every frame while it may; set it to start or stop. */
  running: boolean;
  /** Draws one frame soon, running or not, as soon as `root` is on screen. */
  poke(): void;
}

/**
 * Calls `draw` on every animation frame while `root` is on screen and the tab is showing, and not at all otherwise:
 * no frame is asked for while it is off screen or hidden. Under reduced motion it starts stopped, so a figure draws
 * its frames with `poke` only. `dt` is the seconds since the last frame (at most 0.05, so a pause is not a jump);
 * `now` is the frame's time.
 */
export function loop(root: Element, draw: (dt: number, now: number) => void, running = !reduced()): Loop {
  let raf = 0;
  let last = 0;
  let visible = false;
  let once = false;
  const tick = (now: number) => {
    raf = 0;
    once = false;
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    draw(dt, now);
    if (running) wake();
  };
  const wake = () => {
    if (raf || !visible || !(running || once)) return;
    // After a pause the first frame steps one frame's time, not the whole pause.
    if (!last || performance.now() - last > 100) last = performance.now() - 16;
    raf = requestAnimationFrame(tick);
  };
  shown(root, (v) => {
    visible = v;
    if (!v && raf) {
      cancelAnimationFrame(raf);
      raf = 0;
    }
    wake();
  });
  return {
    get running() {
      return running;
    },
    set running(v) {
      running = v;
      wake();
    },
    poke() {
      once = true;
      wake();
    },
  };
}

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
