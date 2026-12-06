/**
 * The hero scene's own thread. figures/lattice.ts hands it the hero's canvas (transferControlToOffscreen) and tells
 * it the size, the pairs of shapes to draw and whether the hero is on screen; it draws with its own animation frames,
 * so the page's main thread does no work at all for the animation. It draws nothing while the hero is off screen or
 * the tab is hidden, and under reduced motion it draws one still frame per change.
 */
import { createScene, type Box, type Case } from "./hero-scene";

export type HeroMessage =
  | { type: "init"; canvas: OffscreenCanvas; box: Box; still: boolean; font: string }
  | { type: "size"; box: Box }
  | { type: "cases"; cases: Case[]; cycle: boolean }
  | { type: "run"; on: boolean };

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<HeroMessage>) => void) | null;
  postMessage(m: { type: "drawn" }): void;
  requestAnimationFrame?: (f: (t: number) => void) => number;
  cancelAnimationFrame?: (id: number) => void;
  fonts?: { add(f: FontFace): void };
};
// Workers without animation frames of their own get a timer at about the same rate.
const ask = scope.requestAnimationFrame?.bind(scope) ?? ((f: (t: number) => void) => setTimeout(() => f(performance.now()), 16) as unknown as number);
const drop = scope.cancelAnimationFrame?.bind(scope) ?? ((id: number) => clearTimeout(id));

let scene: ReturnType<typeof createScene> | undefined;
let on = false;
let still = false;
let raf = 0;
let told = false;
let once = false;
// The scene's clock runs only while frames are drawn, so a pause off screen picks up where it stopped.
let clock = 0;
let last = 0;

function tick(now: number) {
  raf = 0;
  if (!scene) return;
  clock += last ? Math.min(0.05, Math.max(0, (now - last) / 1000)) : 0;
  last = now;
  const more = scene.frame(clock, still);
  once = false;
  if (!told) {
    told = true;
    scope.postMessage({ type: "drawn" });
  }
  if (more && on && !still) raf = ask(tick);
}
/** Asks for a frame if one is due: every frame while running, one after a change. */
function wake() {
  if (raf || !on || !(once || !still)) return;
  raf = ask(tick);
}
/** Something changed: draw it at the next frame, if the hero is showing. */
function poke() {
  once = true;
  wake();
}

scope.onmessage = ({ data: m }) => {
  switch (m.type) {
    case "init": {
      still = m.still;
      scene = createScene(m.canvas, (w, h) => new OffscreenCanvas(w, h));
      scene.resize(m.box);
      // The labels are set in JetBrains Mono, which a worker loads for itself; until it arrives they use the fallback.
      try {
        const face = new FontFace("JetBrains Mono", `url(${m.font})`, { weight: "100 800" });
        scope.fonts?.add(face);
        face.load().then(poke, () => {});
      } catch {
        // No FontFace in workers: the fallback monospace it is.
      }
      poke();
      break;
    }
    case "size":
      scene?.resize(m.box);
      poke();
      break;
    case "cases":
      scene?.show(m.cases, m.cycle);
      poke();
      break;
    case "run":
      on = m.on;
      if (!on) {
        if (raf) drop(raf);
        raf = 0;
        last = 0;
      }
      poke();
      break;
  }
};
