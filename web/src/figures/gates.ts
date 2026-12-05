/** The nine gates as a pipeline: press a gate for what it runs. Without JavaScript every gate's text shows. */
import { $$, quietUntilUsed } from "./lib";

export default function mount(root: HTMLElement) {
  const buttons = $$<HTMLButtonElement>(root, "[data-gate]");
  const panels = $$(root, "[data-panel]");
  const detail = root.querySelector<HTMLElement>("[data-detail]")!;
  quietUntilUsed(root, detail);

  const show = (i: number) => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.gate === String(i)));
    for (const p of panels) p.classList.toggle("on", p.dataset.panel === String(i));
  };
  for (const b of buttons) {
    b.addEventListener("click", () => show(Number(b.dataset.gate)));
    // Hovering previews a gate on a pointer that can hover; a tap is a click.
    b.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && show(Number(b.dataset.gate)));
  }
  // Arrow keys walk the pipeline.
  root.addEventListener("keydown", (e) => {
    const i = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (i < 0) return;
    const d = ({ ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 } as Record<string, number>)[e.key];
    if (!d) return;
    e.preventDefault();
    const next = buttons[(i + d + buttons.length) % buttons.length]!;
    next.focus();
    show(Number(next.dataset.gate));
  });
  show(0);
}
