/**
 * The four test layers as a worked example: plant one kind of bug and see which layer
 * catches it and which let it through, as the README's conformance methodology maps them.
 */
import { $, $$, embedded, escape, quietUntilUsed } from "./lib";

type Bug = [id: string, label: string, example: string, caught: string, why: string];

const CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';
const DASH = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M7 12h10"/></svg>';

export default function layers(root: HTMLElement) {
  const bugs = embedded<Bug[]>(root, "bugs");
  const note = $(root, "[data-note]");
  quietUntilUsed(root, note);
  const buttons = $$<HTMLButtonElement>(root, "[data-bug]");
  const rows = $$<HTMLElement>(root, "[data-layer]");

  const choose = (id: string) => {
    const bug = bugs.find((b) => b[0] === id);
    if (!bug) return;
    const [, label, example, caught, why] = bug;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.bug === id));
    rows.forEach((row, i) => {
      const hit = row.dataset.layer === caught;
      row.classList.toggle("caught", hit);
      row.classList.toggle("passed", !hit);
      row.style.setProperty("--i", String(i));
      const chip = $(row, "[data-chip]");
      chip.innerHTML = hit ? `${CHECK}Catches it` : `${DASH}Passes it`;
    });
    // Replay the pass down the layers, one after another.
    root.classList.remove("run");
    void root.offsetWidth;
    root.classList.add("run");
    note.innerHTML = `<b>${escape(label)}:</b> ${escape(example)}. ${escape(why)}`;
  };
  for (const b of buttons) b.addEventListener("click", () => choose(b.dataset.bug!));
  choose(buttons.find((b) => b.getAttribute("aria-pressed") === "true")?.dataset.bug ?? bugs[0]![0]);
}
