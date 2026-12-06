/**
 * The four test layers as a worked example: plant one kind of bug and see which layer
 * catches it and which let it through, as the README's conformance methodology maps them.
 */
import { $, $$, embedded, escape, quietUntilUsed } from "./lib";

type Bug = [id: string, label: string, example: string, caught: string, why: string];

const CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';
const DASH = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M7 12h10"/></svg>';

/** A layer's verdict on the bug, and the note under the layers: the build writes those of the first bug into the page (proof.ts). */
export const chip = (hit: boolean) => (hit ? `${CHECK}Catches it` : `${DASH}Passes it`);
export const noteHtml = ([, label, example, , why]: Bug) => `<b>${escape(label)}:</b> ${escape(example)}. ${escape(why)}`;

export default function layers(root: HTMLElement) {
  const bugs = embedded<Bug[]>(root, "bugs");
  const note = $(root, "[data-note]");
  quietUntilUsed(root, note);
  const buttons = $$<HTMLButtonElement>(root, "[data-bug]");
  const rows = $$<HTMLElement>(root, "[data-layer]");

  const choose = (id: string) => {
    const bug = bugs.find((b) => b[0] === id);
    if (!bug) return;
    const caught = bug[3];
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.bug === id));
    rows.forEach((row, i) => {
      const hit = row.dataset.layer === caught;
      row.classList.toggle("caught", hit);
      row.classList.toggle("passed", !hit);
      row.style.setProperty("--i", String(i));
      $(row, "[data-chip]").innerHTML = chip(hit);
    });
    // Replay the pass down the layers, one after another.
    root.classList.remove("run");
    void root.offsetWidth;
    root.classList.add("run");
    note.innerHTML = noteHtml(bug);
  };
  for (const b of buttons) b.addEventListener("click", () => choose(b.dataset.bug!));
  // The first bug's verdicts are already in the page (proof.ts writes them when the page is built), so starting the
  // figure changes nothing on screen: the pass down the layers replays only when a reader plants a bug. (Replaying it
  // here, as the figure mounted just before scrolling into view, cost a dropped frame mid-scroll.)
}
