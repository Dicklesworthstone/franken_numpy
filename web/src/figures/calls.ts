/**
 * The engine section's counter: how many requests FrankenNumPy's crates have answered on this page so far
 * (client/engine.ts `answered`). It is written at most four times a second, and only while the section is on screen
 * with the tab showing; off screen nothing runs. The number stands on a line of its own, so its length moves nothing.
 */
import { answered } from "../client/engine";
import { $, grouped, shown } from "./lib";

export default function mount(root: HTMLElement) {
  const out = $(root, "[data-calls]");
  let said = -1;
  let timer = 0;
  const write = () => {
    const n = answered();
    if (n === said) return;
    said = n;
    out.textContent = grouped(n);
  };
  shown(root, (visible) => {
    clearInterval(timer);
    timer = 0;
    if (!visible) return;
    write();
    timer = window.setInterval(write, 250);
  });
}
