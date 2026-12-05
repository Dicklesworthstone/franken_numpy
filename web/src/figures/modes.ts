/** Strict and hardened: one switch, four calls, each call's outcome in the chosen mode. */
import { $, $$, quietUntilUsed, reduced, seg } from "./lib";

export default function modes(root: HTMLElement) {
  const list = $(root, ".guards");
  const status = $(root, "[data-mode-status]");
  quietUntilUsed(root, status);
  let mode = "strict";
  let timer = 0;

  const show = (m: string) => {
    for (const out of $$(list, ".out")) out.hidden = !out.classList.contains(m);
    list.dataset.mode = m;
    status.textContent =
      m === "strict"
        ? "Strict mode: each call does what NumPy does."
        : "Hardened mode: each call is checked first, and refused with a named error.";
  };

  seg(root, "mode", (m) => {
    if (m === mode) return;
    mode = m;
    clearTimeout(timer);
    if (reduced()) return show(m);
    list.classList.add("fading");
    timer = window.setTimeout(() => {
      show(m);
      list.classList.remove("fading");
    }, 160);
  });
  show(mode);
}
