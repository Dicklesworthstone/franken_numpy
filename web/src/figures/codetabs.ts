/** The Rust examples: one pane per job, chosen with the segmented control. */
import { $, $$, seg } from "./lib";

export default function mount(root: HTMLElement) {
  const panes = $$(root, "[data-pane]");
  for (const pre of $$(root, ".codepane pre")) pre.tabIndex = 0;
  const show = (v: string) => {
    for (const p of panes) p.hidden = p.dataset.pane !== v;
  };
  seg(root, "example", show);
  // The markup leaves every pane visible for readers without JavaScript; keep only the pressed one.
  show($<HTMLButtonElement>(root, '[data-seg="example"] [aria-pressed="true"]')?.dataset.v ?? panes[0]!.dataset.pane!);
}
