/** How a call is answered: pick an example call and the lane and leaf that answer it light up. */
import { $, $$, embedded, escape, quietUntilUsed } from "./lib";

export default function mount(root: HTMLElement) {
  const route = $(root, "[data-route]");
  const said = $(root, "[data-said]");
  const buttons = $$<HTMLButtonElement>(root, "[data-call]");
  const calls = embedded<[string, string, string][]>(root, "calls");
  quietUntilUsed(root, said);

  const pick = (i: number) => {
    const [call, leaf, why] = calls[i]!;
    route.dataset.on = leaf;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.call === String(i)));
    said.innerHTML = `<code>${escape(call)}</code> ${escape(why)}`;
  };
  for (const b of buttons) b.addEventListener("click", () => pick(Number(b.dataset.call)));
}
