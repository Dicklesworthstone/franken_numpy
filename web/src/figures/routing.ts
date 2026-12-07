/**
 * How a call is answered: pick an example call and the path it takes through the flow lights up (dropin.ts writes the
 * flow and its first lit path; the lighting is CSS on the route's `data-on`). Mounting changes nothing on screen.
 */
import { $, $$, embedded, escape, quietUntilUsed } from "./lib";

export default function mount(root: HTMLElement) {
  const route = $(root, "[data-route]");
  const said = $(root, "[data-said]");
  const buttons = $$<HTMLButtonElement>(root, "[data-call]");
  const calls = embedded<[string, string, string][]>(root, "calls");
  quietUntilUsed(root, said);

  const pick = (i: number) => {
    const [call, path, why] = calls[i]!;
    route.dataset.on = path;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.call === String(i)));
    said.innerHTML = `<code>${escape(call)}</code> ${escape(why)}`;
  };
  for (const b of buttons) b.addEventListener("click", () => pick(Number(b.dataset.call)));
}
