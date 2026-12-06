/**
 * Every name in numpy.__all__, as a tile coloured by what answers it on fnp_python:
 * FrankenNumPy's own object, or NumPy's own object passed through unchanged.
 */
import { $, $$, escape, quietUntilUsed, seg } from "./lib";

type Row = [name: string, kind: string, tier: "fnp" | "numpy"];

const KIND: Record<string, [tag: string, label: string]> = {
  function: ["fn", "function"],
  ufunc: ["uf", "ufunc"],
  scalar: ["ty", "scalar type"],
  class: ["cl", "class"],
  module: ["mod", "module"],
  object: ["obj", "object"],
  constant: ["k", "constant"],
  exception: ["ex", "exception"],
};

function answer(name: string, kind: string, tier: Row[2]) {
  if (tier === "numpy") return "NumPy’s own object, passed through unchanged.";
  if (name === "__version__") return "fnp_python’s own version string; <code>__numpy_version__</code> names the NumPy underneath.";
  if (kind === "module") return "fnp_python’s own module: NumPy’s names, with some replaced by Rust functions.";
  return "fnp_python’s own object: a function that runs a Rust kernel where one covers the call and NumPy where none does, or a native class.";
}

/** What the line under the grid says about one name. */
export function detailHtml([name, kind, t]: Row) {
  const label = escape(KIND[kind]?.[1] ?? kind);
  return `<code>np.${escape(name)}</code><span class="sep" aria-hidden="true">·</span>${label}<span class="sep" aria-hidden="true">·</span><span class="who ${t}">${answer(name, kind, t)}</span>`;
}
/** The name the figure opens on: the build writes its line into the page (dropin.ts), so the figure has its height before this script runs. */
export const opening = (rows: Row[]) => Math.max(0, rows.findIndex(([name]) => name === "sort"));

export default async function surface(root: HTMLElement) {
  const grid = $(root, "[data-grid]");
  const detail = $(root, "[data-detail]");
  const count = $(root, "[data-count]");
  quietUntilUsed(root, count);
  const filter = $<HTMLInputElement>(root, "[data-filter]");
  const rows: Row[] = await (await fetch(grid.dataset.src!)).json();

  grid.innerHTML = rows
    .map(([name, kind, tier], i) => {
      const [tag] = KIND[kind] ?? ["?", kind];
      return `<button type="button" class="nm ${tier}" data-i="${i}" tabindex="${i ? -1 : 0}"><i aria-hidden="true">${escape(tag)}</i>${escape(name)}</button>`;
    })
    .join("");
  const tiles = $$<HTMLButtonElement>(grid, ".nm");
  const lower = rows.map(([name]) => name.toLowerCase());

  let tier = "all";
  let active = 0;
  /** The tile a click or a keypress chose; hovering previews others and comes back to it. */
  let pinned = opening(rows);
  const visible = () => tiles.filter((t) => !t.hidden);

  /** Writes a tile's description. Only a choice (focus, click) is announced; a hover is a silent preview. */
  const describe = (i: number, announce = true) => {
    detail.setAttribute("aria-live", announce ? "polite" : "off");
    detail.innerHTML = detailHtml(rows[i]!);
  };
  const pin = (i: number) => {
    tiles[pinned]?.classList.remove("pinned");
    pinned = i;
    tiles[pinned]?.classList.add("pinned");
    describe(i);
  };
  const focusTile = (tile: HTMLButtonElement | undefined, move = true) => {
    if (!tile) return;
    tiles[active]!.tabIndex = -1;
    active = Number(tile.dataset.i);
    tile.tabIndex = 0;
    if (move) tile.focus({ preventScroll: true });
  };

  const apply = () => {
    const q = filter.value.trim().toLowerCase();
    let shown = 0;
    tiles.forEach((tile, i) => {
      const on = (tier === "all" || rows[i]![2] === tier) && (!q || lower[i]!.includes(q));
      tile.hidden = !on;
      if (on) shown++;
    });
    count.textContent = `${shown} of ${rows.length}`;
    grid.classList.toggle("empty", shown === 0);
    // Keep one visible tile in the tab order.
    if (tiles[active]!.hidden) focusTile(visible()[0], false);
  };
  filter.addEventListener("input", apply);
  seg(root, "tier", (v) => {
    tier = v;
    apply();
  });

  grid.addEventListener("pointerover", (e) => {
    const tile = (e.target as HTMLElement).closest<HTMLButtonElement>(".nm");
    if (tile && e.pointerType !== "touch") describe(Number(tile.dataset.i), false);
  });
  grid.addEventListener("pointerleave", () => describe(pinned, false));
  grid.addEventListener("focusin", (e) => {
    const tile = (e.target as HTMLElement).closest<HTMLButtonElement>(".nm");
    if (!tile) return;
    focusTile(tile, false);
    pin(active);
  });
  grid.addEventListener("click", (e) => {
    const tile = (e.target as HTMLElement).closest<HTMLButtonElement>(".nm");
    if (tile) pin(Number(tile.dataset.i));
  });

  // Arrow keys move between tiles: left and right in reading order, up and down to the nearest tile in the next row.
  grid.addEventListener("keydown", (e) => {
    const list = visible();
    const at = list.indexOf(tiles[active]!);
    if (at < 0) return;
    let next: HTMLButtonElement | undefined;
    if (e.key === "ArrowRight") next = list[at + 1];
    else if (e.key === "ArrowLeft") next = list[at - 1];
    else if (e.key === "Home") next = list[0];
    else if (e.key === "End") next = list[list.length - 1];
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const here = list[at]!;
      const top = here.offsetTop;
      const mid = here.offsetLeft + here.offsetWidth / 2;
      const down = e.key === "ArrowDown";
      const rowTops = list.map((t) => t.offsetTop).filter((t) => (down ? t > top : t < top));
      if (rowTops.length) {
        const target = down ? Math.min(...rowTops) : Math.max(...rowTops);
        let best = Infinity;
        for (const t of list) {
          if (t.offsetTop !== target) continue;
          const d = Math.abs(t.offsetLeft + t.offsetWidth / 2 - mid);
          if (d < best) {
            best = d;
            next = t;
          }
        }
      }
    } else return;
    e.preventDefault();
    if (next) {
      // Scroll the grid, not the page, so the tile stays in its box.
      if (next.offsetTop < grid.scrollTop) grid.scrollTop = next.offsetTop - 8;
      else if (next.offsetTop + next.offsetHeight > grid.scrollTop + grid.clientHeight)
        grid.scrollTop = next.offsetTop + next.offsetHeight - grid.clientHeight + 8;
      focusTile(next);
    }
  });

  describe(pinned, false);
  apply();
}
