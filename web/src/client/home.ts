/** The home page's behaviour: entrances, the chapter marker, and figures that load as they come near. */

import { figures } from "virtual:figures";

// Set while a link to a part of the page holds that part in place (below).
let settle: (() => void) | undefined;

async function mount(el: HTMLElement) {
  const load = figures[el.dataset.fig!];
  if (!load) return;
  try {
    await (await load()).default(el);
    el.dataset.ready = "";
    settle?.();
  } catch (error) {
    console.error(`Figure ${el.dataset.fig} did not start`, error);
    const note = document.createElement("p");
    note.className = "noscript";
    note.textContent = "This figure did not load. Reloading the page usually brings it back.";
    (el.querySelector(".fig-body") ?? el).append(note);
  }
}

const near = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      near.unobserve(e.target);
      void mount(e.target as HTMLElement);
    }
  },
  { rootMargin: "900px 0px" },
);
for (const el of document.querySelectorAll<HTMLElement>("[data-fig]")) near.observe(el);

const root = document.documentElement;
const pad = () => parseFloat(getComputedStyle(root).scrollPaddingTop) || 0;
const layoutTop = (el: Element) => el.getBoundingClientRect().top;

// Nothing on this page runs in script while it scrolls. Every figure has its final height before it starts (its first
// view is written at build time), so starting one moves nothing. If something above the part being read still
// changes height (a font arriving, a reader's own choice in a figure), the browser's own scroll anchoring keeps the
// reader's place. Blocks have no entrance animation, which is what used to make the browser's anchoring stand down.
// Set while a hold (below) keeps one element at a set place.
let pinned: Element | null = null;
const TEXT = new Set(["P", "LI", "PRE", "H1", "H2", "H3", "H4", "H5", "H6", "BLOCKQUOTE", "FIGCAPTION", "DT", "DD", "TR", "TABLE", "SVG", "CANVAS", "IMG"]);
const block = (el: Element) => TEXT.has(el.tagName.toUpperCase()) || !el.firstElementChild || el.hasAttribute("data-fig");
// The first block under the line in the page's content (the main part, then the footer): what is being read.
const under = (line: number) => {
  for (const part of document.querySelectorAll("main, body > footer")) {
    const found = first(part, line);
    if (found) return found;
  }
  return null;
};
const first = (el: Element, line: number): Element | null => {
  for (const c of el.children) {
    const r = c.getBoundingClientRect();
    if (r.height === 0 || r.bottom <= line) continue;
    // The header and stuck section heads move with the window, not with the page.
    const at = getComputedStyle(c).position;
    if (at === "fixed" || at === "sticky") continue;
    if (r.top >= line || block(c)) return c;
    const inner = first(c, line);
    if (inner) return inner;
    // Only the box's own padding crosses the line: what follows it is what is being read.
  }
  return null;
};
// Holding one element at a set place in the window while the page loads: the target of a link to a part of the page
// (/#ledger), and on a reload or a return to the page, the block the reader was reading. Until the reader scrolls,
// a change of size puts the element back before it is painted. Then the browser's anchoring takes over.
let release: (() => void) | undefined;
function hold(target: Element, want: () => number, untilLoad: boolean) {
  release?.();
  pinned = target;
  const off = () => layoutTop(target) - want();
  let height = 0;
  const place = () => {
    const d = off();
    if (Math.abs(d) >= 0.5) scrollTo({ top: scrollY + d, behavior: "instant" });
    height = root.scrollHeight;
  };
  const sizes = new ResizeObserver(place);
  sizes.observe(document.body);
  for (const el of document.querySelectorAll("[data-fig]")) sizes.observe(el);
  // Until the page has loaded, the browser scrolls by itself again (to the target, or to the position it restores).
  // Each frame until then starts by putting the element back.
  let loading = untilLoad;
  let held = true;
  const frame = () => {
    if (!held) return;
    place();
    if (loading) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  if (loading) addEventListener("load", () => requestAnimationFrame(() => (loading = false)), { once: true });
  const inputs = ["wheel", "touchstart", "keydown", "pointerdown"];
  // After that, a scroll that leaves the element off its place, while the page is the height it was at the last
  // placing and could hold the element there, is the reader's (the scroll bar). If the page has changed height, the
  // element was moved by a figure, and goes back.
  const moved = () => {
    if (loading || Math.abs(off()) <= 1) return;
    if (root.scrollHeight !== height) place();
    else if (scrollY < root.scrollHeight - innerHeight - 1) end();
  };
  // A figure that has just started can change its height before the next frame: placed again at once.
  settle = () => held && place();
  const end = () => {
    held = false;
    sizes.disconnect();
    for (const t of inputs) removeEventListener(t, end, true);
    removeEventListener("scroll", moved);
    settle = release = undefined;
    pinned = null;
  };
  release = end;
  for (const t of inputs) addEventListener(t, end, { capture: true, passive: true });
  addEventListener("scroll", moved, { passive: true });
}
const byHash = (hash: string) => {
  let id = hash.slice(1);
  try {
    id = decodeURIComponent(id);
  } catch {
    // Not percent-encoded: the id as written.
  }
  return id ? document.getElementById(id) : null;
};
const fragment = (el: Element) => () => pad() + (parseFloat(getComputedStyle(el).scrollMarginTop) || 0);

// The blocks outside the figures' own markup, in document order: the same list on every load of the page, so a
// position in it names the same block after a reload. (The head script in build.ts makes the same list, and reads the
// Place below, to put the block back before the first paint: a change here goes there too.)
const blocks = () => {
  const list: Element[] = [];
  for (const top of document.querySelectorAll("main, body > footer")) {
    const walk = document.createTreeWalker(top, NodeFilter.SHOW_ELEMENT, {
      acceptNode: (n) => (n.parentElement?.hasAttribute("data-fig") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
    });
    for (let n = walk.nextNode(); n; n = walk.nextNode()) list.push(n as Element);
  }
  return list;
};
// Which block, where it was in the window, how many blocks the page had and the block's tag (a page changed since,
// by a new version of the site, is not put back by its old list), the scroll position, whether the page was scrolled
// at all (the head script in build.ts reads that one), and for a link's target, its id: the target itself is put back
// (`top` is then its own), though it may sit inside a figure, which the list of blocks does not look into.
type Place = [index: number, top: number, count: number, tag: string, y: number, scrolled: 0 | 1, id: string];
// On leaving, session storage keeps which block was being read and where it was in the window, under a name the
// history entry carries. (Written into the entry itself on leaving, it would come too late for a reload, which starts
// from the entry as it was.) The page then puts the reader back itself, so the browser's restoring, by a position
// that the figures' heights before they start no longer match, is turned off where the storage works.
// The entry is named once the page has loaded: a change to the history entry while the page loads stops the browser
// scrolling to a link's target.
const KEY = "fnp-place:";
let entry = (() => {
  try {
    sessionStorage.setItem(KEY, "");
    sessionStorage.removeItem(KEY);
    return (history.state as { fnpEntry?: string } | null)?.fnpEntry ?? "";
  } catch {
    return null;
  }
})();
if (entry === "") {
  const name = () => {
    entry = Math.random().toString(36).slice(2);
    history.replaceState({ ...(history.state as object | null), fnpEntry: entry }, "");
    history.scrollRestoration = "manual";
  };
  if (document.readyState === "complete") name();
  else addEventListener("load", name, { once: true });
}
if (entry !== null) {
  addEventListener("pagehide", () => {
    if (!entry) return;
    const list = blocks();
    // The held element (a link's target), or the block being read; inside a figure, the figure.
    const el = pinned ?? under(pad());
    let i = el ? list.indexOf(el.closest("[data-fig]") ?? el) : -1;
    const named = i >= 0 && pinned?.id ? pinned : null;
    // A figure mostly scrolled past (the line in its lower half): the block after it is what is being read. The figure
    // is drawn again on the return, maybe to another height before its script has run, which would move that block.
    const fig = list[i];
    if (!named && fig?.hasAttribute("data-fig")) {
      const r = fig.getBoundingClientRect();
      const line = pad();
      const after = r.top < line && line - r.top > r.bottom - line ? under(r.bottom) : null;
      if (after && list.includes(after)) i = list.indexOf(after);
    }
    const b = list[i];
    const kept = named ?? b;
    const place: Place = [i, kept ? layoutTop(kept) : 0, list.length, b?.tagName ?? "", scrollY, scrollY > 0 ? 1 : 0, named?.id ?? ""];
    try {
      sessionStorage.setItem(KEY + entry, JSON.stringify(place));
    } catch {
      // Storage full or gone: the page opens at the top, as on a first visit.
    }
  });
}

{
  const nav = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming | undefined;
  const loading = document.readyState !== "complete";
  let back: Place | undefined;
  try {
    if (entry && nav && nav.type !== "navigate") back = JSON.parse(sessionStorage.getItem(KEY + entry) || "null") ?? undefined;
  } catch {
    back = undefined;
  }
  const list = back ? blocks() : [];
  const again = back && back[2] === list.length && list[back[0]]?.tagName === back[3] ? (back[6] ? document.getElementById(back[6]) : list[back[0]]) : null;
  const landing = !nav || nav.type === "navigate" ? byHash(location.hash) : null;
  if (again && back) hold(again, () => back[1], loading);
  else if (back) {
    // Not this page's list of blocks: back to the position, as the browser would have done.
    scrollTo({ top: back[4], behavior: "instant" });
  } else if (landing) hold(landing, fragment(landing), loading);
}
// A link to another part of the page: the browser jumps to the target, then the target is held like a landing.
document.addEventListener("click", (e) => {
  const a = e.target instanceof Element ? e.target.closest<HTMLAnchorElement>("a[href^='#']") : null;
  if (!a || e.defaultPrevented) return;
  const target = byHash(a.hash);
  if (target) requestAnimationFrame(() => location.hash === a.hash && hold(target, fragment(target), false));
});

const shown = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      shown.unobserve(e.target);
      e.target.classList.add("seen");
    }
  },
  { rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
);
for (const el of document.querySelectorAll(".reveal, .fig")) shown.observe(el);

// Marks the chapter being read in the header: the chapter whose box holds a line 42% of the way down the viewport.
// The observer's root is that line (the window less 42% at the top and 58% at the bottom), so the browser reports
// only when a chapter's edge crosses it; nothing runs on the scroll frames in between. The chapters are siblings in
// the page's flow, so at most one holds the line (at a shared edge, the first).
const spies = [...document.querySelectorAll<HTMLElement>("[data-spy]")];
const chapters = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
const crossing = new Set<Element>();
let current = "";
const spy = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting) crossing.add(e.target);
      else crossing.delete(e.target);
    }
    const id = chapters.find((c) => crossing.has(c))?.dataset.chapter ?? "";
    if (id === current) return;
    current = id;
    for (const a of spies) {
      if (a.dataset.spy === id) a.setAttribute("aria-current", "true");
      else a.removeAttribute("aria-current");
    }
  },
  { rootMargin: "-42% 0px -58% 0px" },
);
for (const c of chapters) spy.observe(c);

// Copy buttons: the text to copy is the data-copy attribute.
for (const b of document.querySelectorAll<HTMLButtonElement>("[data-copy]")) {
  b.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(b.dataset.copy!);
      b.dataset.done = "";
      setTimeout(() => delete b.dataset.done, 1600);
    } catch {
      // Without clipboard access the command stays selectable on the page.
    }
  });
}
