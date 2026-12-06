const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes))
    if (value !== undefined && value !== false) node.setAttribute(name, value === true ? "" : value);
  node.append(...children.filter((c) => c !== undefined));
  return node;
}
const SEARCH_ICON =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>';

/* ---------- Header ---------- */
// Where scroll-driven animations run, site.css moves the reading bar and lights the cube's faces with the scroll
// position on the compositor, and no script runs while the page scrolls. Elsewhere a scroll frame does it here.
const timeline = CSS.supports("animation-timeline: scroll()");
const bar = timeline ? null : $(".progress i");
// A face lights by fading in its lamp (layout.ts), on the compositor; without plus-lighter, by changing its fill.
const plusLighter = CSS.supports("mix-blend-mode: plus-lighter");
const faces = calm || (timeline && plusLighter) ? [] : plusLighter ? $$(".top .lamp") : $$(".top .mark .f");
// The header turns solid once the page has moved 24 px: a marker over the page's first 24 px (site.css) has then
// left the window. The browser says so when it happens; nothing is measured on the frames in between.
document.body.classList.toggle("scrolled", scrollY > 24);
const top24 = el("span", { class: "scroll-mark", "aria-hidden": "true" });
document.body.append(top24);
new IntersectionObserver(([e]) => document.body.classList.toggle("scrolled", !e.isIntersecting)).observe(top24);
let queued = 0;
let lit = -1;
// Other scroll-frame work that measures the page (a docs page's contents rail, below) runs first, before the writes.
const measureFirst = [];
// Reads come before writes: a read after a write in the same frame (scrollY after the bar's transform, or the
// contents rail measuring headings after the header changed) made the browser recalculate style again in every
// scroll frame. The header is fixed, so its writes never move the page or change its height.
function scrolled() {
  queued = 0;
  for (const measure of measureFirst) measure();
  const y = scrollY;
  const room = bar ? document.documentElement.scrollHeight - innerHeight : 0;
  if (bar) bar.style.transform = `scaleX(${room > 0 ? Math.min(1, y / room) : 0})`;
  if (!faces.length) return;
  // The cube's faces take the light in turn as the page moves: top, right, left.
  const i = Math.floor(y / 220) % 3;
  if (i === lit) return;
  lit = i;
  faces.forEach((f, j) => f.classList.toggle("lit", j === [0, 2, 1][i]));
}
// The scroll frame is listened for only where something still needs it.
let listening = false;
function followScroll() {
  if (listening) return;
  listening = true;
  addEventListener("scroll", () => (queued ||= requestAnimationFrame(scrolled)), { passive: true });
}
if (bar || faces.length) followScroll();
scrolled();

const menu = $(".menu");
if (menu) {
  addEventListener("click", (event) => {
    if (menu.open && (!menu.contains(event.target) || event.target.closest("a"))) menu.open = false;
  });
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    menu.open = false;
    $("summary", menu).focus();
  });
}

/* ---------- Search engine ---------- */
let engine;
let attempts = 0;
// Some browsers remember a failed module fetch for the life of the page, so each retry asks for a new address.
function pagefind() {
  engine ??= import(`/pagefind/pagefind.js${attempts ? `?r=${attempts}` : ""}`).then(async (module) => {
    await module.options({ excerptLength: 24 });
    await module.init();
    return module;
  });
  return engine;
}
async function find(term) {
  try {
    const module = await pagefind();
    return (await module.search(term)).results;
  } catch (error) {
    engine = undefined;
    attempts++;
    throw error;
  }
}
async function load(results, from, to) {
  try {
    return await Promise.all(results.slice(from, to).map((r) => r.data()));
  } catch (error) {
    engine = undefined;
    attempts++;
    throw error;
  }
}
/** Pagefind escapes the source text and wraps matching words in mark elements. */
function excerpt(html) {
  const fragment = document.createDocumentFragment();
  const decoder = document.createElement("textarea");
  let parent = fragment;
  for (const part of html.split(/(<\/?mark>)/i)) {
    if (part === "<mark>") {
      parent = document.createElement("mark");
      fragment.append(parent);
    } else if (part === "</mark>") parent = fragment;
    else {
      decoder.innerHTML = part.replaceAll("<", "&lt;").replaceAll(">", "&gt;");
      parent.append(document.createTextNode(decoder.value));
    }
  }
  return fragment;
}
function hit(doc) {
  const best = doc.sub_results?.[0];
  const heading = best?.title && best.title !== doc.meta.title ? best.title : doc.meta.title;
  const text = el("p");
  text.append(excerpt(best?.excerpt || doc.excerpt));
  // The page title goes in the small line only when the match is a heading inside the page.
  return el(
    "a",
    { class: "hit", href: best?.url || doc.url },
    el("span", { class: "where" }, el("b", {}, doc.meta.part ?? "Docs"), heading !== doc.meta.title ? el("span", {}, doc.meta.title) : undefined),
    el("strong", {}, heading),
    text,
  );
}
function failure(retry) {
  const again = el("button", { type: "button", class: "btn sm go" }, "Try again");
  again.addEventListener("click", retry);
  return el("div", { class: "note" }, el("p", {}, "The search index could not be fetched."), again);
}

/* ---------- Palette ---------- */
let palette;
function buildPalette() {
  const input = el("input", {
    type: "search",
    "aria-label": "Search the docs",
    role: "combobox",
    "aria-expanded": "true",
    "aria-controls": "palette-hits",
    "aria-autocomplete": "list",
    placeholder: "Search the docs: a function, a crate, a term",
    autocomplete: "off",
    spellcheck: "false",
    maxlength: "240",
  });
  const hits = el("div", { class: "hits", id: "palette-hits", role: "listbox", "aria-label": "Results" });
  const all = el("a", { href: "/search/" }, "All results");
  const q = el("div", { class: "q" });
  q.innerHTML = SEARCH_ICON;
  q.append(input);
  const close = el("button", { type: "button", class: "esc", "aria-label": "Close search" }, matchMedia("(hover: none)").matches ? "Close" : "Esc");
  q.append(close);
  const key = (k, what) => el("span", {}, el("kbd", {}, k), ` ${what}`);
  const dialog = el("dialog", { class: "palette", "aria-label": "Search the docs" }, q, hits, el("div", { class: "keys" }, key("↑ ↓", "choose"), key("↵", "open"), all));
  document.body.append(dialog);
  let revision = 0;
  let timer = 0;
  let active = -1;
  const options = () => $$(".hit", hits);
  const choose = (i) => {
    const list = options();
    if (!list.length) return;
    active = (i + list.length) % list.length;
    list.forEach((o, j) => o.setAttribute("aria-selected", String(j === active)));
    input.setAttribute("aria-activedescendant", list[active].id);
    list[active].scrollIntoView({ block: "nearest" });
  };
  const show = (nodes) => {
    hits.replaceChildren(...nodes);
    options().forEach((o, i) => {
      o.id = `hit-${i}`;
      o.setAttribute("role", "option");
      o.setAttribute("aria-selected", "false");
      o.tabIndex = -1;
      o.addEventListener("pointermove", () => {
        if (active !== i) choose(i);
      });
    });
    active = -1;
    if (options().length) choose(0);
    else input.removeAttribute("aria-activedescendant");
  };
  const idle = () => {
    const row = el("div", { class: "suggest" });
    for (const term of ["broadcast", "PCG64DXSM", "hardened mode", "float16", "divergence", "einsum", "npz", "SeedSequence"]) {
      const b = el("button", { type: "button" }, term);
      b.addEventListener("click", () => {
        input.value = term;
        input.focus();
        run();
      });
      row.append(b);
    }
    show([el("p", { class: "note" }, "Every section of the README, as a book."), row]);
  };
  async function search(term, mine) {
    show([el("p", { class: "note" }, "Searching…")]);
    try {
      const docs = await load(await find(term), 0, 10);
      if (mine !== revision) return;
      show(docs.length ? docs.map(hit) : [el("p", { class: "note" }, "Nothing matches. Try a shorter phrase.")]);
    } catch {
      if (mine === revision) show([failure(run)]);
    }
  }
  function run() {
    const term = input.value.trim();
    const mine = ++revision;
    clearTimeout(timer);
    all.href = term ? `/search/?q=${encodeURIComponent(term)}` : "/search/";
    if (!term) return idle();
    timer = setTimeout(() => search(term, mine), 130);
  }
  input.addEventListener("input", run);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      choose(active + (e.key === "ArrowDown" ? 1 : -1));
    } else if (e.key === "Escape") {
      e.preventDefault();
      dialog.close();
    } else if (e.key === "Enter") {
      e.preventDefault();
      const target = options()[active];
      if (target) target.click();
      else if (input.value.trim()) location.assign(all.href);
    }
  });
  hits.addEventListener("click", (e) => {
    if (e.target.closest(".hit")) dialog.close();
  });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
  idle();
  return { dialog, input };
}
function openPalette() {
  palette ??= buildPalette();
  if (palette.dialog.open) return;
  palette.dialog.showModal();
  palette.input.focus();
  palette.input.select();
}
const query = $("#query");
for (const link of $$("[data-palette]"))
  link.addEventListener("click", (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
    e.preventDefault();
    if (query) query.focus();
    else openPalette();
  });
addEventListener("keydown", (e) => {
  const slash = e.key === "/" && !e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey;
  const k = e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey;
  if (!slash && !k) return;
  if (slash && e.target.closest?.("input, textarea, select, [contenteditable]")) return;
  e.preventDefault();
  if (query) query.focus();
  else openPalette();
});

/* ---------- Search page ---------- */
if (query) {
  const results = $("#results");
  const status = $("#status");
  let revision = 0;
  let timer = 0;
  async function search(term, mine) {
    if (!term) return;
    try {
      const list = await find(term);
      if (mine !== revision) return;
      results.replaceChildren();
      let offset = 0;
      const more = async () => {
        const docs = await load(list, offset, offset + 12);
        if (mine !== revision) return;
        results.append(...docs.map(hit));
        offset += docs.length;
        status.textContent = list.length ? `${offset} of ${list.length} matching sections` : "No matching sections. Try a shorter phrase.";
        if (offset < list.length) {
          const button = el("button", { type: "button", class: "btn" }, "Show more");
          button.addEventListener("click", () => {
            button.remove();
            more().catch(() => fail(mine));
          });
          results.append(button);
        }
      };
      await more();
    } catch {
      fail(mine);
    }
  }
  function fail(mine) {
    if (mine !== revision) return;
    status.textContent = "";
    results.replaceChildren(failure(() => update(true)));
  }
  function update(now = false) {
    const term = query.value.trim();
    const mine = ++revision;
    clearTimeout(timer);
    if (!term) results.replaceChildren();
    status.textContent = term ? "Searching…" : "";
    if (now) void search(term, mine);
    else timer = setTimeout(() => search(term, mine), 160);
  }
  function remember() {
    const url = new URL(location.href);
    if (query.value.trim()) url.searchParams.set("q", query.value.trim());
    else url.searchParams.delete("q");
    history.replaceState(null, "", url);
  }
  query.addEventListener("input", () => {
    remember();
    update();
  });
  query.form.addEventListener("submit", (e) => {
    e.preventDefault();
    remember();
    update(true);
  });
  const restore = () => {
    query.value = new URL(location.href).searchParams.get("q") ?? "";
    update(true);
  };
  addEventListener("popstate", restore);
  restore();
}

/* ---------- Reader ---------- */
const article = $(".reading");
if (article) {
  for (const button of $$(".code .copy")) {
    button.hidden = false;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("code", button.parentElement).textContent);
        button.textContent = "Copied";
      } catch {
        button.textContent = "Copy failed";
      }
      setTimeout(() => (button.textContent = "Copy"), 1600);
    });
  }
  // Contents: the heading being read, kept in view inside its rail.
  const rail = $(".rail.toc");
  const links = rail ? $$("a", rail) : [];
  const marks = links.map((a) => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  let now = -1;
  const follow = () => {
    let i = -1;
    for (let j = 0; j < marks.length; j++) {
      if (!marks[j] || marks[j].getBoundingClientRect().top > 150) break;
      i = j;
    }
    if (i === now) return;
    links[now]?.removeAttribute("aria-current");
    links[i]?.setAttribute("aria-current", "true");
    now = i;
  };
  if (links.length) {
    // Runs in the header's scroll frame, before the header's writes.
    measureFirst.push(follow);
    followScroll();
    follow();
  }
  // The current page's entry in the parts rail, scrolled into the rail's view without moving the page.
  const part = $(".rail.part");
  const here = part && $("[aria-current]", part);
  if (here) part.scrollTop = here.offsetTop - part.clientHeight * 0.35;
}
