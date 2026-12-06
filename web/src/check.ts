/** Checks the built site: one h1 per page, unique ids, every internal link and anchor, the share cards, and search coverage. */
import { existsSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import assert from "node:assert/strict";
import { host, origin } from "./layout";

const root = resolve(import.meta.dir, "..");
const out = resolve(root, process.env.OUT_DIR ?? "out");

const pages = new Map<string, { links: Set<string>; ids: Set<string> }>();
let indexed = 0;
const strict = process.env.CHECK_SHARE !== "0";
for (const path of new Bun.Glob("**/*.html").scanSync({ cwd: out })) {
  const url = "/" + path.replace(/index\.html$/, "");
  const links = new Set<string>();
  const ids = new Set<string>();
  const cards = new Map<string, string>();
  let titles = 0;
  // A docs page's tagline, as its deck prints it under the title (src/docs.ts).
  let deck: string | undefined;
  const page = new HTMLRewriter()
    .on("[id]", {
      element(el) {
        const id = el.getAttribute("id")!;
        assert(!ids.has(id), `${url} repeats #${id}`);
        ids.add(id);
      },
    })
    .on("[href], [src]", {
      element(el) {
        links.add((el.getAttribute("href") ?? el.getAttribute("src"))!);
      },
    })
    .on("[data-src]", {
      element(el) {
        links.add(el.getAttribute("data-src")!);
      },
    })
    .on("meta[property], meta[name]", {
      element(el) {
        cards.set((el.getAttribute("property") ?? el.getAttribute("name"))!, el.getAttribute("content") ?? "");
      },
    })
    .on("h1", {
      element() {
        titles++;
      },
    })
    .on("p.deck", {
      text(t) {
        deck = (deck ?? "") + t.text;
      },
    })
    .on("[data-pagefind-body]", {
      element() {
        indexed++;
      },
    })
    .transform(new Response(Bun.file(join(out, path))));
  await page.text();
  assert.equal(titles, 1, `${url} needs exactly one h1`);
  // Every docs page describes itself by its tagline, in search results and link previews alike.
  if (/^\/docs\/[^/]+\/$/.test(url)) {
    assert(deck?.trim(), `${url} has no tagline: add one to \`taglines\` in src/docs.ts`);
    for (const key of ["description", "og:description", "twitter:description"]) {
      assert.equal(cards.get(key), deck, `${url}'s ${key} is not its tagline`);
    }
  }
  for (const key of ["og:image", "twitter:image"]) {
    const card = cards.get(key) ?? "";
    assert(card.startsWith(host + "/media/share/"), `${url} has no ${key}`);
    assert(cards.get(key + ":alt"), `${url} does not describe its ${key}`);
    const file = join(out, new URL(card).pathname);
    if (strict) {
      assert(existsSync(file) && /\?v=\w+$/.test(card), `${card} is missing: run \`bun run stills\``);
      const bytes = readFileSync(file);
      assert(bytes.length > 20_000 && bytes[0] === 0xff && bytes[1] === 0xd8, `${card} is not a JPEG`);
    }
  }
  pages.set(url, { links, ids });
}

let checked = 0;
for (const [source, { links }] of pages) {
  for (const link of links) {
    const dest = new URL(link, origin + source);
    if (dest.origin !== origin) continue;
    if (source === "/404.html" && dest.pathname === "/404/") continue;
    if (dest.pathname.startsWith("/pagefind/")) continue;
    const found = pages.get(dest.pathname);
    if (found && dest.hash) {
      assert(found.ids.has(decodeURIComponent(dest.hash.slice(1))), `${source} links to a missing anchor ${dest.pathname}${dest.hash}`);
    } else if (!found) {
      assert(statSync(join(out, decodeURIComponent(dest.pathname)), { throwIfNoEntry: false })?.isFile(), `${source} links to missing ${dest.pathname}`);
    }
    checked++;
  }
}
const searchIndex = join(out, "pagefind/pagefind-entry.json");
if (existsSync(searchIndex)) {
  const search = JSON.parse(readFileSync(searchIndex, "utf8"));
  assert.equal(search.languages.en.page_count, indexed, "Search missed some docs pages");
}
console.log(`Checked ${pages.size} pages, ${checked} internal references, ${indexed} indexed docs pages.`);
