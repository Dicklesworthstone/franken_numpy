/**
 * Verify everything: every NumPy answer the page carries, re-derived by FrankenNumPy's crates in the reader's tab and
 * compared with NumPy's exactly (client/verify.ts, the same checks the hero's console runs). One cell a check, on one
 * canvas per kind: random streams, promotion pairs, .npy files, hostile-file verdicts and million-draw histograms.
 *
 * The reader arrives at a finished grid. If the hero's console has already run the checks, the grid shows that run
 * (`lastRun`); if not, the figure runs them itself when it mounts, about a viewport before it is seen, and draws the
 * result in one update when the last reply is in. Only "Run again in a new order", a reader's click, fills the grid
 * as replies arrive, painted at most every 100 ms.
 */
import { warm } from "../client/engine";
import { checks, KINDS, lastRun, ORDER, oracle as loadOracle, runner, type Check, type Kind, type Progress, type Result, type Runner, type Sources } from "../client/verify";
import { $, $$, embedded, escape, grouped, quietUntilUsed } from "./lib";

/** A kind's block of cells: `cols` columns of `rows` cells, filled column by column in the checks' own order. */
export interface Block {
  kind: Kind;
  cols: number;
  rows: number;
}

/**
 * The blocks for a list of checks. A column holds the checks that share a stream, a dtype or a file layout: a random
 * stream's column is one generator and seed (its rows the methods), a promotion column is one dtype, an .npy column is
 * one dtype (its rows the shapes and orders). Hostile files and histograms are one row each.
 */
export function blocks(list: readonly Check[]): Block[] {
  const column = (c: Check) =>
    c.kind === "rng" ? c.id.split("/").slice(0, 3).join("/") : c.kind === "promotion" ? c.id.split("/")[1]! : c.kind === "npy" ? String(c.request.descr) : c.id;
  return ORDER.map((kind) => {
    const mine = list.filter((c) => c.kind === kind);
    const first = mine[0] ? column(mine[0]) : "";
    let rows = 0;
    while (rows < mine.length && column(mine[rows]!) === first) rows++;
    rows = Math.max(1, rows);
    return { kind, cols: Math.ceil(mine.length / rows), rows };
  });
}

/** What the figure's markup carries: the blocks, their counts, and the build's own run of the checks for the no-JS view. */
export function figureHtml(o: { blocks: Block[]; totals: Record<Kind, number>; same: number; total: number; numpy: string }) {
  const group = (b: Block) => {
    const k = KINDS[b.kind];
    // Each count sits in a box as wide as its total, so the line never moves when the count is written.
    const of = grouped(o.totals[b.kind]);
    return `<div class="vf-g" data-kind="${b.kind}" style="--cols:${b.cols};--rows:${b.rows}"><p class="vf-gh"><span class="vf-gname">${escape(k.name)}</span><span class="vf-gsub"><span class="vf-crate">${escape(k.crate)}</span><b class="vf-gn"><span data-gn style="min-width:${of.length}ch">…</span>/${grouped(o.totals[b.kind])}</b></span></p><canvas class="vf-cv" data-grid="${b.kind}" data-cols="${b.cols}" data-rows="${b.rows}" tabindex="0" role="img" aria-label="${o.totals[b.kind]} ${escape(k.name.toLowerCase())}, one cell each. Arrow keys step through them."></canvas></div>`;
  };
  return `<div class="vf" data-verify data-numpy="${escape(o.numpy)}"><div class="vf-top"><p class="vf-total"><b class="vf-n" data-n style="min-width:${grouped(o.total).length}ch">…</b><span class="vf-of">/ ${grouped(o.total)}</span></p><p class="vf-say" data-say><span data-js>Re-deriving each answer in your tab…</span><span data-nojs>This page’s engine re-derived ${grouped(o.same)} of ${grouped(o.total)} identically when the page was built; with JavaScript on, your tab does it again.</span></p><button type="button" class="vf-again" data-again><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h3.5c4.5 0 4.5 10 9 10H20M4 17h3.5c1.6 0 2.6-1.3 3.4-3M13.1 10c.8-1.7 1.8-3 3.4-3H20M17 4l3 3-3 3M17 14l3 3-3 3"/></svg>Run again in a new order</button></div><div class="vf-groups">${o.blocks
    .map(group)
    .join("")}</div><p class="vf-read" data-read><span class="vf-rk">Point at a cell to see the call it checks.</span><code class="vf-rc">&nbsp;</code></p></div>`;
}

/** Engine time as the status line prints it. */
const took = (ms: number) => (ms < 1000 ? `${Math.max(ms, 0.1).toFixed(ms < 10 ? 1 : 0)} ms` : `${(ms / 1000).toFixed(2)} s`);

/** What a check compared, in a few words, once its reply is in. */
function compared(r: Result) {
  const c = r.check;
  const yes = r.same ? "identical" : "differs";
  switch (c.kind) {
    case "rng":
      return `${c.size} draws, all 64 bits ${r.same ? "NumPy’s" : "compared: differs"}`;
    case "promotion":
      return `→ ${escape(String(c.expected))}, ${yes}`;
    case "npy":
      return `${grouped(c.size)} bytes, byte for byte ${yes}`;
    case "hostile": {
      const n = c.expected as { loaded: boolean; exception?: string };
      return r.same ? (n.loaded ? "both load it, same shape and dtype" : `both refuse it (NumPy: ${escape(n.exception ?? "an error")})`) : "the verdicts differ";
    }
    case "hist":
      return `every bin count, mean and std bit for bit: ${yes}`;
  }
}

const COLOURS = { wait: "rgba(144, 162, 184, 0.16)", differ: "#fb7185", ring: "#e6eef7" };
/** Identical is green in every block, a shade of its own for each kind so the blocks read apart. */
const SAME: Record<Kind, string> = { rng: "#4ade80", promotion: "#34d399", npy: "#2dd4bf", hostile: "#a3e635", hist: "#86efac" };

export default async function verify(root: HTMLElement) {
  warm();
  const box = $(root, "[data-verify]");
  const big = $(box, "[data-n]");
  const say = $(box, "[data-say]");
  const again = $<HTMLButtonElement>(box, "[data-again]");
  const read = $(box, "[data-read]");
  const src = embedded<Sources>(root, "verify-urls");
  const numpy = box.dataset.numpy ?? "";
  quietUntilUsed(root, read, say);

  /* ---------- The grid: one canvas a kind, each cell 0 waiting, 1 identical, 2 differs ---------- */
  interface Grid {
    kind: Kind;
    canvas: HTMLCanvasElement;
    count: HTMLElement;
    cols: number;
    rows: number;
    state: Uint8Array;
    /** The cell under the pointer or the keyboard's cursor, or -1. */
    at: number;
    /** The canvas's size in CSS pixels, from its ResizeObserver. */
    w: number;
    h: number;
  }
  const grids = new Map<Kind, Grid>();
  for (const g of $$(box, ".vf-g")) {
    const canvas = $<HTMLCanvasElement>(g, "canvas");
    const cols = Number(canvas.dataset.cols);
    const rows = Number(canvas.dataset.rows);
    grids.set(g.dataset.kind as Kind, { kind: g.dataset.kind as Kind, canvas, count: $(g, "[data-gn]"), cols, rows, state: new Uint8Array(cols * rows), at: -1, w: 0, h: 0 });
  }

  function draw(grid: Grid) {
    const { canvas, cols, rows, state, w, h } = grid;
    if (!w || !h) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const W = Math.round(w * ratio);
    const H = Math.round(h * ratio);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    const ctx = canvas.getContext("2d")!;
    ctx.clearRect(0, 0, W, H);
    const pw = W / cols;
    const ph = H / rows;
    const gap = Math.max(1, Math.round(Math.min(pw, ph) * 0.16));
    const r = Math.min(pw, ph) >= 9 ? Math.min(pw, ph) * 0.2 : 0;
    const total = cells(grid.kind);
    for (let i = 0; i < total; i++) {
      const x = Math.floor(i / rows) * pw;
      const y = (i % rows) * ph;
      ctx.fillStyle = state[i] === 1 ? SAME[grid.kind] : state[i] === 2 ? COLOURS.differ : COLOURS.wait;
      ctx.beginPath();
      ctx.roundRect(x + gap / 2, y + gap / 2, pw - gap, ph - gap, r);
      ctx.fill();
    }
    if (grid.at >= 0) {
      const x = Math.floor(grid.at / rows) * pw;
      const y = (grid.at % rows) * ph;
      ctx.strokeStyle = COLOURS.ring;
      ctx.lineWidth = Math.max(1.5, ratio * 1.2);
      ctx.beginPath();
      ctx.roundRect(x + gap / 4, y + gap / 4, pw - gap / 2, ph - gap / 2, r);
      ctx.stroke();
    }
  }
  const drawAll = () => grids.forEach(draw);
  // Sizes come from the browser after layout, so nothing here reads layout itself.
  const sizes = new ResizeObserver((entries) => {
    for (const e of entries) {
      const grid = [...grids.values()].find((g) => g.canvas === e.target);
      if (!grid) continue;
      grid.w = e.contentRect.width;
      grid.h = e.contentRect.height;
      draw(grid);
    }
  });
  for (const g of grids.values()) sizes.observe(g.canvas);

  /* ---------- The checks: where each one's cell is ---------- */
  let list: Check[] = [];
  /** Each check's cell: its kind's grid and its place in the kind's canonical order. */
  const cellOf = new Map<string, [Kind, number]>();
  const byCell = new Map<string, Check>();
  const results = new Map<string, Result>();
  const cells = (kind: Kind) => list.filter((c) => c.kind === kind).length || grids.get(kind)!.state.length;
  function place(all: Check[]) {
    list = all;
    const seen: Record<string, number> = {};
    for (const c of all) {
      const i = (seen[c.kind] = (seen[c.kind] ?? -1) + 1);
      cellOf.set(c.id, [c.kind, i]);
      byCell.set(`${c.kind}/${i}`, c);
    }
  }
  function record(rs: readonly Result[]) {
    for (const r of rs) {
      results.set(r.check.id, r);
      const at = cellOf.get(r.check.id);
      if (at) grids.get(at[0])!.state[at[1]] = r.same ? 1 : 2;
    }
  }
  function clear() {
    results.clear();
    for (const g of grids.values()) g.state.fill(0);
  }

  /* ---------- The words around it ---------- */
  function tallies(p: Progress) {
    big.textContent = grouped(p.same);
    for (const g of grids.values()) {
      const t = p.kinds[g.kind];
      g.count.textContent = grouped(t.same);
    }
  }
  function finish(p: Progress, replay: boolean) {
    tallies(p);
    if (p.state === "failed") {
      say.textContent = `The engine did not run: ${p.failure ?? "no answer"}.`;
      return;
    }
    say.innerHTML = `${p.differ ? `<b class="bad">${grouped(p.differ)} differ</b> from NumPy ${escape(numpy)}` : `<b class="ok">identical</b> to NumPy ${escape(numpy)}`}${replay ? ", in a new order" : ""} · engine time <span class="tm">${took(p.engineMs)}</span>`;
  }

  /* ---------- Reading a cell ---------- */
  function show(grid: Grid, i: number) {
    for (const g of grids.values()) {
      if (g !== grid && g.at >= 0) {
        g.at = -1;
        draw(g);
      }
    }
    grid.at = i;
    draw(grid);
    const check = byCell.get(`${grid.kind}/${i}`);
    if (!check) return;
    const r = results.get(check.id);
    const k = KINDS[grid.kind];
    read.innerHTML = `<span class="vf-rk"><b class="${r ? (r.same ? "ok" : "bad") : ""}">${r ? (r.same ? "✓" : "≠") : "…"}</b> ${escape(k.crate)} · ${r ? compared(r) : "waiting for its reply"}</span><code class="vf-rc">${escape(check.python)}</code>`;
  }
  for (const grid of grids.values()) {
    const { canvas } = grid;
    // A mouse reads a cell by pointing at it; a finger, by tapping it.
    const point = (e: PointerEvent) => {
      if (!grid.w) return;
      const col = Math.min(grid.cols - 1, Math.max(0, Math.floor((e.offsetX / grid.w) * grid.cols)));
      const row = Math.min(grid.rows - 1, Math.max(0, Math.floor((e.offsetY / grid.h) * grid.rows)));
      const i = col * grid.rows + row;
      if (i !== grid.at && i < cells(grid.kind)) show(grid, i);
    };
    canvas.addEventListener("pointermove", (e) => e.pointerType !== "touch" && point(e));
    canvas.addEventListener("pointerdown", point);
    canvas.addEventListener("pointerleave", () => {
      if (document.activeElement === canvas) return;
      grid.at = -1;
      draw(grid);
    });
    canvas.addEventListener("focus", () => show(grid, Math.max(0, grid.at)));
    canvas.addEventListener("blur", () => {
      grid.at = -1;
      draw(grid);
    });
    canvas.addEventListener("keydown", (e) => {
      const n = cells(grid.kind);
      const i = Math.max(0, grid.at);
      const to =
        e.key === "ArrowDown" ? i + 1 : e.key === "ArrowUp" ? i - 1 : e.key === "ArrowRight" ? i + grid.rows : e.key === "ArrowLeft" ? i - grid.rows : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : null;
      if (to === null) return;
      e.preventDefault();
      show(grid, Math.min(n - 1, Math.max(0, to)));
    });
  }

  /* ---------- Running ---------- */
  let run: Runner | undefined;
  // A new run makes the replies of the one before it stale.
  let generation = 0;
  const start = (order: Check[], chunk: number, gap: number) => {
    run?.pause();
    const mine = ++generation;
    run = runner(order, { chunk, gap, onProgress: (p, rs) => mine === generation && onProgress(p, rs) });
    run.start();
  };
  let replay = false;
  let paintTimer = 0;
  let lastPaint = 0;
  /** During a replay, at most one paint every 100 ms (a few ms more, for the timer's own slack). */
  function paintSoon() {
    if (paintTimer) return;
    const wait = Math.max(0, 104 - (performance.now() - lastPaint));
    paintTimer = window.setTimeout(() => {
      paintTimer = 0;
      lastPaint = performance.now();
      drawAll();
      if (run) tallies(run.progress);
    }, wait);
  }
  function onProgress(p: Progress, rs: Result[]) {
    record(rs);
    if (p.state === "done" || p.state === "failed") {
      clearTimeout(paintTimer);
      paintTimer = 0;
      drawAll();
      finish(p, replay);
      return;
    }
    // The first run draws nothing until its last reply: the reader arrives at the finished grid. A replay, which the
    // reader asked for, fills in as it goes.
    if (replay && rs.length) paintSoon();
  }

  /** A new order: the kinds in a shuffled order, each kind's checks shuffled, the million-draw ones still last. */
  function shuffled(all: Check[]) {
    const mix = <T>(xs: T[]) => {
      for (let i = xs.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [xs[i], xs[j]] = [xs[j]!, xs[i]!];
      }
      return xs;
    };
    const light = mix(ORDER.slice()).flatMap((k) => mix(all.filter((c) => c.kind === k && !c.heavy)));
    return [...light, ...mix(all.filter((c) => c.heavy))];
  }

  again.addEventListener("click", async () => {
    if (!list.length) return;
    replay = true;
    clear();
    drawAll();
    big.textContent = "0";
    for (const g of grids.values()) g.count.textContent = "0";
    say.textContent = "Running again, in a new order…";
    // Groups of 40 a little apart, so the grid visibly fills; a figure's own request waits behind one group at most.
    start(shuffled(list), 40, 60);
  });

  // The hero's console may have run every check already: show that run, in one update.
  const done = lastRun();
  try {
    place(checks(await loadOracle(src)));
  } catch (e) {
    say.textContent = `NumPy’s answers did not load: ${e instanceof Error ? e.message : String(e)}`;
    return;
  }
  const finished = done ?? lastRun();
  if (finished) {
    record(finished.results);
    drawAll();
    finish(finished.progress, false);
    return;
  }
  // Otherwise run them now, in large groups, and draw once at the end.
  start(list, 120, 0);
}
