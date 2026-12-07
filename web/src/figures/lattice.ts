/**
 * The hero. Three live parts, all answered by FrankenNumPy's crates compiled to WebAssembly in this tab:
 *
 * - The scene (client/hero-scene.ts): two operands broadcast to one result, drawn as isometric blocks of array
 *   cells over a lattice floor, from fnp-ndarray's answer for each pair of shapes. It draws on its own thread
 *   (client/hero-worker.ts) where the browser can hand it the canvas, otherwise here through `loop`; either way only
 *   while the hero is on screen and the tab is showing, and as one still picture under reduced motion.
 * - The console's tally (client/verify.ts): every NumPy answer the page carries that the engine can re-derive bit
 *   for bit, checked a few dozen at a time once the page has loaded, while the hero is on screen.
 * - The console's broadcast playground: fnp-ndarray (broadcast_shapes, contiguous_strides, broadcast_strides) and
 *   fnp-dtype (promote) answer every change; the scene then draws the reader's own pair.
 */
import { call, warm } from "../client/engine";
import type { Box, Case } from "../client/hero-scene";
import type { HeroMessage } from "../client/hero-worker";
import { checks, KINDS, ORDER, oracle as loadOracle, runner, type Progress, type Result as Checked, type Runner, type Sources } from "../client/verify";
import { $, $$, embedded, escape, failure, fmtShape, grouped, loop, powers, quietUntilUsed, reduced, shown } from "./lib";

declare const FNP_HERO_WORKER: string;

interface Operand {
  shape: number[];
  dtype: string;
  strides: number[];
  broadcast_strides: number[];
  stored: number;
}
export interface Result {
  ok: boolean;
  shape?: number[];
  dtype?: string;
  count?: number;
  operands?: Operand[];
  error?: { kind: string; message: string };
  /** The whole call, from the page's side: the worker, the instance and the engine together. */
  ms: number;
  /** The engine's own time for the broadcast, as it timed it (a reply that broadcast carries one). */
  kernelMs?: number;
}

/** "4, 1" or "(4,1)" or "4 1" or "" → [4, 1]; null when it is not a shape. */
function parseShape(text: string): number[] | null {
  const t = text.replace(/[()[\]]/g, " ").trim();
  if (!t || t === ",") return [];
  const parts = t.split(/[\s,]+/).filter(Boolean);
  if (parts.length > 8) return null;
  const out: number[] = [];
  for (const p of parts) {
    if (!/^\d{1,7}$/.test(p)) return null;
    out.push(Number(p));
  }
  return out;
}
const numpyShape = (s: number[]) => `(${s.join(",")}${s.length === 1 ? "," : ""})`;

/** The request for two shapes and dtypes. */
export const request = (a: number[], b: number[], da: string, db: string) => ({ shapes: [a, b], dtypes: [da, db] });

/*
 * What the console says for a result that broadcast. The build writes these for the first operands into the page
 * (home.ts), so the console has its height before the engine answers.
 */
/** The result's shape and dtype. */
export const mainHtml = (r: Result) => `${escape(fmtShape(r.shape!))} <span class="dt">${escape(r.dtype!)}</span>`;
/** Its element count, and each operand's strides. */
export function detailHtml(r: Result) {
  const strideText = (o: Operand) =>
    o.broadcast_strides.length
      ? `(${o.broadcast_strides.map((s) => (s === 0 ? '<span class="z">0</span>' : String(s))).join(", ")}${o.broadcast_strides.length === 1 ? "," : ""}) bytes`
      : "() a scalar";
  const [oa, ob] = r.operands!;
  return `<dt>Elements</dt><dd>${grouped(r.count!)}</dd><dt>A strides</dt><dd>${strideText(oa!)} · stores ${grouped(oa!.stored)}</dd><dt>B strides</dt><dd>${strideText(ob!)} · stores ${grouped(ob!.stored)}</dd>`;
}
/** What the zero strides mean for it, in the slot that otherwise gives NumPy's error. */
export function noteHtml(r: Result) {
  const [oa, ob] = r.operands!;
  const zeros = r.operands!.some((o) => o.broadcast_strides.includes(0));
  return r.count === 0
    ? "The result is empty: an axis of length 0 stays 0 when broadcast, so there is nothing to read. NumPy gives an empty array strides of 0 too."
    : zeros
      ? `A zero stride repeats a value without copying it: ${grouped(r.count!)} results are read from ${grouped(oa!.stored)} + ${grouped(ob!.stored)} stored values.`
      : "No axis is repeated: every result cell reads a different stored value from each operand.";
}
/**
 * The line that says what ran and, for a result, how long the engine itself took. A browser's clock moves in steps of
 * 0.1 ms or coarser (performance.now() without cross-origin isolation), so a time under 1 ms is said as that. A
 * refusal carries no time of the engine's, and the round trip through the worker is not the engine's time.
 */
export const engineHtml = (r: Result) =>
  r.error?.kind === "engine"
    ? "Computed when you change an operand, by the crates compiled to WebAssembly."
    : `<span class="on">●</span> fnp-ndarray + fnp-dtype · WebAssembly${r.kernelMs === undefined ? "" : ` · ${r.kernelMs < 1 ? "under 1 ms" : `${r.kernelMs.toFixed(1)} ms`}`}`;

/** fnp-ndarray's answer for a pair of operands, as the scene draws it. */
const caseOf = (a: number[], b: number[], da: string, db: string, r: Result): Case => ({
  a,
  b,
  da,
  db,
  ok: r.ok && !!r.shape && !!r.operands,
  shape: r.shape,
  dtype: r.dtype,
  count: r.count,
  operands: r.operands?.map((o) => ({ shape: o.shape, dtype: o.dtype, broadcast_strides: o.broadcast_strides, stored: o.stored })),
  error: r.error?.kind,
});

/** Runs `fn` once the page has loaded and the main thread is idle, so nothing here competes with the first paint. */
function afterLoad(fn: () => void) {
  const idle = () => ("requestIdleCallback" in window ? requestIdleCallback(() => fn(), { timeout: 1500 }) : setTimeout(fn, 200));
  if (document.readyState === "complete") idle();
  else addEventListener("load", idle, { once: true });
}

/* ---------- The scene ---------- */
/** At most this many backing pixels: on a large or dense screen the scene is drawn a little softer, not slower. */
const MAX_PIXELS = 2_400_000;

function scene(field: HTMLElement) {
  const canvas = $<HTMLCanvasElement>(field, "canvas");
  const stageIn = $(field, "[data-stage-in]");
  const small = matchMedia("(max-width: 999px)");
  /** The canvas's size and where the blocks go in it: read when the size changes, never per frame. */
  const measure = (): Box => {
    const c = canvas.getBoundingClientRect();
    const s = stageIn.getBoundingClientRect();
    const w = Math.max(1, c.width);
    const h = Math.max(1, c.height);
    const ratio = Math.max(1, Math.min(devicePixelRatio || 1, 2, Math.sqrt(MAX_PIXELS / (w * h))));
    return { w, h, ratio, stage: [s.left - c.left, s.top - c.top, s.width, s.height], small: small.matches };
  };
  const still = reduced();
  let send: (m: HeroMessage) => void;

  if ("transferControlToOffscreen" in canvas && typeof OffscreenCanvas === "function") {
    // Its own thread: the page's main thread only says what to draw and when.
    const worker = new Worker(FNP_HERO_WORKER, { name: "fnp-hero" });
    const off = canvas.transferControlToOffscreen();
    worker.postMessage({ type: "init", canvas: off, box: measure(), still, font: "/fonts/mono-latin.woff2" } satisfies HeroMessage, [off]);
    worker.onmessage = () => (field.dataset.live = "");
    send = (m) => worker.postMessage(m);
    shown(field, (on) => send({ type: "run", on }));
  } else {
    // Here, through `loop`: frames only while the hero is on screen; a still picture under reduced motion.
    const queue: HeroMessage[] = [];
    send = (m) => queue.push(m);
    void import("../client/hero-scene").then(({ createScene }) => {
      const draw = createScene(canvas, (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h }));
      let clock = 0;
      const frames = loop(field, (dt) => {
        clock += dt;
        // A picture that has stopped moving (a pair that does not broadcast) needs no more frames until it changes.
        if (!draw.frame(clock, still)) frames.running = false;
        field.dataset.live = "";
      });
      send = (m) => {
        if (m.type === "size") draw.resize(m.box);
        if (m.type === "cases") draw.show(m.cases, m.cycle);
        if (!still) frames.running = true;
        frames.poke();
      };
      draw.resize(measure());
      for (const m of queue) send(m);
    });
  }
  new ResizeObserver(() => send({ type: "size", box: measure() })).observe(field);
  return { show: (cases: Case[], cycle: boolean) => send({ type: "cases", cases, cycle }) };
}

/* ---------- The tally ---------- */
function tally(root: HTMLElement) {
  const panel = $(root, '[data-panel="verify"]');
  const n = $(panel, "[data-n]");
  const state = $(panel, "[data-state]");
  const ctl = $<HTMLButtonElement>(panel, "[data-ctl]");
  const kinds = Object.fromEntries(
    ORDER.map((k) => [k, { n: $(panel, `[data-k="${k}"]`), ok: $(panel, `[data-ok="${k}"]`), no: $(panel, `[data-no="${k}"]`) }]),
  );
  const chip = (name: string) => root.querySelector<HTMLElement>(`[data-chip="${name}"]`);
  const rngChip = chip("rng");
  const fileChip = chip("hostile");
  let run: Runner | undefined;
  let heroOn = false;
  let held = false; // paused by the reader, not by scrolling away
  let sameDraws = 0;
  let allDraws = 0;

  const ms = (x: number) => (x < 1 ? "under 1 ms" : `${x.toFixed(1)} ms`);
  function paint(p: Progress, results: Checked[]) {
    if (p.done === 0) {
      sameDraws = 0;
      allDraws = 0;
      for (const c of [rngChip, fileChip]) if (c) c.dataset.state = "pre";
    }
    n.textContent = grouped(p.same);
    for (const k of ORDER) {
      const t = p.kinds[k];
      const el = kinds[k]!;
      el.n.textContent = grouped(t.same);
      el.ok.style.transform = `scaleX(${t.total ? t.same / t.total : 0})`;
      el.no.style.transform = `scaleX(${t.total ? t.done / t.total : 0})`;
    }
    for (const r of results) {
      if (r.check.kind === "rng") {
        allDraws += r.check.size;
        if (r.same) sameDraws += r.check.size;
      }
      if (r.check.id === "hostile/size_overflow" && fileChip) {
        $(fileChip, "[data-v]").textContent = r.reply.ok ? "loaded" : r.reply.error?.kind === "engine" ? "not run" : "refused";
        fileChip.dataset.state = "post";
      }
    }
    if (rngChip && p.kinds.rng.done === p.kinds.rng.total && p.kinds.rng.total) {
      // Every draw the same: the count says it. Any that differ: how many of them are the same.
      $(rngChip, "[data-v]").textContent = sameDraws === allDraws ? grouped(allDraws) : `${grouped(sameDraws)}/${grouped(allDraws)}`;
      rngChip.dataset.state = "post";
    }
    const now = ORDER.find((k) => p.kinds[k].done < p.kinds[k].total);
    state.className = p.differ ? "bad" : p.state === "done" ? "ok" : "";
    state.textContent =
      p.state === "failed"
        ? `The engine did not run: ${p.failure}`
        : p.state === "paused"
          ? `Paused at ${grouped(p.done)} of ${grouped(p.total)}.`
          : p.state === "done"
            ? `${p.differ ? `${grouped(p.differ)} of ${grouped(p.total)} differ from NumPy` : `All ${grouped(p.total)} identical`} · engine time ${ms(p.engineMs)}`
            : `Re-deriving ${now ? KINDS[now].name.toLowerCase() : "answers"} in ${now ? KINDS[now].crate : "the engine"}…`;
    const mode = p.state === "done" || p.state === "failed" ? "again" : p.state === "paused" || held ? "play" : "pause";
    ctl.dataset.mode = mode;
    ctl.setAttribute("aria-label", mode === "again" ? "Run the check again" : mode === "play" ? "Resume the check" : "Pause the check");
  }

  ctl.addEventListener("click", () => {
    const mode = ctl.dataset.mode ?? "pause";
    if (mode === "pause") {
      held = true;
      if (run) run.pause();
      else {
        ctl.dataset.mode = "play";
        ctl.setAttribute("aria-label", "Resume the check");
      }
    } else {
      held = false;
      if (!run) {
        ctl.dataset.mode = "pause";
        ctl.setAttribute("aria-label", "Pause the check");
      } else if (mode === "again") run.restart();
      else run.start();
    }
  });
  // It runs while the hero is on screen, and waits while the reader is elsewhere on the page.
  shown(root, (on) => {
    heroOn = on;
    if (!run || held) return;
    if (on) run.start();
    else run.pause();
  });
  afterLoad(async () => {
    let list;
    try {
      list = checks(await loadOracle(embedded<Sources>(root, "verify-urls")));
    } catch (e) {
      state.textContent = `NumPy’s answers did not load: ${e instanceof Error ? e.message : String(e)}`;
      return;
    }
    // Groups of 40 distinct requests, each about a millisecond of the engine's time, a little apart: a figure's own
    // request waits behind at most one of them, and the reader sees the count climb.
    run = runner(list, { chunk: 40, gap: 110, onProgress: paint });
    paint(run.progress, []);
    state.textContent = "Ready.";
    if (heroOn && !held) run.start();
  });
}

/* ---------- The hero ---------- */
export default async function lattice(root: HTMLElement) {
  warm();
  const consoleEl = $(root, "[data-console]");
  const inputs = { a: $<HTMLInputElement>(consoleEl, '[data-shape="a"]'), b: $<HTMLInputElement>(consoleEl, '[data-shape="b"]') };
  const types = { a: $<HTMLSelectElement>(consoleEl, '[data-dtype="a"]'), b: $<HTMLSelectElement>(consoleEl, '[data-dtype="b"]') };
  const main = $(consoleEl, "[data-main]");
  const detail = $(consoleEl, "[data-detail]");
  const numpySays = $(consoleEl, "[data-numpy]");
  const engineLine = $(consoleEl, "[data-engine]");
  // The result and NumPy's side are announced once the reader changes an operand; the timing line is not.
  quietUntilUsed(root, main, numpySays);
  const presets = embedded<{ id: string; a: string; da: string; b: string; db: string }[]>(root, "presets");
  const presetButtons = $$<HTMLButtonElement>(consoleEl, "[data-preset]");

  /* ---------- Tabs ---------- */
  const tabs = $$<HTMLButtonElement>(consoleEl, '[role="tab"]');
  const panels = $$(consoleEl, '[role="tabpanel"]');
  let tab = "verify";
  let examples: Case[] = [];
  let mine: Case | undefined;
  let picture: ReturnType<typeof scene> | undefined;
  /** The scene shows the reader's own pair while the playground is open, and the examples otherwise. */
  const draw = () => {
    if (!picture) return;
    if (tab === "broadcast" && mine) picture.show([mine], false);
    else if (examples.length) picture.show(examples, true);
  };
  function select(name: string, focus = false) {
    tab = name;
    for (const t of tabs) {
      const on = t.dataset.tab === name;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      if (on && focus) t.focus();
    }
    for (const p of panels) {
      if (p.dataset.panel === name) delete p.dataset.off;
      else p.dataset.off = "";
    }
    draw();
  }
  for (const t of tabs) {
    t.addEventListener("click", () => select(t.dataset.tab!));
    t.addEventListener("keydown", (e) => {
      const i = tabs.indexOf(t);
      const to = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : null;
      if (to === null) return;
      e.preventDefault();
      select(tabs[(to + tabs.length) % tabs.length]!.dataset.tab!, true);
    });
  }

  /* ---------- The playground ---------- */
  let revision = 0;
  let timer = 0;
  function bad(which: "a" | "b", on: boolean) {
    const field = inputs[which].closest(".field") as HTMLElement;
    if (on) field.dataset.bad = "";
    else delete field.dataset.bad;
  }
  async function run() {
    const a = parseShape(inputs.a.value);
    const b = parseShape(inputs.b.value);
    bad("a", a === null);
    bad("b", b === null);
    // A newer request, valid or not, makes any reply still on its way stale.
    const ask = ++revision;
    if (!a || !b) {
      main.className = "verdict-main bad";
      main.textContent = "Type a shape such as 4, 1, or leave it empty for a scalar.";
      detail.hidden = true;
      numpySays.hidden = true;
      return;
    }
    // `call` never rejects: an engine that did not load comes back as an error of kind "engine".
    const r = (await call("broadcast", request(a, b, types.a.value, types.b.value))) as Result;
    if (ask !== revision) return;
    show(a, b, r);
  }
  function show(a: number[], b: number[], r: Result) {
    engineLine.innerHTML = engineHtml(r);
    mine = caseOf(a, b, types.a.value, types.b.value, r);
    if (r.ok && r.shape && r.operands) {
      main.className = "verdict-main";
      main.innerHTML = mainHtml(r);
      detail.innerHTML = detailHtml(r);
      detail.hidden = false;
      numpySays.hidden = false;
      numpySays.classList.add("note");
      numpySays.innerHTML = noteHtml(r);
    } else {
      const kind = r.error?.kind ?? "Error";
      main.className = "verdict-main bad";
      main.innerHTML =
        kind === "engine"
          ? `The engine did not run<br><span class="msg">${escape(failure(r, "fnp-ndarray"))}</span>`
          : `${escape(kind)}<br><span class="msg">${escape(r.error?.message ?? "")}</span>`;
      detail.hidden = true;
      numpySays.hidden = false;
      if (kind === "ShapeError::IncompatibleBroadcast") {
        numpySays.classList.remove("note");
        numpySays.innerHTML = `<b>NumPy raises</b> ValueError: operands could not be broadcast together with shapes ${escape(numpyShape(a))} ${escape(numpyShape(b))}`;
      } else if (kind === "ShapeError::Overflow") {
        // The shapes broadcast, but this page's 32-bit build cannot count the result.
        numpySays.classList.add("note");
        numpySays.innerHTML =
          "The shapes broadcast, but fnp-ndarray counts elements with a checked multiply in the machine’s size type. This page runs it as 32-bit WebAssembly, where the count stops at 4,294,967,295; a 64-bit build counts to " + powers("2^64 − 1.");
      } else if (kind === "engine") {
        // The engine's own message is already in the verdict line; nothing was asked of NumPy.
        numpySays.hidden = true;
      } else {
        numpySays.classList.add("note");
        numpySays.textContent = "fnp-ndarray refused this request.";
      }
    }
    draw();
  }
  const soon = () => {
    clearTimeout(timer);
    for (const p of presetButtons) p.setAttribute("aria-pressed", "false");
    timer = window.setTimeout(run, 140);
  };
  inputs.a.addEventListener("input", soon);
  inputs.b.addEventListener("input", soon);
  types.a.addEventListener("change", soon);
  types.b.addEventListener("change", soon);
  for (const button of presetButtons) {
    button.addEventListener("click", () => {
      const p = presets.find((q) => q.id === button.dataset.preset)!;
      inputs.a.value = p.a;
      inputs.b.value = p.b;
      types.a.value = p.da;
      types.b.value = p.db;
      for (const q of presetButtons) q.setAttribute("aria-pressed", String(q === button));
      void run();
    });
  }

  tally(root);
  // The scene starts once the page has loaded, with every example that broadcasts, answered by fnp-ndarray in one run.
  afterLoad(async () => {
    picture = scene($(root, "[data-field]"));
    const pairs = presets.flatMap((p) => {
      const a = parseShape(p.a);
      const b = parseShape(p.b);
      return a && b ? [{ a, b, da: p.da, db: p.db }] : [];
    });
    const r = await call("batch", { requests: pairs.map((p) => ({ op: "broadcast", ...request(p.a, p.b, p.da, p.db) })) });
    const replies = (r.ok && Array.isArray(r.replies) ? r.replies : []) as Result[];
    examples = pairs.flatMap((p, i) => (replies[i]?.ok ? [caseOf(p.a, p.b, p.da, p.db, replies[i]!)] : []));
    draw();
  });
  await run();
}
