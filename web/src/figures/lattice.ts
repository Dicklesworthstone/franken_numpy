/**
 * The hero: two operands broadcast to one result, drawn as isometric blocks of array
 * cells. fnp-ndarray (broadcast_shapes, contiguous_strides, broadcast_strides) and
 * fnp-dtype (promote) answer every change in the console, compiled to WebAssembly.
 *
 * Each operand is drawn stretched to the result's shape: the cells it stores are solid,
 * the cells its zero strides repeat are hollow. A cursor walks the result in C order, and
 * the cell each operand reads for it lights up, so a repeated operand is seen reading the
 * same stored cell again and again without a copy.
 */
import { call, warm } from "../client/engine";
import { $, $$, embedded, escape, failure, fit, fmtShape, grouped, powers, quietUntilUsed, reduced } from "./lib";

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

const CAP = 6; // cells drawn per axis; larger axes are drawn as six with their length labelled
const COLORS = {
  a: { top: "#9fe3fb", left: "#4fb3e0", right: "#2f86b8", ink: "#5cc8f2" },
  b: { top: "#ffc6a3", left: "#f2884b", right: "#bf5f2c", ink: "#f2884b" },
  o: { top: "#f2f7fc", left: "#b9c8d8", right: "#7f93a9", ink: "#e6eef7" },
};
type Tone = keyof typeof COLORS;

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

/** The last three axes of a shape, padded on the left with 1s to `rank` first. */
function view(shape: number[], rank: number) {
  const padded = [...Array(Math.max(0, rank - shape.length)).fill(1), ...shape];
  const last = padded.slice(-3);
  while (last.length < 3) last.unshift(1);
  return last as [number, number, number]; // [layers, rows, cols]
}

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

interface Block {
  tone: Tone;
  label: string;
  sub: string;
  /** The result's last three axes, and which of them this operand repeats (stride 0). */
  dims: [number, number, number];
  repeat: [boolean, boolean, boolean];
  bad?: [boolean, boolean, boolean];
  leading: string;
}

export default async function lattice(root: HTMLElement) {
  warm();
  const stage = $(root, ".lattice-stage");
  const canvas = $<HTMLCanvasElement>(stage, "canvas");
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

  let blocks: Block[] = [];
  let failed = false;
  /** What the drawing says in place of a result when there is none. */
  let failText = "";
  let outDims: [number, number, number] = [1, 1, 1];
  let born = 0; // when the current picture started to grow in
  let cursor = 0; // the result cell being read, in C order over the drawn cells
  let visible = true;
  let frame = 0;
  let ticker = 0;

  /* ---------- Drawing ---------- */
  const C30 = Math.cos(Math.PI / 6);
  function drawBlock(ctx: CanvasRenderingContext2D, b: Block, cx: number, top: number, w: number, h: number, grow: number, lit: number[] | null) {
    const [nz, ny, nx] = b.dims.map((d) => Math.min(d, CAP)) as [number, number, number];
    const span = nx + ny;
    const s = Math.max(4, Math.min(w / (span * C30), h / (span * 0.5 + nz)) * 0.92);
    const bw = span * C30 * s;
    const bh = (span * 0.5 + nz) * s;
    const ox = cx - bw / 2 + ny * C30 * s;
    const oy = top + (h - bh) / 2 + nz * s;
    const P = (x: number, y: number, z: number): [number, number] => [ox + (x - y) * C30 * s, oy + (x + y) * 0.5 * s - z * s];
    const col = COLORS[b.tone];
    const cells: [number, number, number][] = [];
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) cells.push([x, y, z]);
    cells.sort((p, q) => p[0] + p[1] + p[2] - (q[0] + q[1] + q[2]) || p[2] - q[2]);
    const total = nx * ny * nz;
    if (total === 0) {
      // An empty array: the dashed outline of where its cells would stand.
      const fx = Math.max(nx, 1);
      const fy = Math.max(ny, 1);
      ctx.beginPath();
      [P(0, 0, 0), P(fx, 0, 0), P(fx, fy, 0), P(0, fy, 0)].forEach(([sx, sy], i) => (i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy)));
      ctx.closePath();
      ctx.globalAlpha = Math.min(1, grow * 1.6);
      ctx.strokeStyle = `${col.ink}88`;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
    for (const [x, y, z] of cells) {
      // Layer 0 of the leading axis is drawn on top, like the first page of a stack.
      const layer = nz - 1 - z;
      const real = (b.repeat[0] ? layer === 0 : true) && (b.repeat[1] ? y === 0 : true) && (b.repeat[2] ? x === 0 : true);
      const order = (layer * ny + y) * nx + x;
      const appear = Math.min(1, Math.max(0, grow * 1.6 - (real ? 0 : 0.35) - (order / Math.max(1, total)) * 0.5));
      if (appear <= 0) continue;
      const isLit = lit && lit[0] === layer && lit[1] === y && lit[2] === x;
      const badCell = b.bad && ((b.bad[0] && layer === nz - 1) || (b.bad[1] && y === ny - 1) || (b.bad[2] && x === nx - 1));
      const faces: [string, [number, number, number][]][] = [
        ["left", [[x, y + 1, z], [x + 1, y + 1, z], [x + 1, y + 1, z + 1], [x, y + 1, z + 1]]],
        ["right", [[x + 1, y, z], [x + 1, y + 1, z], [x + 1, y + 1, z + 1], [x + 1, y, z + 1]]],
        ["top", [[x, y, z + 1], [x + 1, y, z + 1], [x + 1, y + 1, z + 1], [x, y + 1, z + 1]]],
      ];
      ctx.globalAlpha = appear;
      for (const [face, pts] of faces) {
        ctx.beginPath();
        pts.forEach(([px, py, pz], i) => {
          const [sx, sy] = P(px, py, pz);
          if (i) ctx.lineTo(sx, sy);
          else ctx.moveTo(sx, sy);
        });
        ctx.closePath();
        if (real || isLit) {
          ctx.fillStyle = isLit ? (face === "top" ? "#ffffff" : col.top) : badCell ? (face === "top" ? "#fecdd3" : "#fb7185") : col[face as "top" | "left" | "right"];
          ctx.fill();
          ctx.strokeStyle = "rgba(3,7,12,0.85)";
          ctx.lineWidth = 1;
          ctx.stroke();
        } else {
          ctx.fillStyle = face === "top" ? `${col.ink}1f` : `${col.ink}0d`;
          ctx.fill();
          ctx.strokeStyle = `${col.ink}66`;
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
      if (isLit) {
        // The cell being read: its top face outlined in white.
        ctx.beginPath();
        [[x, y, z + 1], [x + 1, y, z + 1], [x + 1, y + 1, z + 1], [x, y + 1, z + 1]].forEach(([px, py, pz], i) => {
          const [sx, sy] = P(px!, py!, pz!);
          if (i) ctx.lineTo(sx, sy);
          else ctx.moveTo(sx, sy);
        });
        ctx.closePath();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    // Axis lengths, so a capped axis still says how long it is. The last axis (x) runs along the
    // lower-left edge and the one before it (y) along the lower-right edge.
    ctx.font = "500 11px JetBrains Mono, ui-monospace, monospace";
    ctx.fillStyle = "rgba(190,205,220,0.75)";
    ctx.textAlign = "center";
    const [colX, colY] = P(nx / 2, ny + 0.9, 0);
    const [rowX, rowY] = P(nx + 0.9, ny / 2, 0);
    const length = (d: number) => (d > CAP ? `${grouped(d)} …` : String(d));
    if (b.dims[2] > 1) ctx.fillText(length(b.dims[2]), colX - 6, colY + 8);
    if (b.dims[1] > 1) ctx.fillText(length(b.dims[1]), rowX + 6, rowY + 8);
    if (b.dims[0] > 1) {
      const [hx, hy] = P(0, ny, nz / 2);
      ctx.textAlign = "right";
      ctx.fillText(length(b.dims[0]), hx - 8, hy + 4);
    }
    // The block's name and shape underneath.
    ctx.textAlign = "center";
    ctx.font = "600 13px JetBrains Mono, ui-monospace, monospace";
    ctx.fillStyle = col.ink;
    ctx.fillText(b.label, cx, top + h + 16);
    ctx.font = "500 11px JetBrains Mono, ui-monospace, monospace";
    ctx.fillStyle = "rgba(160,178,198,0.85)";
    ctx.fillText(b.sub, cx, top + h + 32);
    if (b.leading) ctx.fillText(b.leading, cx, top + h + 47);
  }

  function draw(now: number) {
    frame = 0;
    const { ctx, w, h } = fit(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!blocks.length) return;
    const grow = reduced() ? 1 : Math.min(1, (now - born) / 1100);
    const wide = w > 560;
    const labelRoom = 56;
    // Two operands on top, the result below and larger; on narrow stages, the same at smaller scale.
    const topH = (h - labelRoom * 2) * 0.4;
    const botH = h - labelRoom * 2 - topH - 18;
    const lit = !failed && !reduced() && grow >= 1 ? litCells() : null;
    drawBlock(ctx, blocks[0]!, w * 0.27, 6, w * 0.44, topH, grow, lit?.[0] ?? null);
    drawBlock(ctx, blocks[1]!, w * 0.73, 6, w * 0.44, topH, Math.max(0, grow - 0.08), lit?.[1] ?? null);
    const outTop = 6 + topH + labelRoom + 18;
    if (blocks[2]) {
      drawBlock(ctx, blocks[2], w / 2, outTop, w * (wide ? 0.62 : 0.8), botH, Math.max(0, grow - 0.3), lit?.[2] ?? null);
    } else {
      // No result: a struck-through frame where it would have been.
      ctx.strokeStyle = "rgba(251,113,133,0.55)";
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1.5;
      const bw = w * 0.42;
      const bh = botH * 0.6;
      const x0 = w / 2 - bw / 2;
      const y0 = outTop + (botH - bh) / 2;
      ctx.strokeRect(x0, y0, bw, bh);
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x0 + bw, y0 + bh);
      ctx.moveTo(x0 + bw, y0);
      ctx.lineTo(x0, y0 + bh);
      ctx.stroke();
      ctx.font = "600 13px JetBrains Mono, ui-monospace, monospace";
      ctx.fillStyle = "#fb7185";
      ctx.textAlign = "center";
      ctx.fillText(failText, w / 2, outTop + botH + 16);
    }
    // Connectors from each operand into the result.
    ctx.strokeStyle = "rgba(170,205,240,0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w * 0.27, 6 + topH + labelRoom - 4);
    ctx.lineTo(w / 2 - 14, outTop + 8);
    ctx.moveTo(w * 0.73, 6 + topH + labelRoom - 4);
    ctx.lineTo(w / 2 + 14, outTop + 8);
    ctx.stroke();
    if (grow < 1) frame = requestAnimationFrame(draw);
  }

  /** For the cursor's result cell, the cell each operand reads: its own index on stored axes, 0 on repeated ones. */
  function litCells(): [number[], number[], number[]] {
    const [nz, ny, nx] = outDims.map((d) => Math.min(d, CAP)) as [number, number, number];
    const n = nz * ny * nx;
    const k = cursor % n;
    const out = [Math.floor(k / (ny * nx)), Math.floor(k / nx) % ny, k % nx];
    const read = (b: Block) => out.map((v, i) => (b.repeat[i] ? 0 : v));
    return [read(blocks[0]!), read(blocks[1]!), out];
  }

  const redraw = () => (frame ||= requestAnimationFrame(draw));
  new ResizeObserver(redraw).observe(stage);
  new IntersectionObserver(([e]) => {
    visible = !!e?.isIntersecting;
    schedule();
  }).observe(stage);
  document.addEventListener("visibilitychange", () => schedule());
  /** The cursor steps only while the hero is on screen and the tab is showing. */
  function schedule() {
    clearInterval(ticker);
    ticker = 0;
    if (reduced() || failed || !visible || document.hidden) return;
    ticker = window.setInterval(() => {
      cursor++;
      redraw();
    }, 520);
  }

  /* ---------- The console ---------- */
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
    const mine = ++revision;
    if (!a || !b) {
      main.className = "verdict-main bad";
      main.textContent = "Type a shape such as 4, 1, or leave it empty for a scalar.";
      detail.hidden = true;
      numpySays.hidden = true;
      return;
    }
    // `call` never rejects: an engine that did not load comes back as an error of kind "engine".
    const r = (await call("broadcast", request(a, b, types.a.value, types.b.value))) as Result;
    if (mine !== revision) return;
    show(a, b, r);
  }
  function show(a: number[], b: number[], r: Result) {
    engineLine.innerHTML = engineHtml(r);
    if (r.ok && r.shape && r.operands) {
      failed = false;
      const out = r.shape;
      const [oa, ob] = r.operands;
      main.className = "verdict-main";
      main.innerHTML = mainHtml(r);
      detail.innerHTML = detailHtml(r);
      detail.hidden = false;
      numpySays.hidden = false;
      numpySays.classList.add("note");
      numpySays.innerHTML = noteHtml(r);
      canvas.setAttribute(
        "aria-label",
        `Operand A, shape ${fmtShape(a)}, and operand B, shape ${fmtShape(b)}, each drawn stretched to the result's shape ${fmtShape(out)}. Cells an operand stores are solid; cells its zero strides repeat are hollow.`,
      );
      const rank = out.length;
      outDims = view(out, rank);
      const reps = (o: Operand) => {
        const v = view(o.shape, rank);
        return v.map((d, i) => d === 1 && outDims[i]! > 1) as [boolean, boolean, boolean];
      };
      // Only the last three axes are drawn; the leading ones say how many such blocks there are.
      const lead = rank > 3 ? `× ${out.slice(0, rank - 3).join(" × ")} of these` : "";
      blocks = [
        { tone: "a", label: `A ${fmtShape(a)}`, sub: oa!.dtype, dims: outDims, repeat: reps(oa!), leading: lead },
        { tone: "b", label: `B ${fmtShape(b)}`, sub: ob!.dtype, dims: outDims, repeat: reps(ob!), leading: lead },
        { tone: "o", label: `${fmtShape(out)}`, sub: `${r.dtype} · ${grouped(r.count!)} elements`, dims: outDims, repeat: [false, false, false], leading: lead },
      ];
    } else {
      failed = true;
      const kind = r.error?.kind ?? "Error";
      const clashing = kind === "ShapeError::IncompatibleBroadcast";
      main.className = "verdict-main bad";
      main.innerHTML =
        kind === "engine"
          ? `The engine did not run<br><span class="msg">${escape(failure(r, "fnp-ndarray"))}</span>`
          : `${escape(kind)}<br><span class="msg">${escape(r.error?.message ?? "")}</span>`;
      detail.hidden = true;
      numpySays.hidden = false;
      if (clashing) {
        numpySays.classList.remove("note");
        numpySays.innerHTML = `<b>NumPy raises</b> ValueError: operands could not be broadcast together with shapes ${escape(numpyShape(a))} ${escape(numpyShape(b))}`;
        failText = "no result: the shapes don’t broadcast";
      } else if (kind === "ShapeError::Overflow") {
        // The shapes broadcast, but this page's 32-bit build cannot count the result.
        numpySays.classList.add("note");
        numpySays.innerHTML =
          "The shapes broadcast, but fnp-ndarray counts elements with a checked multiply in the machine’s size type. This page runs it as 32-bit WebAssembly, where the count stops at 4,294,967,295; a 64-bit build counts to " + powers("2^64 − 1.");
        failText = "no result: too many elements for a 32-bit count";
      } else if (kind === "engine") {
        // The engine's own message is already in the verdict line; nothing was asked of NumPy.
        numpySays.hidden = true;
        failText = "no result: the engine did not run";
      } else {
        numpySays.classList.add("note");
        numpySays.textContent = "fnp-ndarray refused this request.";
        failText = "no result";
      }
      canvas.setAttribute("aria-label", `Operand A, shape ${fmtShape(a)}, and operand B, shape ${fmtShape(b)}: ${failText}.`);
      // Mark the axes, counted from the right, where the two lengths differ and neither is 1.
      const rank = Math.max(a.length, b.length);
      const va = view(a, rank);
      const vb = view(b, rank);
      const clash = va.map((d, i) => clashing && d !== vb[i] && d !== 1 && vb[i] !== 1) as [boolean, boolean, boolean];
      blocks = [
        { tone: "a", label: `A ${fmtShape(a)}`, sub: types.a.value, dims: va, repeat: [false, false, false], bad: clash, leading: "" },
        { tone: "b", label: `B ${fmtShape(b)}`, sub: types.b.value, dims: vb, repeat: [false, false, false], bad: clash, leading: "" },
      ];
    }
    born = performance.now();
    cursor = 0;
    cancelAnimationFrame(frame);
    frame = 0;
    redraw();
    schedule();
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
  await run();
}
