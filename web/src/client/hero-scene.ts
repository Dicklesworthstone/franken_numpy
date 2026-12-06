/**
 * The hero's scene: two operands broadcast to one result, drawn as isometric blocks of array cells over a lattice
 * floor, from fnp-ndarray's answer for each pair of shapes (the console computes it in the engine's worker).
 *
 * Each operand is drawn stretched to the result's shape: the cells it stores are solid, the cells its zero strides
 * repeat are hollow. The result fills in C order. For each result cell, a byte flies from the cell each operand
 * really reads (its own index on a stored axis, 0 on a repeated one) to the result, so an operand with a zero stride
 * is seen sending the same stored cell again and again, never a copy. Then the picture fades and the next pair of
 * shapes grows in.
 *
 * Drawing is done from sprites: each kind of cube is drawn once per size, then copied, so a frame is a few hundred
 * image copies. It runs in a worker on an OffscreenCanvas (hero-worker.ts), or on the page where that is missing.
 */

export interface Operand {
  shape: number[];
  dtype: string;
  broadcast_strides: number[];
  stored: number;
}
/** One pair of operands and fnp-ndarray's answer for them. */
export interface Case {
  a: number[];
  b: number[];
  da: string;
  db: string;
  ok: boolean;
  shape?: number[];
  dtype?: string;
  count?: number;
  operands?: Operand[];
  /** The refusal's kind, when there is no result. */
  error?: string;
}
/** The canvas's CSS size, its pixel ratio, and the part of it the blocks are drawn in: x, y, width, height. */
export interface Box {
  w: number;
  h: number;
  ratio: number;
  stage: [number, number, number, number];
  /** Smaller type and labels, for a phone. */
  small: boolean;
}
type Surface = OffscreenCanvas | HTMLCanvasElement;
type Ctx = OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;

const C30 = Math.cos(Math.PI / 6);
const CAP = 6; // cells drawn per axis; a longer axis is drawn as six with its length written beside it
const TONES = {
  a: { top: "#9fe3fb", left: "#4fb3e0", right: "#2f86b8", ink: "#5cc8f2", rgb: "92,200,242" },
  b: { top: "#ffc6a3", left: "#f2884b", right: "#bf5f2c", ink: "#f2884b", rgb: "242,136,75" },
  o: { top: "#f2f7fc", left: "#b9c8d8", right: "#7f93a9", ink: "#e6eef7", rgb: "230,238,247" },
};
type Tone = keyof typeof TONES;
type Look = "solid" | "ghost" | "lit" | "bad" | "empty" | "flash";
const MONO = '"JetBrains Mono", ui-monospace, monospace';

/* Timing, in seconds: grow in, walk the result, hold it, fade. */
const GROW = 1.1;
const HOLD = 2.6;
const FADE = 0.8;

interface Block {
  tone: Tone;
  dims: [number, number, number]; // the result's last three axes, capped: [layers, rows, cols]
  full: [number, number, number];
  repeat: [boolean, boolean, boolean];
  bad?: [boolean, boolean, boolean];
  label: string;
  sub: string;
  /** Spans of `sub` to set in green (the zero strides). */
  zeros: [number, number][];
  lead: string;
  // Placement, set by `place`.
  s: number;
  ox: number;
  oy: number;
  cx: number;
  top: number;
  h: number;
  /** Cells in the order they are painted, back to front: drawing x, y, z and the C-order index of the result cell. */
  cells: [number, number, number, number][];
}

/** The last three axes of a shape, padded on the left with 1s to `rank` first. */
function view(shape: number[], rank: number) {
  const padded = [...Array(Math.max(0, rank - shape.length)).fill(1), ...shape];
  const last = padded.slice(-3);
  while (last.length < 3) last.unshift(1);
  return last as [number, number, number];
}
const fmtShape = (s: number[]) => `(${s.join(", ")}${s.length === 1 ? "," : ""})`;
const en = new Intl.NumberFormat("en-US");

/** Strides as the console writes them, with where the zeros are. */
function strideText(o: Operand): [string, [number, number][]] {
  if (!o.broadcast_strides.length) return ["a scalar", []];
  let text = "strides (";
  const zeros: [number, number][] = [];
  o.broadcast_strides.forEach((s, i) => {
    if (i) text += ", ";
    if (s === 0) zeros.push([text.length, text.length + 1]);
    text += String(s);
  });
  return [text + (o.broadcast_strides.length === 1 ? ",)" : ")"), zeros];
}

function blocksOf(c: Case): Block[] {
  const base = { s: 0, ox: 0, oy: 0, cx: 0, top: 0, h: 0, cells: [] as Block["cells"] };
  if (c.ok && c.shape && c.operands) {
    const out = c.shape;
    const rank = out.length;
    const full = view(out, rank);
    const dims = full.map((d) => Math.min(d, CAP)) as [number, number, number];
    const reps = (o: Operand) => view(o.shape, rank).map((d, i) => d === 1 && full[i]! > 1) as [boolean, boolean, boolean];
    const lead = rank > 3 ? `× ${out.slice(0, rank - 3).join(" × ")} of these` : "";
    const [oa, ob] = c.operands as [Operand, Operand];
    const [sa, za] = strideText(oa);
    const [sb, zb] = strideText(ob);
    return [
      { ...base, tone: "a", dims, full, repeat: reps(oa), label: `A ${fmtShape(c.a)}`, sub: `${oa.dtype} · ${sa}`, zeros: za.map(([p, q]) => [p + oa.dtype.length + 3, q + oa.dtype.length + 3]), lead },
      { ...base, tone: "b", dims, full, repeat: reps(ob), label: `B ${fmtShape(c.b)}`, sub: `${ob.dtype} · ${sb}`, zeros: zb.map(([p, q]) => [p + ob.dtype.length + 3, q + ob.dtype.length + 3]), lead },
      { ...base, tone: "o", dims, full, repeat: [false, false, false], label: fmtShape(out), sub: `${c.dtype} · ${en.format(c.count ?? 0)} elements`, zeros: [], lead },
    ];
  }
  // No result: each operand as its own shape, the clashing axes marked.
  const rank = Math.max(c.a.length, c.b.length);
  const va = view(c.a, rank);
  const vb = view(c.b, rank);
  const clash = va.map((d, i) => c.error === "ShapeError::IncompatibleBroadcast" && d !== vb[i] && d !== 1 && vb[i] !== 1) as [boolean, boolean, boolean];
  const one = (tone: Tone, v: [number, number, number], label: string, dtype: string): Block => ({
    ...base,
    tone,
    dims: v.map((d) => Math.min(d, CAP)) as [number, number, number],
    full: v,
    repeat: [false, false, false],
    bad: clash,
    label,
    sub: dtype,
    zeros: [],
    lead: "",
  });
  return [one("a", va, `A ${fmtShape(c.a)}`, c.da), one("b", vb, `B ${fmtShape(c.b)}`, c.db)];
}

/** What the drawing says in place of a result. */
function failText(c: Case) {
  if (c.error === "ShapeError::IncompatibleBroadcast") return "no result: the shapes don’t broadcast";
  if (c.error === "ShapeError::Overflow") return "no result: too many elements for a 32-bit count";
  if (c.error === "engine") return "no result: the engine did not run";
  return "no result";
}

export function createScene(canvas: Surface, make: (w: number, h: number) => Surface) {
  const ctx = canvas.getContext("2d") as Ctx;
  let box: Box = { w: 0, h: 0, ratio: 1, stage: [0, 0, 0, 0], small: false };
  let cases: Case[] = [];
  let at = 0; // which case is showing
  let blocks: Block[] = [];
  let started = -1; // when the current case started, in seconds; -1 until the first frame
  let walk = { n: 1, st: 0.3, fly: 0.6, total: 1 };
  let cycle = false;
  const sprites = new Map<string, Surface>();
  let floor: Surface | null = null;
  let fade: Surface | null = null;
  const glows = new Map<Tone, Surface>();

  /* ---------- Sprites ---------- */
  /** One cube of side `s`, drawn once at the pixel ratio: its box is 2·cos30·s + 4 wide and 2s + 4 high. */
  function cube(tone: Tone, look: Look, s: number) {
    const key = `${tone}${look}${s.toFixed(2)}`;
    let sp = sprites.get(key);
    if (sp) return sp;
    const r = box.ratio;
    const W = 2 * C30 * s + 4;
    const H = 2 * s + 4;
    sp = make(Math.ceil(W * r), Math.ceil(H * r));
    const g = sp.getContext("2d") as Ctx;
    g.scale(r, r);
    const ox = 2 + C30 * s;
    const oy = 2 + s;
    const P = (x: number, y: number, z: number): [number, number] => [ox + (x - y) * C30 * s, oy + (x + y) * 0.5 * s - z * s];
    const col = TONES[tone];
    const faces: [string, [number, number, number][]][] = [
      ["left", [[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]],
      ["right", [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]],
      ["top", [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]],
    ];
    for (const [face, pts] of faces) {
      g.beginPath();
      pts.forEach(([x, y, z], i) => {
        const [px, py] = P(x, y, z);
        if (i) g.lineTo(px, py);
        else g.moveTo(px, py);
      });
      g.closePath();
      if (look === "ghost" || look === "empty") {
        const a = look === "ghost" ? ["1f", "0d", "66"] : ["10", "07", "3a"];
        g.fillStyle = `${col.ink}${face === "top" ? a[0] : a[1]}`;
        g.fill();
        g.strokeStyle = `${col.ink}${a[2]}`;
        g.setLineDash([3, 3]);
        g.lineWidth = 1;
        g.stroke();
        g.setLineDash([]);
        continue;
      }
      const side = face as "top" | "left" | "right";
      g.fillStyle =
        look === "lit"
          ? side === "top" ? "#ffffff" : col.top
          : look === "bad"
            ? side === "top" ? "#fecdd3" : "#fb7185"
            : look === "flash"
              ? side === "top" ? "#ffffff" : side === "left" ? "#e8f6ff" : "#cfe6f7"
              : col[side];
      g.fill();
      g.strokeStyle = "rgba(3,7,12,0.85)";
      g.lineWidth = 1;
      g.stroke();
    }
    if (look === "lit" || look === "flash") {
      // The cell being read or just written: its top outlined in white.
      g.beginPath();
      faces[2]![1].forEach(([x, y, z], i) => {
        const [px, py] = P(x, y, z);
        if (i) g.lineTo(px, py);
        else g.moveTo(px, py);
      });
      g.closePath();
      g.strokeStyle = "#ffffff";
      g.lineWidth = 1.6;
      g.stroke();
    }
    sprites.set(key, sp);
    return sp;
  }
  /** A byte in flight: a soft dot in the operand's colour. */
  function glow(tone: Tone) {
    let sp = glows.get(tone);
    if (sp) return sp;
    const r = box.ratio;
    const R = box.small ? 7 : 9;
    sp = make(Math.ceil(R * 2 * r), Math.ceil(R * 2 * r));
    const g = sp.getContext("2d") as Ctx;
    g.scale(r, r);
    const grad = g.createRadialGradient(R, R, 0, R, R, R);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(0.28, `rgba(${TONES[tone].rgb},0.95)`);
    grad.addColorStop(1, `rgba(${TONES[tone].rgb},0)`);
    g.fillStyle = grad;
    g.fillRect(0, 0, R * 2, R * 2);
    glows.set(tone, sp);
    return sp;
  }
  /**
   * The lattice floor: lines along the two isometric axes, one spacing larger than the canvas each way so that it can
   * slide by up to a spacing, and a mask that fades it out towards the canvas's edges, both drawn once per size.
   */
  const SPACE = 38;
  function drawFloor() {
    const { w, h, ratio: r, stage } = box;
    const G = SPACE;
    const fw = w + G * 4;
    const fh = h + G * 2;
    floor = make(Math.ceil(fw * r), Math.ceil(fh * r));
    const g = floor.getContext("2d") as Ctx;
    g.scale(r, r);
    g.strokeStyle = "rgba(170,205,240,0.085)";
    g.lineWidth = 1;
    g.beginPath();
    // Lines of slope ±tan(30°), G apart measured along the vertical.
    const k = 0.5 / C30;
    for (let c = -fw * k; c < fh + fw * k; c += G) {
      g.moveTo(0, c);
      g.lineTo(fw, c + fw * k);
      g.moveTo(0, c);
      g.lineTo(fw, c - fw * k);
    }
    g.stroke();
    fade = make(Math.ceil(w * r), Math.ceil(h * r));
    const m = fade.getContext("2d") as Ctx;
    m.scale(r, r);
    const [sx, sy, sw, sh] = stage;
    const cx = sx + sw / 2;
    const cy = sy + sh * 0.62;
    const R = Math.max(sw, sh) * 0.78;
    const grad = m.createRadialGradient(cx, cy, R * 0.25, cx, cy, R);
    grad.addColorStop(0, "rgba(0,0,0,0)");
    grad.addColorStop(1, "rgba(0,0,0,1)");
    m.fillStyle = grad;
    m.fillRect(0, 0, w, h);
  }

  /* ---------- Layout ---------- */
  function placeBlock(b: Block, cx: number, top: number, w: number, h: number) {
    const [nz, ny, nx] = b.dims;
    const span = Math.max(1, nx) + Math.max(1, ny);
    const s = Math.max(4, Math.min(w / (span * C30), h / (span * 0.5 + Math.max(1, nz))) * 0.92);
    const bw = span * C30 * s;
    const bh = (span * 0.5 + nz) * s;
    b.s = s;
    b.cx = cx;
    b.top = top;
    b.h = h;
    b.ox = cx - bw / 2 + Math.max(1, ny) * C30 * s;
    b.oy = top + (h - bh) / 2 + nz * s;
    const cells: Block["cells"] = [];
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const layer = nz - 1 - z;
          cells.push([x, y, z, (layer * ny + y) * nx + x]);
        }
    cells.sort((p, q) => p[0] + p[1] + p[2] - (q[0] + q[1] + q[2]) || p[2] - q[2]);
    b.cells = cells;
  }
  function layout() {
    const [sx, sy, sw, sh] = box.stage;
    const labelRoom = box.small ? 40 : 54;
    const topH = Math.max(20, (sh - labelRoom * 2) * 0.4);
    const botH = Math.max(20, sh - labelRoom * 2 - topH - 14);
    const [a, b, o] = blocks;
    if (a) placeBlock(a, sx + sw * 0.25, sy, sw * 0.46, topH);
    if (b) placeBlock(b, sx + sw * 0.75, sy, sw * 0.46, topH);
    const outTop = sy + topH + labelRoom + 14;
    if (o) placeBlock(o, sx + sw / 2, outTop, sw * (box.small ? 0.84 : 0.7), botH);
    resultTop = outTop;
    resultH = botH;
    const n = o ? o.dims[0] * o.dims[1] * o.dims[2] : 0;
    const st = n ? Math.min(0.45, Math.max(0.05, 4.4 / n)) : 0.3;
    const fly = Math.min(0.75, Math.max(0.42, st * 2.6));
    walk = { n, st, fly, total: GROW + n * st + fly + HOLD + FADE };
  }
  let resultTop = 0;
  let resultH = 0;

  /* ---------- A frame ---------- */
  const P = (b: Block, x: number, y: number, z: number): [number, number] => [b.ox + (x - y) * C30 * b.s, b.oy + (x + y) * 0.5 * b.s - z * b.s];
  /** A cell's sprite copied to its place. */
  function put(b: Block, look: Look, x: number, y: number, z: number, alpha: number) {
    if (alpha <= 0) return;
    const sp = cube(b.tone, look, b.s);
    const [X] = P(b, x, y + 1, z + 1);
    const [, Y] = P(b, x, y, z + 1);
    ctx.globalAlpha = Math.min(1, alpha);
    ctx.drawImage(sp, X - 2, Y - 2, 2 * C30 * b.s + 4, 2 * b.s + 4);
  }
  /** The top face's centre of a cell. */
  const topOf = (b: Block, x: number, y: number, z: number) => P(b, x + 0.5, y + 0.5, z + 1);
  /** Where result cell `i` (C order) is drawn, and the cell an operand reads for it. */
  function coords(b: Block, i: number, read: boolean): [number, number, number] {
    const [nz, ny, nx] = b.dims;
    let L = Math.floor(i / (ny * nx));
    let Y = Math.floor(i / nx) % ny;
    let X = i % nx;
    if (read) {
      if (b.repeat[0]) L = 0;
      if (b.repeat[1]) Y = 0;
      if (b.repeat[2]) X = 0;
    }
    return [X, Y, nz - 1 - L];
  }

  function text(b: Block, alpha: number) {
    const col = TONES[b.tone];
    const f = box.small ? 0.86 : 1;
    ctx.globalAlpha = alpha;
    ctx.textAlign = "center";
    // Axis lengths, so a capped axis still says how long it is.
    ctx.font = `500 ${Math.round(11 * f)}px ${MONO}`;
    ctx.fillStyle = "rgba(190,205,220,0.75)";
    const [nz, ny, nx] = b.dims;
    const length = (d: number) => (d > CAP ? `${en.format(d)} …` : String(d));
    if (b.full[2] > 1) {
      const [x, y] = P(b, nx / 2, ny + 0.9, 0);
      ctx.fillText(length(b.full[2]), x - 6, y + 8);
    }
    if (b.full[1] > 1) {
      const [x, y] = P(b, nx + 0.9, ny / 2, 0);
      ctx.fillText(length(b.full[1]), x + 6, y + 8);
    }
    if (b.full[0] > 1) {
      const [x, y] = P(b, 0, ny, nz / 2);
      ctx.textAlign = "right";
      ctx.fillText(length(b.full[0]), x - 8, y + 4);
      ctx.textAlign = "center";
    }
    const base = b.top + b.h + (box.small ? 13 : 16);
    ctx.font = `600 ${Math.round(13 * f)}px ${MONO}`;
    ctx.fillStyle = col.ink;
    ctx.fillText(b.label, b.cx, base);
    ctx.font = `500 ${Math.round(11 * f)}px ${MONO}`;
    // The second line, with its zero strides in green: set piece by piece from the centre.
    const width = ctx.measureText(b.sub).width;
    let x = b.cx - width / 2;
    ctx.textAlign = "left";
    let from = 0;
    const pieces: [string, boolean][] = [];
    for (const [p, q] of b.zeros) {
      pieces.push([b.sub.slice(from, p), false], [b.sub.slice(p, q), true]);
      from = q;
    }
    pieces.push([b.sub.slice(from), false]);
    for (const [t, zero] of pieces) {
      if (!t) continue;
      ctx.fillStyle = zero ? "#4ade80" : "rgba(160,178,198,0.9)";
      ctx.fillText(t, x, base + (box.small ? 14 : 16));
      x += ctx.measureText(t).width;
    }
    ctx.textAlign = "center";
    if (b.lead) {
      ctx.fillStyle = "rgba(160,178,198,0.9)";
      ctx.fillText(b.lead, b.cx, base + (box.small ? 28 : 31));
    }
  }

  /**
   * Draws the scene at `now` (seconds). With `still`, the finished picture without motion (reduced motion). Returns
   * whether later frames would differ, so a caller can stop asking for them.
   */
  function frame(now: number, still: boolean): boolean {
    const { w, h, ratio } = box;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.globalAlpha = 1;
    // The floor, sliding slowly along one axis of the lattice, faded towards the edges.
    if (floor && fade) {
      // The pattern repeats every 2·cos30·SPACE along x, so a slide by that much is no change at all.
      const period = 2 * C30 * SPACE;
      const drift = still ? 0 : (now * 7) % period;
      ctx.drawImage(floor, -period + drift, -SPACE, w + SPACE * 4, h + SPACE * 2);
      ctx.globalCompositeOperation = "destination-out";
      ctx.drawImage(fade, 0, 0, w, h);
      ctx.globalCompositeOperation = "source-over";
    }
    const c = cases[at];
    if (!c || !blocks.length) return false;
    if (started < 0) started = now;
    let t = still ? Infinity : now - started;
    const failed = blocks.length < 3;
    // A still picture stays on the pair it shows; a moving one goes on to the next when this one has faded.
    if (!still && !failed && t > walk.total) {
      // The next pair, or this one again.
      if (cycle && cases.length > 1) {
        at = (at + 1) % cases.length;
        blocks = blocksOf(cases[at]!);
        layout();
      }
      started = now;
      t = 0;
    }
    const grow = Math.min(1, t / GROW);
    const out = failed || still ? 1 : 1 - Math.max(0, (t - (walk.total - FADE)) / FADE);
    // The light under the result, as bright as the result is full.
    const [a, b, o] = blocks as [Block, Block, Block | undefined];
    const written = (i: number) => GROW + i * walk.st + walk.fly;
    const full = still ? 1 : o ? Math.min(1, Math.max(0, (t - GROW) / (walk.n * walk.st + walk.fly))) : 0;
    if (o && full > 0) {
      const [cx, cy] = [o.cx, resultTop + resultH * 0.62];
      const R = Math.max(80, o.s * 7);
      const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, R);
      g.addColorStop(0, `rgba(120,190,240,${0.16 * full * out})`);
      g.addColorStop(1, "rgba(120,190,240,0)");
      ctx.fillStyle = g;
      ctx.fillRect(cx - R, cy - R, R * 2, R * 2);
    }
    // Which result cells' bytes are in flight, and which operand cells are being read.
    const live: number[] = [];
    if (!still && !failed && t >= GROW) {
      const first = Math.max(0, Math.floor((t - GROW - walk.fly) / walk.st));
      const last = Math.min(walk.n - 1, Math.floor((t - GROW) / walk.st));
      for (let i = first; i <= last; i++) if (t - (GROW + i * walk.st) < walk.fly) live.push(i);
    }
    const readNow = live.length ? live[live.length - 1]! : -1;
    const reading = readNow >= 0 && t - (GROW + readNow * walk.st) < Math.max(walk.st, 0.22) ? readNow : -1;

    for (const [k, bl] of blocks.entries()) {
      const delay = k === 1 ? 0.08 : k === 2 ? 0.3 : 0;
      const g = Math.max(0, grow - delay);
      const total = Math.max(1, bl.cells.length);
      const lit = reading >= 0 && bl.tone !== "o" ? coords(bl, reading, true) : null;
      for (const [x, y, z, i] of bl.cells) {
        const layer = bl.dims[0] - 1 - z;
        const real = (bl.repeat[0] ? layer === 0 : true) && (bl.repeat[1] ? y === 0 : true) && (bl.repeat[2] ? x === 0 : true);
        const appear = still ? 1 : Math.min(1, Math.max(0, g * 1.6 - (real ? 0 : 0.35) - (i / total) * 0.5));
        if (appear <= 0) continue;
        if (bl.tone === "o") {
          const when = written(i);
          if (still || t >= when + 0.35) put(bl, "solid", x, y, z, appear * out);
          else if (t >= when) {
            const f = (t - when) / 0.35;
            put(bl, "solid", x, y, z, f * out);
            put(bl, "flash", x, y, z, (1 - f) * out);
          } else put(bl, "empty", x, y, z, appear * out);
          continue;
        }
        const bad = bl.bad && ((bl.bad[0] && layer === bl.dims[0] - 1) || (bl.bad[1] && y === bl.dims[1] - 1) || (bl.bad[2] && x === bl.dims[2] - 1));
        const isLit = lit && lit[0] === x && lit[1] === y && lit[2] === z;
        put(bl, isLit ? "lit" : bad ? "bad" : real ? "solid" : "ghost", x, y, z, appear * out);
      }
      ctx.globalAlpha = 1;
      text(bl, Math.min(1, g * 1.5) * out);
    }

    if (failed) {
      // No result: a struck-through frame where it would have been.
      const [sx, , sw] = box.stage;
      ctx.globalAlpha = grow;
      ctx.strokeStyle = "rgba(251,113,133,0.55)";
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1.5;
      const bw = sw * 0.42;
      const bh = resultH * 0.6;
      const x0 = sx + sw / 2 - bw / 2;
      const y0 = resultTop + (resultH - bh) / 2;
      ctx.strokeRect(x0, y0, bw, bh);
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x0 + bw, y0 + bh);
      ctx.moveTo(x0 + bw, y0);
      ctx.lineTo(x0, y0 + bh);
      ctx.stroke();
      ctx.font = `600 ${box.small ? 12 : 13}px ${MONO}`;
      ctx.fillStyle = "#fb7185";
      ctx.textAlign = "center";
      ctx.fillText(failText(c), sx + sw / 2, resultTop + resultH + 16);
      ctx.globalAlpha = 1;
      return grow < 1;
    }

    // The bytes in flight: from the cell each operand reads, along an arc, to the result cell.
    if (o)
      for (const i of live) {
        const p = (t - (GROW + i * walk.st)) / walk.fly;
        const to = topOf(o, ...coords(o, i, false));
        for (const src of [a, b]) {
          const from = topOf(src, ...coords(src, i, true));
          const sp = glow(src.tone);
          const R = (box.small ? 7 : 9) * 2;
          const lift = Math.min(90, Math.abs(to[1] - from[1]) * 0.5 + 30);
          for (const [lag, alpha] of [[0, 1], [0.07, 0.45], [0.14, 0.2]] as const) {
            const q = p - lag;
            if (q <= 0) continue;
            const e = q * q * (3 - 2 * q);
            const mx = (from[0] + to[0]) / 2;
            const my = Math.min(from[1], to[1]) - lift;
            const x = (1 - e) * (1 - e) * from[0] + 2 * (1 - e) * e * mx + e * e * to[0];
            const y = (1 - e) * (1 - e) * from[1] + 2 * (1 - e) * e * my + e * e * to[1];
            ctx.globalAlpha = alpha * out;
            ctx.drawImage(sp, x - R / 2, y - R / 2, R, R);
          }
        }
      }
    ctx.globalAlpha = 1;
    return !still;
  }

  return {
    /** A new size: the sprites are drawn again for it. */
    resize(next: Box) {
      box = next;
      const r = Math.round(box.w * box.ratio);
      const q = Math.round(box.h * box.ratio);
      if (canvas.width !== r || canvas.height !== q) {
        canvas.width = r;
        canvas.height = q;
      }
      sprites.clear();
      glows.clear();
      drawFloor();
      layout();
    },
    /** The pairs to show: with `cycle`, one after another; otherwise the first, over and over. */
    show(next: Case[], loopThrough: boolean) {
      if (!next.length) return;
      cases = next;
      cycle = loopThrough;
      at = 0;
      blocks = blocksOf(next[0]!);
      started = -1;
      layout();
    },
    frame,
  };
}
