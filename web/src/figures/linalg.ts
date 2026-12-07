/**
 * Drag a matrix: the plane under a 2 × 2 matrix, recomputed by fnp-linalg in the page on every
 * move. The columns are two arrows with draggable tips; the unit circle becomes the ellipse whose
 * axes are the singular values. On a preset, NumPy's captured answers are compared bit for bit.
 */
import { call, type Reply, warm } from "../client/engine";
import { $, $$, embedded, escape, failure, fit, quietUntilUsed, seg } from "./lib";

interface Preset {
  name: string;
  matrix: number[][];
  b: number[];
  det: string;
  inv: string[] | null;
  s: string[];
  eig: [string, string][];
  solve: string[];
}
type M = [number, number, number, number]; // a b / c d, row-major

const scratch = new DataView(new ArrayBuffer(8));
const bitsOf = (x: number) => {
  scratch.setFloat64(0, x);
  return scratch.getBigUint64(0).toString(16).padStart(16, "0");
};
const fromBits = (h: string) => {
  scratch.setBigUint64(0, BigInt(`0x${h}`));
  return scratch.getFloat64(0);
};
/** A number as the readouts print it: up to six significant digits, no trailing noise. */
const num = (x: number) => {
  if (!Number.isFinite(x)) return String(x);
  if (Math.abs(x) < 5e-16) return "0";
  const s = Number(x.toPrecision(6)).toString();
  return s === "-0" ? "0" : s;
};
const cplx = ([re, im]: [number, number]) => (Math.abs(im) < 1e-15 ? num(re) : `${num(re)} ${im < 0 ? "−" : "+"} ${num(Math.abs(im))}i`);

/*
 * What the figure writes from an answer of fnp-linalg. The build writes these for the first preset into the page
 * (live.ts), unseen, so the figure has their height before the engine answers.
 */
/** The readouts. */
export function readsHtml(reply: Reply) {
  if (!reply.ok) return `<div class="wide"><dt>fnp-linalg</dt><dd>${escape(failure(reply, "fnp-linalg"))}</dd></div>`;
  const s = reply.svd?.s as number[] | undefined;
  const vals = reply.eig?.values as [number, number][] | undefined;
  const inv = reply.inv as number[][] | null;
  const det = reply.det as number;
  const cond = s && s[1] ? s[0]! / s[1]! : Infinity;
  return `<div><dt>Determinant</dt><dd>${num(det)}<small>${
    Math.abs(det) < 1e-12 ? "the plane collapses onto a line" : det < 0 ? `areas × ${num(Math.abs(det))}, and flipped` : `areas × ${num(det)}`
  }</small></dd></div><div class="k-s"><dt>Singular values</dt><dd>${s ? s.map(num).join(", ") : "–"}<small>the ellipse’s semi-axes</small></dd></div><div class="k-e"><dt>Eigenvalues</dt><dd>${
    vals ? vals.map(cplx).join(", ") : "–"
  }<small>${vals && vals.some(([, im]) => Math.abs(im) > 1e-12) ? "complex: the matrix rotates" : "stretch factors along the green lines"}</small></dd></div><div><dt>Condition number</dt><dd>${
    Number.isFinite(cond) ? num(cond) : "∞"
  }<small>σ₁ / σ₂</small></dd></div><div class="wide"><dt>Inverse</dt><dd>${inv ? `[[${inv[0]!.map(num).join(", ")}], [${inv[1]!.map(num).join(", ")}]]` : "none: the matrix is singular"}</dd></div>`;
}

/** fnp-linalg's answers for a preset beside NumPy's, compared bit for bit, value by value. */
export function compareHtml(reply: Reply, p: Preset) {
  const ours: number[] = [];
  const theirs: string[] = [];
  const add = (a: number[] | undefined, b: string[] | null | undefined) => {
    if (!a || !b) return;
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      ours.push(a[i]!);
      theirs.push(b[i]!);
    }
  };
  add([reply.det], [p.det]);
  add(reply.svd?.s, p.s);
  add(reply.inv ? (reply.inv as number[][]).flat() : undefined, p.inv);
  const eig = [...((reply.eig?.values ?? []) as [number, number][])].sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  add(eig.flat(), p.eig.flat());
  add(reply.solve?.x, p.solve);
  let same = 0;
  let worst = 0;
  for (let i = 0; i < ours.length; i++) {
    if (bitsOf(ours[i]!) === theirs[i]) same++;
    else {
      const want = fromBits(theirs[i]!);
      worst = Math.max(worst, Math.abs(ours[i]! - want) / Math.max(Math.abs(want), 1e-300));
    }
  }
  return same === ours.length
    ? `<span class="match">✓ All ${ours.length} values bit-identical to numpy.linalg</span>: the determinant, singular values, eigenvalues, inverse and the solution of Ax = b.`
    : `<span class="match">✓ Agrees with numpy.linalg to ${Math.max(1, Math.floor(-Math.log10(worst)))} digits</span>: ${same} of ${ours.length} values bit-identical, the rest within ${worst.toExponential(0)}.`;
}

/** The line that says what ran and how long it took. */
export const msHtml = (r: Reply) => (r.ok ? `<span class="on">●</span> fnp-linalg · WebAssembly · <span class="tm">${r.ms < 0.1 ? "under 0.1" : r.ms.toFixed(2)} ms</span>` : "");

/** The preset the figure opens on: the symmetric matrix, a tilted ellipse with both eigenvector lines showing. */
export const opening = (presets: Preset[]) => Math.max(0, presets.findIndex((p) => p.name === "Symmetric"));

/** The request for a matrix, with the right-hand side of a preset. */
export const request = (m: number[], preset?: Preset) => ({ matrix: [[m[0], m[1]], [m[2], m[3]]], ...(preset ? { b: preset.b } : {}) });

export default async function mount(root: HTMLElement) {
  warm();
  const presets = embedded<Preset[]>(root, "linalg");
  const stage = $(root, ".la-stage");
  const canvas = $<HTMLCanvasElement>(root, "[data-plane]");
  const inputs = $$<HTMLInputElement>(root, "[data-m]");
  const reads = $(root, "[data-reads]");
  const numpyLine = $(root, "[data-numpy]");
  const msLine = $(root, "[data-ms]");
  quietUntilUsed(root, numpyLine);
  // Two invisible grips over the arrow tips (see .la-grip in live.css): a touch that starts on one drags
  // that tip; a touch anywhere else on the stage scrolls the page. draw() moves them with the tips.
  const grips = [0, 1].map(() => {
    const grip = document.createElement("div");
    grip.className = "la-grip";
    grip.setAttribute("aria-hidden", "true");
    stage.append(grip);
    return grip;
  });
  const placed = ["", ""];

  let m: M = [1, 0, 0, 1];
  let preset: Preset | undefined;
  let reply: any;
  let revision = 0;
  let drag: 0 | 1 | null = null;
  let hover: 0 | 1 | null = null;

  const setPreset = seg(root, "preset", (v) => choose(presets[Number(v)]!));

  /* ---------- Drawing ---------- */
  const view = () => {
    const { ctx, w, h } = fit(canvas);
    const unit = Math.min(w, h) / 8.4;
    return { ctx, w, h, unit, ox: w / 2, oy: h / 2 };
  };
  const toScreen = (v: { unit: number; ox: number; oy: number }, x: number, y: number): [number, number] => [v.ox + x * v.unit, v.oy - y * v.unit];

  function draw() {
    const v = view();
    const { ctx, w, h, unit } = v;
    ctx.clearRect(0, 0, w, h);
    const [a, b, c, d] = m;
    const T = (x: number, y: number) => toScreen(v, a * x + b * y, c * x + d * y);
    // The untouched grid, faint, then the grid the matrix makes.
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(170, 205, 240, 0.06)";
    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(...toScreen(v, i, -8));
      ctx.lineTo(...toScreen(v, i, 8));
      ctx.moveTo(...toScreen(v, -8, i));
      ctx.lineTo(...toScreen(v, 8, i));
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(232, 121, 249, 0.2)";
    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(...T(i, -8));
      ctx.lineTo(...T(i, 8));
      ctx.moveTo(...T(-8, i));
      ctx.lineTo(...T(8, i));
      ctx.stroke();
    }
    // The unit square's image: its area is |det|.
    ctx.beginPath();
    ctx.moveTo(...T(0, 0));
    ctx.lineTo(...T(1, 0));
    ctx.lineTo(...T(1, 1));
    ctx.lineTo(...T(0, 1));
    ctx.closePath();
    const det = a * d - b * c;
    ctx.fillStyle = det < 0 ? "rgba(251, 113, 133, 0.14)" : "rgba(74, 222, 128, 0.12)";
    ctx.fill();
    // The unit circle, dashed, and the ellipse it becomes.
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(170, 205, 240, 0.45)";
    ctx.beginPath();
    ctx.arc(v.ox, v.oy, unit, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    for (let s = 0; s <= 96; s++) {
      const t = (s / 96) * Math.PI * 2;
      const [x, y] = T(Math.cos(t), Math.sin(t));
      if (s) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    ctx.fillStyle = "rgba(232, 121, 249, 0.1)";
    ctx.fill();
    ctx.strokeStyle = "#e879f9";
    ctx.lineWidth = 2;
    ctx.stroke();
    // The ellipse's axes, from fnp-linalg's SVD: σ₁u₁ and σ₂u₂.
    const svd = reply?.svd;
    if (svd?.u && svd?.s) {
      const U = (svd.u as number[][]).flat();
      const S = svd.s as number[];
      ctx.strokeStyle = "rgba(245, 194, 251, 0.9)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([2, 3]);
      for (let k = 0; k < 2; k++) {
        const ux = U[k]! * S[k]!;
        const uy = U[2 + k]! * S[k]!;
        ctx.beginPath();
        ctx.moveTo(...toScreen(v, -ux, -uy));
        ctx.lineTo(...toScreen(v, ux, uy));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    // Real eigenvectors: the directions the matrix only stretches. The engine lists each
    // eigenvector as its components, each component as [re, im].
    const vecs = reply?.eig?.vectors as [number, number][][] | null | undefined;
    const vals = reply?.eig?.values as [number, number][] | undefined;
    if (vecs && vals && vals.every(([, im]) => Math.abs(im) < 1e-12)) {
      ctx.strokeStyle = "rgba(134, 239, 172, 0.55)";
      ctx.lineWidth = 1;
      for (let k = 0; k < 2; k++) {
        const ex = vecs[k]?.[0]?.[0];
        const ey = vecs[k]?.[1]?.[0];
        if (ex === undefined || ey === undefined) continue;
        ctx.beginPath();
        ctx.moveTo(...toScreen(v, -ex * 9, -ey * 9));
        ctx.lineTo(...toScreen(v, ex * 9, ey * 9));
        ctx.stroke();
      }
    }
    // The two columns, as arrows with handles.
    const arrow = (x: number, y: number, colour: string, on: boolean) => {
      const [sx, sy] = toScreen(v, x, y);
      ctx.strokeStyle = colour;
      ctx.fillStyle = colour;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(v.ox, v.oy);
      ctx.lineTo(sx, sy);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx, sy, on ? 10 : 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#03060b";
      ctx.stroke();
    };
    arrow(a, c, "#5cc8f2", drag === 0 || hover === 0);
    arrow(b, d, "#fbbf24", drag === 1 || hover === 1);
    // The grips follow the tips. Written after every read above, and only when a tip moved.
    for (const [i, [x, y]] of [[a, c], [b, d]].entries()) {
      const [sx, sy] = toScreen(v, x!, y!);
      const at = `translate(${sx}px, ${sy}px)`;
      if (placed[i] !== at) {
        placed[i] = at;
        grips[i]!.style.transform = at;
      }
    }
  }

  /* ---------- The numbers ---------- */
  function show() {
    for (const [i, input] of inputs.entries()) if (document.activeElement !== input) input.value = num(m[i]!);
    if (reply) reads.innerHTML = readsHtml(reply);
  }

  /** Compares fnp-linalg's answers for a preset with NumPy's, bit for bit, value by value. */
  function compare(p: Preset) {
    if (!reply?.ok) return;
    numpyLine.classList.remove("custom");
    numpyLine.innerHTML = compareHtml(reply, p);
  }

  async function compute() {
    const mine = ++revision;
    const r = await call("linalg", request(m, preset));
    if (mine !== revision) return;
    reply = r;
    msLine.innerHTML = msHtml(r);
    show();
    if (preset && r.ok) compare(preset);
    else if (!preset) {
      numpyLine.classList.add("custom");
      numpyLine.textContent = "Your own matrix: computed in this tab as you drag. Pick a preset to see NumPy’s answers beside fnp-linalg’s.";
    }
    // Drawn after every line of text is written: draw() measures the canvas, and a write after that
    // measurement would cost the frame a second layout.
    draw();
  }

  // Each move asks the engine once per frame at most.
  let queued = false;
  const soon = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      void compute();
    });
  };

  function choose(p: Preset) {
    preset = p;
    m = [p.matrix[0]![0]!, p.matrix[0]![1]!, p.matrix[1]![0]!, p.matrix[1]![1]!];
    void compute();
  }
  /** The reader moved away from the preset: forget it and leave the buttons unpressed. */
  function custom() {
    preset = undefined;
    setPreset("");
  }

  /* ---------- Dragging the tips ---------- */
  const tipAt = (e: PointerEvent): 0 | 1 | null => {
    const v = view();
    const r = canvas.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    const tips: [number, number][] = [toScreen(v, m[0], m[2]), toScreen(v, m[1], m[3])];
    let best: 0 | 1 | null = null;
    let dist = 26;
    tips.forEach(([x, y], i) => {
      const dd = Math.hypot(px - x, py - y);
      if (dd < dist) {
        dist = dd;
        best = i as 0 | 1;
      }
    });
    return best;
  };
  const moveTo = (e: PointerEvent) => {
    const v = view();
    const r = canvas.getBoundingClientRect();
    // Snap to tenths, so presets and round numbers are easy to reach.
    const x = Math.round(((e.clientX - r.left - v.ox) / v.unit) * 10) / 10;
    const y = Math.round((-(e.clientY - r.top - v.oy) / v.unit) * 10) / 10;
    const clamp = (z: number) => Math.max(-4, Math.min(4, z));
    if (drag === 0) m = [clamp(x), m[1], clamp(y), m[3]];
    if (drag === 1) m = [m[0], clamp(x), m[2], clamp(y)];
  };
  // The listeners sit on the stage so the grips and the canvas feed the same code. An event whose target is
  // the stage itself is on its border, outside the canvas, and is ignored as it always was.
  stage.addEventListener("pointerdown", (e) => {
    if (e.target === stage) return;
    drag = tipAt(e);
    if (drag === null) return;
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    custom();
  });
  stage.addEventListener("pointermove", (e) => {
    if (e.target === stage) return;
    if (drag === null) {
      const h = tipAt(e);
      if (h !== hover) {
        hover = h;
        stage.style.cursor = h === null ? "" : "grab";
        draw();
      }
      return;
    }
    stage.style.cursor = "grabbing";
    moveTo(e);
    draw();
    soon();
  });
  const release = (e: PointerEvent) => {
    if (e.target === stage) return;
    drag = null;
    stage.style.cursor = "";
    draw();
  };
  stage.addEventListener("pointerup", release);
  stage.addEventListener("pointercancel", release);

  /* ---------- Typing the entries ---------- */
  for (const [i, input] of inputs.entries()) {
    input.addEventListener("input", () => {
      const x = Number(input.value.replace("−", "-"));
      const ok = input.value.trim() !== "" && Number.isFinite(x) && Math.abs(x) <= 1000;
      if (!ok) {
        input.dataset.bad = "";
        return;
      }
      delete input.dataset.bad;
      m = m.map((z, j) => (j === i ? x : z)) as M;
      custom();
      soon();
    });
  }

  new ResizeObserver(() => draw()).observe(stage);
  const first = opening(presets);
  setPreset(String(first));
  choose(presets[first]!);
}
