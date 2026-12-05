/**
 * The loss map: every function FrankenNumPy implements itself, at 4,096 and 2^20 elements,
 * as a dot on a log axis of its time over NumPy's. Faster to the left, slower to the right.
 */
import { $, escape, fit, powers, seg, toggle } from "./lib";

type Cell = [name: string, n: number, operands: string, ratio: number];
interface LossMap {
  functions: number;
  threshold: number;
  cpu: string;
  cells: Cell[];
}

const LO = 0.0003;
const HI = 3;
const SIZES = [4096, 1048576] as const;
const BANDS = [
  { id: "faster", label: "Faster than NumPy", note: "under 0.9× its time", colour: "#4ade80", test: (r: number) => r < 0.9 },
  { id: "parity", label: "Within 10%", note: "0.9× to 1.1×", colour: "#8fa1b8", test: (r: number) => r >= 0.9 && r <= 1.1 },
  { id: "slower", label: "Slower", note: "1.1× to 1.4×", colour: "#fbbf24", test: (r: number) => r > 1.1 && r <= 1.4 },
  { id: "worse", label: "More than 1.4× slower", note: "the loss threshold", colour: "#fb7185", test: (r: number) => r > 1.4 },
] as const;
const band = (r: number) => BANDS.find((b) => b.test(r))!;

const OPERANDS: Record<string, string> = { f8: "float64", i8: "int64", "2d": "2-D", ax0: "axis=0", small: "a small int" };
const operands = (s: string) =>
  s
    .split(",")
    .map((part) => part.split(" ").map((w) => OPERANDS[w] ?? w).join(" "))
    .join(", ");
/** The size line of a dot's tip, as HTML. */
const sizeText = (n: number) => (n === 4096 ? "4,096 elements" : `${powers("2^20")} = 1,048,576 elements`);
const ratioText = (r: number) => {
  const time = `${r < 0.01 ? r.toPrecision(2) : r.toFixed(r < 0.1 ? 3 : 2)}× NumPy’s time`;
  if (r < 0.9) return `${time}: ${(1 / r).toFixed(1 / r >= 10 ? 0 : 1)}× faster`;
  if (r <= 1.1) return `${time}: within 10% of NumPy`;
  return `${time}: slower`;
};

interface Dot {
  x: number;
  y: number;
  cell: Cell;
}

export default async function mount(root: HTMLElement) {
  const host = $(root, "[data-plot]");
  const reads = $(root, "[data-reads]");
  const filterInput = $<HTMLInputElement>(root, "[data-filter]");
  host.setAttribute("role", "img");
  const data = (await (await fetch(host.dataset.src!)).json()) as { pool: LossMap; serial: LossMap };

  let which: "pool" | "serial" = "pool";
  let bigOnly = false;
  let term = "";

  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  host.append(canvas);
  let dots: Dot[] = [];
  let r = 3;

  const x = (ratio: number, w: number) => {
    const t = (Math.log(Math.min(HI, Math.max(LO, ratio))) - Math.log(LO)) / (Math.log(HI) - Math.log(LO));
    return 6 + t * (w - 12);
  };
  const matches = (c: Cell) => !term || c[0].toLowerCase().includes(term);

  /**
   * A jittered strip per size: each dot sits at its ratio, at a height fixed by a hash of its
   * function and operands, so the dense band around 1× shows as density and every dot stays put
   * between redraws.
   */
  function layout(w: number) {
    const cells = data[which].cells;
    const lanes = bigOnly ? [1048576] : [...SIZES];
    r = w < 600 ? 2.1 : 2.6;
    const half = w < 600 ? 52 : 62;
    const top = 34;
    const labelH = 22;
    dots = [];
    let y = top;
    const laneBoxes: [n: number, y0: number, y1: number][] = [];
    for (const n of lanes) {
      const centre = y + labelH + half;
      for (const c of cells) {
        if (c[1] !== n) continue;
        const jitter = (hash(`${c[0]}|${c[2]}`) / 0xffffffff) * 2 - 1;
        dots.push({ x: x(c[3], w), y: centre + jitter * (half - r), cell: c });
      }
      laneBoxes.push([n, y, centre + half]);
      y = centre + half + 14;
    }
    return { height: y + 26, laneBoxes };
  }

  function draw() {
    const w = host.clientWidth;
    if (!w) return;
    const { height, laneBoxes } = layout(w);
    canvas.style.height = `${height}px`;
    const { ctx } = fit(canvas);
    ctx.clearRect(0, 0, w, height);
    const bottom = height - 26;
    // Bands behind the lanes.
    const zones: [number, number, string][] = [
      [LO, 0.9, "rgba(74, 222, 128, 0.05)"],
      [0.9, 1.1, "rgba(143, 161, 184, 0.07)"],
      [1.1, 1.4, "rgba(251, 191, 36, 0.06)"],
      [1.4, HI, "rgba(251, 113, 133, 0.07)"],
    ];
    for (const [a, b, fill] of zones) {
      ctx.fillStyle = fill;
      ctx.fillRect(x(a, w), 28, x(b, w) - x(a, w), bottom - 28);
    }
    // Gridlines and the axis.
    ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
    ctx.textBaseline = "top";
    // "same" is labelled first; any other label that would touch one already drawn is left out.
    const ticks: [number, string][] = [
      [1, "same"],
      [0.001, "1000× faster"],
      [0.01, "100×"],
      [0.1, "10×"],
      [2, "2× slower"],
    ];
    const taken: [number, number][] = [];
    for (const [t, text] of ticks) {
      const px = x(t, w);
      ctx.strokeStyle = t === 1 ? "rgba(143, 161, 184, 0.7)" : "rgba(170, 205, 240, 0.1)";
      ctx.lineWidth = t === 1 ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(px, 28);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.fillStyle = t === 1 ? "#bfcddc" : "#73849a";
      const tw = ctx.measureText(text).width;
      const tx = Math.max(0, Math.min(w - tw, px - tw / 2));
      if (taken.some(([a, b]) => tx < b + 10 && tx + tw > a - 10)) continue;
      taken.push([tx, tx + tw]);
      ctx.fillText(text, tx, bottom + 8);
    }
    // The loss threshold.
    const lx = x(1.4, w);
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(251, 113, 133, 0.75)";
    ctx.beginPath();
    ctx.moveTo(lx, 28);
    ctx.lineTo(lx, bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#fb7185";
    const lt = "1.4× loss line";
    ctx.fillText(lt, Math.min(w - ctx.measureText(lt).width, lx + 5), 8);
    ctx.fillStyle = "#4ade80";
    ctx.fillText("← faster than NumPy", 0, 8);
    // Lane labels.
    ctx.font = "600 12px Inter, ui-sans-serif, system-ui, sans-serif";
    for (const [n, y0] of laneBoxes) {
      ctx.fillStyle = "#e6eef7";
      ctx.fillText(n === 4096 ? "4,096 elements" : "1,048,576 elements", 0, y0 + 2);
    }
    // The dots: circles at 4,096 elements, squares at 2^20.
    const any = term && dots.some((d) => matches(d.cell));
    for (const pass of [0, 1]) {
      for (const d of dots) {
        const hit = matches(d.cell);
        if (term && (pass === 0) !== !hit) continue;
        if (!term && pass === 1) continue;
        ctx.globalAlpha = !term ? 0.62 : hit ? 1 : 0.1;
        ctx.fillStyle = band(d.cell[3]).colour;
        shape(ctx, d.x, d.y, r, d.cell[1] !== 4096);
        ctx.fill();
        if (term && hit) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.2;
          shape(ctx, d.x, d.y, r + 1.6, d.cell[1] !== 4096);
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
    if (term && !any) {
      // In the middle of the first lane, clear of its label and of the axis captions.
      const [, y0, y1] = laneBoxes[0]!;
      const say = `No function matches “${term}”.`;
      ctx.fillStyle = "#c3d0de";
      ctx.font = "500 13px Inter, ui-sans-serif, system-ui, sans-serif";
      const tw = ctx.measureText(say).width;
      ctx.fillText(say, Math.max(0, (w - tw) / 2), (y0 + 22 + y1) / 2 - 7);
    }
    summarise();
  }

  function summarise() {
    const pool = data[which].cells.filter((c) => (!bigOnly || c[1] === 1048576) && matches(c));
    const total = pool.length;
    const counts = BANDS.map((b) => pool.filter((c) => b.test(c[3])).length);
    const pct = (n: number) => (total ? `${Math.round((n / total) * 100)}%` : "–");
    reads.innerHTML = BANDS.map(
      (b, i) =>
        `<div class="read k-band" style="--k:${b.colour}"><small>${b.label}</small><b>${counts[i]!.toLocaleString("en-US")}</b><span>${pct(counts[i]!)} of ${total.toLocaleString("en-US")} cells · ${b.note}</span></div>`,
    ).join("");
    const scope = `${which === "pool" ? "default thread pools" : "one thread"}${bigOnly ? ", 1,048,576 elements only" : ""}${term ? `, functions matching “${term}”` : ""}`;
    host.setAttribute(
      "aria-label",
      `Loss map, ${scope}: ${total} cells. ${BANDS.map((b, i) => `${b.label}: ${counts[i]}`).join("; ")}.`,
    );
  }

  /* ---------- The tooltip ---------- */
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  tip.setAttribute("role", "tooltip");
  document.body.append(tip);
  // Every scroll event, and every pointer move away from a dot, calls this. Setting `hidden` on a tip
  // that is already hidden still invalidates its style, so it is written only when the tip is showing.
  const hide = () => {
    if (!tip.hidden) tip.hidden = true;
  };
  const near = (e: PointerEvent) => {
    const box = canvas.getBoundingClientRect();
    const px = e.clientX - box.left;
    const py = e.clientY - box.top;
    let best: Dot | undefined;
    let bestD = (r + 5) ** 2;
    for (const d of dots) {
      if (term && !matches(d.cell)) continue;
      const dd = (d.x - px) ** 2 + (d.y - py) ** 2;
      if (dd < bestD) {
        bestD = dd;
        best = d;
      }
    }
    return best;
  };
  const show = (e: PointerEvent) => {
    const d = near(e);
    if (!d) return hide();
    const [name, n, ops, ratio] = d.cell;
    tip.innerHTML = `<b>${escape(name)}</b> · <span class="num">${escape(operands(ops))}</span><br>${sizeText(n)}<br><span class="num">${ratioText(ratio)}</span>`;
    tip.hidden = false;
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    tip.style.left = `${Math.max(12, Math.min(e.clientX - w / 2, innerWidth - w - 12))}px`;
    tip.style.top = `${e.clientY - h - 14 > 8 ? e.clientY - h - 14 : e.clientY + 18}px`;
  };
  canvas.addEventListener("pointermove", (e) => e.pointerType !== "touch" && show(e));
  canvas.addEventListener("pointerdown", show);
  canvas.addEventListener("pointerleave", (e) => e.pointerType !== "touch" && hide());
  addEventListener("scroll", hide, { passive: true });

  /* ---------- Controls ---------- */
  seg(root, "pool", (v) => {
    which = v as "pool" | "serial";
    draw();
  });
  toggle(root, "big", (v) => {
    bigOnly = v;
    draw();
  });
  let timer = 0;
  filterInput.addEventListener("input", () => {
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      term = filterInput.value.trim().toLowerCase();
      draw();
    }, 90);
  });
  let lastW = 0;
  new ResizeObserver(() => {
    if (host.clientWidth === lastW) return;
    lastW = host.clientWidth;
    draw();
  }).observe(host);
  draw();
}

/** FNV-1a, 32 bits: a stable height for each dot. */
function hash(s: string) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

function shape(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, square: boolean) {
  ctx.beginPath();
  if (square) ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
  else ctx.arc(x, y, r, 0, Math.PI * 2);
}
