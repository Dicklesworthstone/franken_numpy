/**
 * The numeric promotion table: fnp-dtype's `promote` for every pair, computed in the page,
 * beside `numpy.result_type` for the same pair, recorded by src/oracle/capture.py on the oracle host and shipped in
 * numpy.json.
 */
import { call, warm } from "../client/engine";
import { $, dtypeKind, embedded, escape, failure, powers, quietUntilUsed } from "./lib";

interface Table {
  dtypes: string[];
  table: string[][];
}

const SHORT: Record<string, string> = {
  bool: "bool",
  int8: "i8",
  int16: "i16",
  int32: "i32",
  int64: "i64",
  uint8: "u8",
  uint16: "u16",
  uint32: "u32",
  uint64: "u64",
  float16: "f16",
  float32: "f32",
  float64: "f64",
  complex64: "c64",
  complex128: "c128",
};
const short = (d: string) => SHORT[d] ?? d;
const bits = (d: string) => Number(d.match(/\d+/)?.[0] ?? 0);
/** Significand bits, the implicit bit included. */
const MANTISSA: Record<string, number> = { float16: 11, float32: 24, float64: 53 };
const PART: Record<string, string> = { complex64: "float32", complex128: "float64" };

/** One line on why `a` with `b` gives `r`. `look` reads the same table, for a complex number's parts. */
function reason(a: string, b: string, r: string, look: (x: string, y: string) => string) {
  const ka = dtypeKind(a);
  const kb = dtypeKind(b);
  if (a === b) return `The same dtype in gives the same dtype out.`;
  if (ka === "b" || kb === "b") return `bool combines with any other dtype as that dtype.`;
  if (ka === "c" || kb === "c") {
    const [cx, other] = ka === "c" ? [a, b] : [b, a];
    if (dtypeKind(other) === "c") return `Two complex types: the wider pair of floats, ${r}.`;
    const part = PART[cx]!;
    const widened = look(part, other);
    return widened === part
      ? `${cx} is a pair of ${part}s, which already hold every ${other}, so it stays ${r}.`
      : `${cx} is a pair of ${part}s; ${part} with ${other} gives ${widened}, so the pair widens to ${r}.`;
  }
  if (ka === "f" && kb === "f") return `Two floats: the wider one, ${r}.`;
  if (ka === "f" || kb === "f") {
    const [fl, int] = ka === "f" ? [a, b] : [b, a];
    if (r === fl && fl === "float64")
      return `float64 is the widest float NumPy promotes to, so it takes every integer type, rounding above 2^53.`;
    if (r === fl) return `${fl} has ${MANTISSA[fl]} bits of significand, enough to hold every ${int} exactly.`;
    return `${fl} has ${MANTISSA[fl]} bits of significand, too few for every ${int}, so the result widens to ${r}.`;
  }
  if (ka === kb) return `Two ${ka === "i" ? "signed" : "unsigned"} integers: the wider one, ${r}.`;
  const [u, s] = ka === "u" ? [a, b] : [b, a];
  if (r === "float64") return `No NumPy integer holds both ${u}’s maximum, 2^64 − 1, and ${s}’s negative numbers, so the result is float64.`;
  return `${r} is the smallest signed integer that holds ${u}’s range, 0 to 2^${bits(u)} − 1, and ${s}’s negative numbers.`;
}

/** The engine run time as the tally prints it. */
const took = (ms: number) => (ms < 0.1 ? "under 0.1 ms" : `${ms.toFixed(1)} ms`);

/*
 * What the figure writes from fnp-dtype's table (`ours`, in the order of `dtypes`) beside NumPy's. The build writes
 * these, with the first pair picked, into the page (exact.ts), unseen, so the figure has their height before the
 * engine answers.
 */
/** How many pairs agree. */
export function tallyHtml(ours: string[][], numpy: Table, ms: number) {
  const n = numpy.dtypes.length;
  let agree = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (ours[i]![j] === numpy.table[i]![j]) agree++;
  return `<b class="${agree === n * n ? "all" : "some"}">${agree} of ${n * n} pairs agree with numpy.result_type</b> <span class="ms">fnp-dtype in WebAssembly, ${took(ms)}</span>`;
}

/** The table. */
export function gridHtml(ours: string[][], numpy: Table) {
  const dtypes = numpy.dtypes;
  // The headers are for the eye; each cell's own label names both dtypes and the result.
  const head = `<span class="corner" aria-hidden="true">+</span>${dtypes
    .map((d) => `<span aria-hidden="true" class="ch k-${dtypeKind(d)}" data-c="${dtypes.indexOf(d)}" title="${d}">${short(d)}</span>`)
    .join("")}`;
  const rows = dtypes
    .map((r, i) => {
      const cells = dtypes
        .map((c, j) => {
          const res = ours[i]![j]!;
          const same = res === numpy.table[i]![j];
          return `<button type="button" class="cell k-${dtypeKind(res)}${same ? "" : " off"}" data-r="${i}" data-c="${j}" tabindex="-1" aria-label="${short(res)}${same ? "" : "≠"}: ${r} with ${c} gives ${res}${same ? "" : `; NumPy gives ${numpy.table[i]![j]}`}">${short(res)}${same ? "" : "≠"}</button>`;
        })
        .join("");
      return `<span aria-hidden="true" class="rh k-${dtypeKind(r)}" data-r="${i}" title="${r}">${short(r)}</span>${cells}`;
    })
    .join("");
  return `<div class="promo-grid" role="group" aria-label="Promotion of every pair of numeric dtypes; the arrow keys move between cells" style="--n:${dtypes.length}">${head}${rows}</div>`;
}

/** What one pair gives, and why. */
export function pickHtml(ours: string[][], numpy: Table, i: number, j: number) {
  const dtypes = numpy.dtypes;
  const at = (x: string, y: string) => ours[dtypes.indexOf(x)]![dtypes.indexOf(y)]!;
  const a = dtypes[i]!;
  const b = dtypes[j]!;
  const r = ours[i]![j]!;
  const theirs = numpy.table[i]![j]!;
  const kind = (d: string) => `<span class="dt k-${dtypeKind(d)}">${d}</span>`;
  return `<p class="formula">${kind(a)} <span class="op">+</span> ${kind(b)} <span class="op">→</span> ${kind(r)}</p>
<p class="agree ${r === theirs ? "yes" : "no"}">${
    r === theirs
      ? `<span aria-hidden="true">✓</span> numpy.result_type(${a}, ${b}) is ${theirs} too`
      : `<span aria-hidden="true">≠</span> numpy.result_type(${a}, ${b}) is ${theirs}`
  }</p><p class="reason">${powers(escape(reason(a, b, r, at)))}</p>`;
}

/** The pair the figure opens on, the rule most people meet first: uint64 with a signed integer. */
export const opening = (dtypes: string[]) => [dtypes.indexOf("uint64"), dtypes.indexOf("int8")] as const;

export default async function mount(root: HTMLElement) {
  warm();
  const host = $(root, "[data-table]");
  const out = $(root, "[data-pick-out]");
  const tally = $(root, "[data-tally]");
  const numpy = embedded<Table>(root, "promotion");
  // The first cell and the tally are filled on load; only what follows a reader's own choice is announced.
  quietUntilUsed(root, out, tally);
  const reply = await call("promote");
  if (!reply.ok) {
    host.innerHTML = `<p class="noscript">${escape(failure(reply, "fnp-dtype"))}</p>`;
    return;
  }
  const dtypes: string[] = reply.dtypes;
  const ours: string[][] = reply.table;
  const n = dtypes.length;
  // The two tables are compared cell by cell, so both must list the dtypes in the same order.
  if (dtypes.join() !== numpy.dtypes.join()) {
    host.innerHTML = `<p class="noscript">The engine and the captured NumPy table list the dtypes in different orders, so they cannot be compared here.</p>`;
    return;
  }
  tally.innerHTML = tallyHtml(ours, numpy, reply.ms);
  host.innerHTML = gridHtml(ours, numpy);
  const grid = host.firstElementChild as HTMLElement;
  const cells = [...grid.querySelectorAll<HTMLButtonElement>(".cell")];
  const heads = [...grid.querySelectorAll<HTMLElement>(".ch, .rh")];

  let current = -1;
  function show(i: number, j: number, focus = false) {
    const index = i * n + j;
    if (index !== current) {
      cells[current]?.setAttribute("tabindex", "-1");
      current = index;
    }
    const cell = cells[index]!;
    cell.setAttribute("tabindex", "0");
    if (focus) cell.focus();
    for (const c of cells) {
      const r = Number(c.dataset.r);
      const k = Number(c.dataset.c);
      c.classList.toggle("line", r === i || k === j);
      c.classList.toggle("on", r === i && k === j);
    }
    for (const h of heads) h.classList.toggle("line", Number(h.dataset.r ?? -1) === i || Number(h.dataset.c ?? -1) === j);
    out.innerHTML = pickHtml(ours, numpy, i, j);
  }

  grid.addEventListener("pointerover", (e) => {
    const cell = (e.target as HTMLElement).closest<HTMLButtonElement>(".cell");
    if (cell && (e as PointerEvent).pointerType !== "touch") show(Number(cell.dataset.r), Number(cell.dataset.c));
  });
  grid.addEventListener("click", (e) => {
    const cell = (e.target as HTMLElement).closest<HTMLButtonElement>(".cell");
    if (cell) show(Number(cell.dataset.r), Number(cell.dataset.c), true);
  });
  grid.addEventListener("focusin", (e) => {
    const cell = (e.target as HTMLElement).closest<HTMLButtonElement>(".cell");
    if (cell) show(Number(cell.dataset.r), Number(cell.dataset.c));
  });
  grid.addEventListener("keydown", (e) => {
    const cell = (e.target as HTMLElement).closest<HTMLButtonElement>(".cell");
    if (!cell) return;
    let i = Number(cell.dataset.r);
    let j = Number(cell.dataset.c);
    switch (e.key) {
      case "ArrowRight":
        j = Math.min(n - 1, j + 1);
        break;
      case "ArrowLeft":
        j = Math.max(0, j - 1);
        break;
      case "ArrowDown":
        i = Math.min(n - 1, i + 1);
        break;
      case "ArrowUp":
        i = Math.max(0, i - 1);
        break;
      case "Home":
        j = 0;
        break;
      case "End":
        j = n - 1;
        break;
      default:
        return;
    }
    e.preventDefault();
    show(i, j, true);
  });
  show(...opening(dtypes));
}
