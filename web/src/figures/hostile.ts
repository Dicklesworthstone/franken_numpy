/**
 * Crafted files: each one's bytes, the bytes that matter highlighted, fnp-io's verdict computed
 * live in the page, and NumPy's outcome as recorded on the oracle when the page was built. The
 * reader can also open a file of their own: fnp-io reads it in the tab, and nothing is uploaded.
 */
import { call, type Reply, warm } from "../client/engine";
import { $, $$, embedded, escape, failure, fmtShape, grouped, quietUntilUsed, reduced } from "./lib";

export interface Recorded {
  hex: string;
  /** A file the reader opened: its bytes as they are, and as base64 for the engine. */
  bytes?: Uint8Array;
  b64?: string;
  /** What NumPy did with the file on the oracle; none for a file the reader opened. */
  numpy?: { loaded: boolean; summary?: string; exception?: string; message?: string };
}
/** Below this width in pixels the dump shows 8 bytes a row instead of 16 (hardened.css picks the build's dump by it too). */
const ROW_BREAK = 560;
/** The largest file of their own a reader can open here (the engine takes up to 64 MiB). */
const OWN_LIMIT = 32 * 1024 * 1024;
/** A file's bytes as base64, by way of a data URL, which the browser builds without a string per byte. */
const base64 = (file: Blob) =>
  new Promise<string>((done, fail) => {
    const reader = new FileReader();
    reader.onload = () => done(String(reader.result).slice(String(reader.result).indexOf(",") + 1));
    reader.onerror = () => fail(reader.error);
    reader.readAsDataURL(file);
  });
/** A dark-to-bright ramp for the heatmap, after matplotlib's inferno. */
const ramp = (t: number) => {
  const stops: [number, number, number][] = [
    [6, 7, 28],
    [120, 28, 109],
    [237, 105, 37],
    [252, 255, 164],
  ];
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const [a, b] = [stops[i]!, stops[i + 1]!];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)} ${Math.round(a[1] + (b[1] - a[1]) * f)} ${Math.round(a[2] + (b[2] - a[2]) * f)})`;
};
type Role = "magic" | "len" | "hot" | "sig";
interface Span {
  from: number;
  to: number; // exclusive
  role: Role;
  label: string;
}

const ICON_OK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';
const ICON_NO = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>';

const bytesOf = (hex: string) => Uint8Array.from(hex.match(/../g) ?? [], (h) => parseInt(h, 16));
const ascii = (b: number) => (b >= 0x20 && b < 0x7f ? String.fromCharCode(b) : "·");

function find(bytes: Uint8Array, needle: number[], from = 0) {
  outer: for (let i = from; i <= bytes.length - needle.length; i++) {
    for (let j = 0; j < needle.length; j++) if (bytes[i + j] !== needle[j]) continue outer;
    return i;
  }
  return -1;
}

/** Where the header dictionary of a .npy file starts, and how long its length field is. */
function npyLayout(bytes: Uint8Array) {
  const major = bytes[6] ?? 1;
  const lenBytes = major === 1 ? 2 : 4;
  const start = 8 + lenBytes;
  let end = start;
  while (end < bytes.length && bytes[end] !== 0x0a) end++;
  return { lenBytes, start, end: Math.min(end, bytes.length) };
}

/** The bytes in the header text that follow `key`: the value of 'shape' or 'descr'. */
function headerValue(bytes: Uint8Array, start: number, end: number, key: "shape" | "descr") {
  const text = Array.from(bytes.subarray(start, end), (b) => String.fromCharCode(b)).join("");
  const at = text.indexOf(`'${key}':`);
  if (at < 0) return null;
  let i = at + key.length + 3;
  while (text[i] === " ") i++;
  let j = i;
  if (text[i] === "(") j = text.indexOf(")", i) + 1;
  else if (text[i] === "'") j = text.indexOf("'", i + 1) + 1;
  return { from: start + i, to: start + j };
}

function spansFor(id: string, bytes: Uint8Array): Span[] {
  const spans: Span[] = [];
  if (bytes[0] === 0x93) {
    const { lenBytes, start, end } = npyLayout(bytes);
    spans.push({ from: 0, to: 6, role: "magic", label: "magic string \\x93NUMPY" });
    spans.push({
      from: 6,
      to: 8,
      role: id === "future_version" ? "hot" : "magic",
      label: `format version ${bytes[6]}.${bytes[7]}`,
    });
    spans.push({
      from: 8,
      to: 8 + lenBytes,
      role: id === "header_bomb" ? "hot" : "len",
      label: `header length field, ${lenBytes} bytes, little-endian`,
    });
    const key = ["size_overflow", "negative_dim", "truncated"].includes(id) ? "shape" : ["bad_descr", "pickle"].includes(id) ? "descr" : null;
    if (key) {
      const v = headerValue(bytes, start, end, key);
      if (v) spans.push({ ...v, role: "hot", label: `the '${key}' value in the header dictionary` });
    }
  } else {
    // A ZIP archive: the signatures, and the fields the crafted archive lies in.
    const local = find(bytes, [0x50, 0x4b, 0x03, 0x04]);
    const central = find(bytes, [0x50, 0x4b, 0x01, 0x02]);
    const eocd = find(bytes, [0x50, 0x4b, 0x05, 0x06]);
    if (local >= 0) spans.push({ from: local, to: local + 4, role: "sig", label: "local file header signature PK\\x03\\x04" });
    if (central >= 0) spans.push({ from: central, to: central + 4, role: "sig", label: "central directory signature PK\\x01\\x02" });
    if (id === "npz_declared_3gib") {
      if (local >= 0) spans.push({ from: local + 22, to: local + 26, role: "hot", label: "uncompressed size in the local header" });
      if (central >= 0) spans.push({ from: central + 24, to: central + 28, role: "hot", label: "uncompressed size in the central directory" });
    }
    if (eocd >= 0) {
      spans.push({ from: eocd, to: eocd + 4, role: "sig", label: "end of central directory PK\\x05\\x06" });
      if (id === "npz_members") spans.push({ from: eocd + 8, to: eocd + 12, role: "hot", label: "member counts in the end record" });
    }
  }
  return spans;
}

const roleAt = (spans: Span[], i: number) => {
  let role: Role | null = null;
  for (const s of spans) if (i >= s.from && i < s.to) role = s.role === "hot" || !role ? s.role : role;
  return role;
};

/**
 * The hex dump: the first 160 bytes, plus every row that holds a highlighted byte. Gaps are
 * collapsed, and so are rows of nothing but the spaces that pad a header to 64 bytes.
 */
function dump(bytes: Uint8Array, spans: Span[], perRow: number) {
  const rows = Math.ceil(bytes.length / perRow);
  const shown = new Set<number>();
  const padding = (from: number, to: number) => {
    for (let i = from; i < to; i++) if (bytes[i] !== 0x20) return false;
    return true;
  };
  for (let r = 0; r < rows; r++) {
    const from = r * perRow;
    if (from < 160 && !padding(from, Math.min(bytes.length, from + perRow))) shown.add(r);
  }
  for (const s of spans) for (let i = s.from; i < s.to; i++) shown.add(Math.floor(i / perRow));
  let html = "";
  let gap = 0;
  let pad = true;
  const flush = () => {
    if (gap) html += `<div class="hx-gap">… ${grouped(gap)} ${pad ? `byte${gap === 1 ? "" : "s"} of header padding` : `more byte${gap === 1 ? "" : "s"}`} …</div>`;
    gap = 0;
    pad = true;
  };
  for (let r = 0; r < rows; r++) {
    const from = r * perRow;
    const to = Math.min(bytes.length, from + perRow);
    if (!shown.has(r)) {
      if (gap && pad !== padding(from, to)) flush();
      if (!padding(from, to)) pad = false;
      gap += to - from;
      continue;
    }
    flush();
    let hex = "";
    let asc = "";
    for (let i = from; i < from + perRow; i++) {
      if (i >= to) {
        // Invisible, but as wide as a byte, so the text column stays aligned on a short last row.
        hex += '<span class="b pad">00</span>';
        continue;
      }
      const role = roleAt(spans, i);
      const cls = role ? ` ${role}` : "";
      hex += `<span class="b${cls}">${bytes[i]!.toString(16).padStart(2, "0")}</span>`;
      asc += `<span class="a${cls}">${escape(ascii(bytes[i]!))}</span>`;
    }
    html += `<div class="hx-row"><span class="off">${from.toString(16).padStart(4, "0")}</span><span class="hx">${hex}</span><span class="asc">${asc}</span></div>`;
  }
  flush();
  return html;
}

/** The header dictionary as text, with the problem value marked. */
function headerText(bytes: Uint8Array, spans: Span[]) {
  if (bytes[0] !== 0x93) return "";
  const { start, end } = npyLayout(bytes);
  const hot = spans.find((s) => s.role === "hot" && s.from >= start && s.to <= end);
  const text = (a: number, b: number) => Array.from(bytes.subarray(a, b), (c) => String.fromCharCode(c)).join("");
  // Only the dictionary's tail is padding; a space before the marked value is part of the text.
  const body = hot
    ? `${escape(text(start, hot.from))}<mark>${escape(text(hot.from, hot.to))}</mark>${escape(text(hot.to, end).trimEnd())}`
    : escape(text(start, end).trimEnd());
  return `<p class="hdr"><span class="micro">Header dictionary</span><code>${body}</code></p>`;
}

/** What the two outcomes mean side by side, written from the recorded NumPy message and the live verdict. */
const NOTES: Record<string, (fnpRefused: boolean, numpyLoaded: boolean) => string | null> = {
  valid: (f, n) => (!f && n ? "Both read it: the same shape and dtype." : null),
  header_bomb: (f, n) =>
    f && !n ? "NumPy took the length field at its word and asked for 200,000,000 bytes of header; only 74 followed. fnp-io checks the field against its 65,536-byte budget before it reads the header." : null,
  size_overflow: (f, n) =>
    f && !n ? "NumPy multiplied the shape in 64-bit integers, which wrapped around to 12,884,901,887 elements, and asked for 96 GiB. fnp-io multiplies with overflow checks and stops at the overflow." : null,
  negative_dim: (f, n) => (f && !n ? "Both refuse. fnp-io reads each dimension as an unsigned size, so −1 never becomes a dimension." : null),
  truncated: (f, n) =>
    f && !n ? "Both refuse. NumPy finds out by reading: it asked for 262,144 bytes and got 16. fnp-io compares the payload’s length with the shape before it decodes anything." : null,
  pickle: (f, n) => (f && !n ? "Both refuse: an object array needs allow_pickle=True in either library." : null),
  future_version: (f, n) => (f && !n ? "Both refuse a format version that does not exist." : null),
  bad_descr: (f, n) => (f && !n ? "Both refuse a descriptor that names no dtype." : null),
  npz_members: (f, n) =>
    f && n ? "NumPy opened it as an empty archive. fnp-io checks the end record against what the archive holds and refuses the mismatch." : null,
  npz_declared_3gib: (f, n) =>
    f && n ? "NumPy opened the archive and read the 160-byte member. fnp-io budgets an archive by its declared decoded size, 2 GiB at most, and refuses before it inflates anything." : null,
};

function numpyPanel(r: Recorded, numpyName: string) {
  const n = r.numpy;
  // The reader's own file has no recorded NumPy outcome: its panel shows what is inside instead.
  if (!n) return `<div class="verdict-panel wait preview" data-preview><p class="who">Inside the file</p><p class="state">Reading…</p></div>`;
  return n.loaded
    ? `<div class="verdict-panel ok"><p class="who">${numpyName} <span>(recorded)</span></p><p class="state">${ICON_OK}Loaded</p><p class="detail">${escape(n.summary ?? "")}</p></div>`
    : `<div class="verdict-panel refuse"><p class="who">${numpyName} <span>(recorded)</span></p><p class="state">${ICON_NO}Raised ${escape(n.exception ?? "an error")}</p><p class="detail"><code>${escape(n.message ?? "")}</code></p></div>`;
}

/** The figure's name for NumPy, with the version that recorded the outcomes. */
export const numpyNameOf = (version: string) => `NumPy ${escape(version)}`.trim();

/**
 * What the figure shows for a file (`meta` is its id, name and line): its bytes at `perRow` a row, its header, NumPy's
 * recorded outcome, and fnp-io's panel while it reads, or `fnp` once it has answered. `note` fills the line that sets
 * the two outcomes side by side, or with null hides it. The build writes this for the first file into the page
 * (hardened.ts), unseen, so the figure has its height before fnp-io answers.
 */
export function fileHtml(meta: [string, string, string], rec: Recorded, perRow: number, numpyName: string, fnp?: string, note?: string | null) {
  const bytes = rec.bytes ?? bytesOf(rec.hex);
  const spans = spansFor(meta[0], bytes);
  const legend = [
    ["magic", bytes[0] === 0x93 ? "Magic and version" : ""],
    ["sig", bytes[0] === 0x93 ? "" : "ZIP signatures"],
    ["len", spans.some((s) => s.role === "len") ? "Header length" : ""],
    ["hot", "The bytes in question"],
  ].filter(([, t]) => t);
  const described = spans.filter((s) => s.role === "hot").map((s) => s.label);
  return `<p class="what"><b>${escape(meta[1])}.</b> ${escape(meta[2])}</p>
<div class="hx-box"><p class="sr">A hex dump of the file’s ${bytes.length} bytes. Highlighted: ${escape(described.join("; ") || "the magic string, version and header length")}.</p><div class="hexdump" aria-hidden="true">${dump(bytes, spans, perRow)}</div>
<ul class="legend hx-legend" aria-hidden="true">${legend.map(([k, t]) => `<li class="hk-${k}">${t}</li>`).join("")}<li class="size">${grouped(bytes.length)} bytes</li></ul></div>
${headerText(bytes, spans)}
<div class="verdicts-2">${fnp ?? `<div class="verdict-panel wait" data-fnp><p class="who">fnp-io <span>(in this tab)</span></p><p class="state">Reading…</p></div>`}${numpyPanel(rec, numpyName)}</div>
<p class="contrast" data-compare${note === null ? " hidden" : ""}>${note ? escape(note) : ""}</p>`;
}

/**
 * fnp-io's answer for a file, as its panel, the words the one-line verdict uses for it, and the note that sets it
 * beside NumPy's recorded outcome, if there is one.
 */
export function verdictOf(id: string, rec: Recorded, r: Reply) {
  let html: string;
  let refused = true;
  let fnpSaid: string;
  // Browsers coarsen performance.now(), so a very fast run reads as zero.
  const ms = !Number.isFinite(r.ms) ? "" : r.ms < 0.1 ? "under 0.1 ms" : r.ms < 1 ? `${r.ms.toFixed(2)} ms` : `${r.ms.toFixed(1)} ms`;
  const foot = `<p class="ms">fnp_io::load_auto · WebAssembly${ms ? ` · ${ms}` : ""}</p>`;
  if (r.ok) {
    refused = false;
    const what =
      r.format === "npz"
        ? `an .npz archive with ${r.members.length} member${r.members.length === 1 ? "" : "s"}${r.members.length ? `: ${r.members.map((m: any) => `${escape(m.name)} ${fmtShape(m.shape)} ${escape(m.descr)}`).join(", ")}` : ""}`
        : `shape ${fmtShape(r.shape)}, dtype <code>${escape(r.descr)}</code>, ${grouped(r.payload_bytes)} payload bytes`;
    // What fnp-io verified before it trusted the file enough to allocate for it.
    const checks =
      r.format === "npz"
        ? ["End record and member count, at most 4,096", "Declared size, at most 2 GiB decoded", "Each member’s .npy header, as below"]
        : ["Magic string and format version", "Header length, at most 64 KiB", "Header dictionary and dtype", "Rank, at most 32", "Element count, overflow-checked", "Payload length against the shape"];
    html = `<div class="verdict-panel ok" data-fnp><p class="who">fnp-io <span>(in this tab)</span></p><p class="state">${ICON_OK}Loaded</p><p class="detail">${what}</p><ul class="checks">${checks
      .map((c) => `<li>${ICON_OK}${c}</li>`)
      .join("")}</ul>${foot}</div>`;
    fnpSaid = "fnp-io loaded it";
  } else if (r.error?.kind === "engine") {
    html = `<div class="verdict-panel wait" data-fnp><p class="who">fnp-io <span>(in this tab)</span></p><p class="state">The engine did not run</p><p class="detail">${escape(failure(r, "fnp-io"))}</p></div>`;
    fnpSaid = "the engine did not run";
  } else {
    const e = r.error ?? { kind: "unknown", message: "no reason given" };
    html = `<div class="verdict-panel refuse" data-fnp><p class="who">fnp-io <span>(in this tab)</span></p><p class="state">${ICON_NO}Refused</p><p class="detail"><code>${escape(e.kind).replace("::", "::<wbr>")}</code>${e.code ? ` <span class="code">${escape(e.code)}</span>` : ""}</p><p class="detail msg">${escape(e.message)}</p>${foot}</div>`;
    fnpSaid = `fnp-io refused it${e.code ? ` with ${e.code}` : ""}`;
  }
  const note = rec.numpy ? NOTES[id]?.(refused, rec.numpy.loaded) : null;
  return { html, fnpSaid, note: note ?? null };
}

/** The request that has fnp-io read a file. */
export const request = (rec: Recorded) => (rec.b64 ? { b64: rec.b64, allow_pickle: false } : { hex: rec.hex, allow_pickle: false });

export default async function hostile(root: HTMLElement) {
  warm();
  const box = $(root, "[data-hostile]");
  const out = $(box, "[data-out]");
  // The dump is rebuilt on every choice; only this one-line verdict is announced.
  const said = $(box, "[data-said]");
  quietUntilUsed(root, said);
  const numpyName = numpyNameOf(box.dataset.numpy ?? "");
  const files = embedded<[string, string, string][]>(root, "files");
  const buttons = $$<HTMLButtonElement>(box, "[data-file]");
  const recorded: Record<string, Recorded> = await (await fetch(box.dataset.src!)).json();

  let current = buttons.find((b) => b.getAttribute("aria-pressed") === "true")?.dataset.file ?? files[0]![0];
  let revision = 0;
  let verdict = "";
  let lastWidth = 0;

  const perRow = () => (out.clientWidth < ROW_BREAK ? 8 : 16);

  function render(id: string) {
    const rec = recorded[id];
    const meta = files.find((f) => f[0] === id);
    if (!rec || !meta) return;
    lastWidth = out.clientWidth;
    out.innerHTML = fileHtml(meta, rec, perRow(), numpyName);
    if (verdict) fill(id, verdict);
  }

  function fill(id: string, html: string) {
    const panel = out.querySelector<HTMLElement>("[data-fnp]");
    if (panel) panel.outerHTML = html;
  }

  const strip = $(box, ".files");
  /** On narrow screens the list is a strip that scrolls sideways: keep the chosen file in view, without moving the page. */
  function reveal(button: HTMLElement) {
    if (strip.scrollWidth <= strip.clientWidth + 1) return;
    const s = strip.getBoundingClientRect();
    const b = button.getBoundingClientRect();
    if (b.left >= s.left && b.right <= s.right) return;
    strip.scrollTo({ left: strip.scrollLeft + b.left - s.left - 16, behavior: reduced() ? "auto" : "smooth" });
  }

  /**
   * Shows a file and has fnp-io read it. The first file's view, as it stands once fnp-io answers, is in the page
   * already, unseen (hardened.ts): it is written once, when the answer comes, so the figure does not change height.
   */
  async function select(id: string, first = false) {
    current = id;
    verdict = "";
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.file === id));
    const chosen = buttons.find((b) => b.dataset.file === id);
    if (chosen) reveal(chosen);
    if (first) lastWidth = out.clientWidth;
    else render(id);
    const mine = ++revision;
    const rec = recorded[id]!;
    // `call` never rejects: a missing or crashed engine comes back as an error of kind "engine".
    const r = await call("npy_load", request(rec));
    if (mine !== revision) return;
    const { html, fnpSaid, note } = verdictOf(id, rec, r);
    verdict = html;
    if (first) render(id);
    else fill(id, html);
    const compare = out.querySelector<HTMLElement>("[data-compare]");
    if (compare) {
      compare.textContent = note ?? "";
      compare.hidden = !note;
    }
    if (!rec.numpy) preview(r);
    const meta = files.find((f) => f[0] === id);
    const numpySaid = !rec.numpy ? "" : rec.numpy.loaded ? `; ${numpyName} loaded it` : `; ${numpyName} raised ${rec.numpy.exception ?? "an error"}`;
    said.textContent = `${meta?.[1] ?? id}: ${fnpSaid}${numpySaid}.`;
  }

  /** What is inside a file the reader opened: its numbers, a picture of a 2-D array, the first values. */
  function preview(r: any) {
    const panel = out.querySelector<HTMLElement>("[data-preview]");
    if (!panel) return;
    if (!r.ok) {
      panel.outerHTML = `<div class="verdict-panel refuse preview" data-preview><p class="who">Inside the file</p><p class="state">Nothing read</p><p class="detail">fnp-io stopped before allocating anything, so no part of the file was trusted.</p></div>`;
      return;
    }
    const st = r.stats;
    const short = (v: unknown) => {
      const x = Number(v);
      return Number.isFinite(x) ? String(Number(x.toPrecision(6))) : String(v);
    };
    const stats = st ? `<dl class="pv-stats"><div><dt>min</dt><dd>${escape(short(st.min))}</dd></div><div><dt>max</dt><dd>${escape(short(st.max))}</dd></div><div><dt>mean</dt><dd>${escape(short(st.mean))}</dd></div></dl>` : "";
    const first = (r.preview as string[] | undefined)?.slice(0, 12) ?? [];
    panel.outerHTML = `<div class="verdict-panel ok preview" data-preview><p class="who">Inside the file <span>(decoded in this tab)</span></p>${
      r.grid?.values || r.line ? `<canvas class="pv-map" data-map role="img" aria-label="${r.grid ? "A picture of the array’s values" : "The array’s values as a line"}"></canvas>` : ""
    }${stats}${first.length ? `<p class="detail pv-first"><code>${first.map(escape).join(", ")}${(r.preview?.length ?? 0) > first.length ? ", …" : ""}</code></p>` : ""}</div>`;
    const canvas = out.querySelector<HTMLCanvasElement>("[data-map]");
    if (r.grid?.values && canvas) {
      // A 2-D array as a heatmap, or an RGB image in its own colours; block means, at most 96 × 96.
      const { rows, cols, values, channels } = r.grid as { rows: number; cols: number; values: number[]; channels?: number };
      const rgb = channels === 3;
      canvas.width = cols;
      canvas.height = rows;
      // Drawn at the array's own proportions, which the downsampled grid may not keep.
      const shape = (r.shape as number[] | undefined) ?? [rows, cols];
      const [h, w] = [shape[0] ?? rows, shape[1] ?? cols];
      canvas.style.aspectRatio = `${w} / ${h}`;
      canvas.style.width = `min(100%, ${(15 * w) / h}rem)`;
      const ctx = canvas.getContext("2d")!;
      for (let y = 0; y < rows; y++)
        for (let x = 0; x < cols; x++) {
          const i = y * cols + x;
          ctx.fillStyle = rgb
            ? `rgb(${Math.round(values[i * 3]! * 255)} ${Math.round(values[i * 3 + 1]! * 255)} ${Math.round(values[i * 3 + 2]! * 255)})`
            : ramp(values[i]!);
          ctx.fillRect(x, y, 1, 1);
        }
    } else if (r.line?.points?.length > 1 && canvas) {
      // A 1-D array as a line, from block means of at most 512 points.
      const pts = r.line.points as number[];
      canvas.width = 640;
      canvas.height = 200;
      canvas.style.aspectRatio = "16 / 5";
      canvas.style.width = "100%";
      canvas.style.imageRendering = "auto";
      const ctx = canvas.getContext("2d")!;
      const lo = Math.min(...pts);
      const hi = Math.max(...pts);
      ctx.strokeStyle = "#ed6925";
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = (i / (pts.length - 1)) * 636 + 2;
        const y = 196 - ((p - lo) / (hi - lo || 1)) * 192;
        if (i) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
      });
      ctx.stroke();
    } else canvas?.remove();
  }

  /* ---------- A file of the reader's own ---------- */
  const ownInput = box.querySelector<HTMLInputElement>("[data-own-input]");
  async function openOwn(file: File) {
    if (file.size > OWN_LIMIT) {
      said.textContent = `${file.name} is ${grouped(file.size)} bytes; this page opens files up to ${grouped(OWN_LIMIT)} bytes.`;
      out.innerHTML = `<p class="what"><b>${escape(file.name)}.</b> ${grouped(file.size)} bytes: larger than the ${OWN_LIMIT / 1024 / 1024} MiB this demo reads. fnp_io itself takes far larger files from Rust or Python.</p>`;
      return;
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    recorded.own = { hex: "", bytes, b64: await base64(file) };
    const entry: [string, string, string] = ["own", file.name, `${grouped(bytes.length)} bytes of your own, read by fnp-io in this tab. Nothing is uploaded.`];
    const at = files.findIndex((f) => f[0] === "own");
    if (at >= 0) files[at] = entry;
    else files.push(entry);
    for (const b of buttons) b.setAttribute("aria-pressed", "false");
    await select("own");
  }
  ownInput?.addEventListener("change", () => {
    const file = ownInput.files?.[0];
    if (file) void openOwn(file);
    ownInput.value = "";
  });
  // Drop a file anywhere on the figure.
  box.addEventListener("dragover", (e) => {
    e.preventDefault();
    box.dataset.drop = "";
  });
  box.addEventListener("dragleave", () => delete box.dataset.drop);
  box.addEventListener("drop", (e) => {
    e.preventDefault();
    delete box.dataset.drop;
    const file = e.dataTransfer?.files?.[0];
    if (file) void openOwn(file);
  });

  for (const b of buttons) b.addEventListener("click", () => void select(b.dataset.file!));
  // Arrow keys move between files, as in a list of options.
  box.querySelector(".files")!.addEventListener("keydown", (e) => {
    const k = (e as KeyboardEvent).key;
    if (k !== "ArrowDown" && k !== "ArrowUp" && k !== "ArrowLeft" && k !== "ArrowRight") return;
    const i = buttons.indexOf(document.activeElement as HTMLButtonElement);
    if (i < 0) return;
    e.preventDefault();
    const next = buttons[(i + (k === "ArrowDown" || k === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length]!;
    next.focus();
    void select(next.dataset.file!);
  });

  // Re-lay the dump when its width crosses the row-length threshold.
  let timer = 0;
  new ResizeObserver(() => {
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      if ((out.clientWidth < ROW_BREAK) !== (lastWidth < ROW_BREAK)) {
        const note = out.querySelector<HTMLElement>("[data-compare]")?.textContent ?? "";
        render(current);
        const compare = out.querySelector<HTMLElement>("[data-compare]");
        if (compare) {
          compare.textContent = note;
          compare.hidden = !note;
        }
      }
    }, 120);
  }).observe(out);

  await select(current, true);
}
