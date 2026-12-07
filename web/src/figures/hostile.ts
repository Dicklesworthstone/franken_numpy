/**
 * The hostile-file showdown. Three parts, all read by fnp-io in the tab:
 *
 * - Crafted files as cards, verdict first: what NumPy did with each file's bytes (src/oracle/capture.py recorded it on
 *   the oracle host, numpy.json) against fnp-io's refusal, live, with its reason code and time. A card opens on a
 *   click to show the bytes that matter, highlighted, and the header they spell.
 * - An X-ray for any .npy: a real sample (static/samples, public-domain and CC0 sources) or the reader's own file,
 *   read in the tab and never uploaded. fnp-io's checks before it allocates, the shape and dtype, and a preview.
 * - The build draws the memory picture above them (hardened.ts); it has no script.
 *
 * The cards' verdicts and the first sample are read when the figure mounts, about a viewport before it is seen, and
 * each is written in one update.
 */
import { call, type Reply, warm } from "../client/engine";
import { $, $$, embedded, escape, failure, fmtShape, grouped, quietUntilUsed } from "./lib";

export interface Recorded {
  hex: string;
  /** What NumPy did with the file on the oracle. */
  numpy: { loaded: boolean; summary?: string; exception?: string; message?: string };
}
/** fnp-io's budgets, read from crates/fnp-io/src/lib.rs when the page is built (hardened.ts). */
export interface Budgets {
  header: number;
  rank: number;
  members: number;
  archive: number;
}
/** A sample file's name on the button, and its file under /samples/. */
export interface Sample {
  file: string;
  label: string;
  bytes: number;
}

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
/** A dark-to-bright ramp for a 2-D array of numbers, after matplotlib's inferno. */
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
  return [Math.round(a[0] + (b[0] - a[0]) * f), Math.round(a[1] + (b[1] - a[1]) * f), Math.round(a[2] + (b[2] - a[2]) * f)];
};
type Role = "magic" | "len" | "hot" | "sig";
interface Span {
  from: number;
  to: number; // exclusive
  role: Role;
  label: string;
}

export const bytesOf = (hex: string) => Uint8Array.from(hex.match(/../g) ?? [], (h) => parseInt(h, 16));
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

/** The header length a .npy file's length field gives (little-endian, 2 bytes in version 1, 4 after). */
function headerLength(bytes: Uint8Array) {
  const { lenBytes } = npyLayout(bytes);
  let n = 0;
  for (let i = lenBytes - 1; i >= 0; i--) n = n * 256 + (bytes[8 + i] ?? 0);
  return n;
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
 * The hex dump, 8 bytes a row: the first 160 bytes, plus every row that holds a highlighted byte. Gaps are
 * collapsed, and so are rows of nothing but the spaces that pad a header to 64 bytes.
 */
function dump(bytes: Uint8Array, spans: Span[], perRow = 8) {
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

/** A card's bytes, as its disclosure shows them once a reader opens it: the header, then the dump. */
export function bytesHtml(id: string, hex: string) {
  const bytes = bytesOf(hex);
  const spans = spansFor(id, bytes);
  const legend = [
    ["magic", bytes[0] === 0x93 ? "Magic and version" : ""],
    ["sig", bytes[0] === 0x93 ? "" : "ZIP signatures"],
    ["len", spans.some((s) => s.role === "len") ? "Header length" : ""],
    ["hot", "The bytes in question"],
  ].filter(([, t]) => t);
  const described = spans.filter((s) => s.role === "hot").map((s) => s.label);
  return `${headerText(bytes, spans)}<div class="hx-box"><p class="sr">A hex dump of the file’s ${bytes.length} bytes. Highlighted: ${escape(described.join("; ") || "the magic string, version and header length")}.</p><div class="hexdump" aria-hidden="true">${dump(bytes, spans)}</div><ul class="legend hx-legend" aria-hidden="true">${legend
    .map(([k, t]) => `<li class="hk-${k}">${t}</li>`)
    .join("")}</ul></div>`;
}

/** What the two outcomes mean side by side, written from the recorded NumPy message and the live verdict. */
export const NOTES: Record<string, (fnpRefused: boolean, numpyLoaded: boolean) => string | null> = {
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

/**
 * NumPy's outcome in a few words, from its own recorded message: `trusted` when NumPy took the file at its word (it
 * loaded a lying archive, or asked for what the header claimed), not when it refused the file as fnp-io did.
 */
export function numpySaid(n: Recorded["numpy"]) {
  const msg = n.message ?? "";
  if (n.loaded) return { what: "opens it", why: (n.summary ?? "").replace(/(\d+) (\w+)\(s\)/g, (_, k, w) => `${k} ${w}${k === "1" ? "" : "s"}`), trusted: true };
  const alloc = /Unable to allocate ([\d.]+ \w+)/.exec(msg);
  if (alloc) return { what: `asks for ${alloc[1]}`, why: n.exception ?? "", trusted: true };
  const header = /reading array header, expected (\d+) bytes/.exec(msg);
  if (header) {
    const b = Number(header[1]);
    return { what: `expects a ${b % 1e6 === 0 ? `${grouped(b / 1e6)} MB` : `${grouped(b)}-byte`} header`, why: n.exception ?? "", trusted: true };
  }
  return { what: "refuses it too", why: n.exception ?? "", trusted: false };
}

/** A time as a card prints it; browsers coarsen performance.now(), so a very fast run reads as zero. */
const took = (ms: number) => (!Number.isFinite(ms) ? "" : ms < 0.1 ? "under 0.1 ms" : ms < 1 ? `${ms.toFixed(2)} ms` : `${ms.toFixed(1)} ms`);

/** fnp-io's line on a card, from its reply: refused with a reason code, loaded, or not run. */
export function fnpLine(r: Reply) {
  const head = `<span class="hc-who">fnp-io</span>`;
  if (r.error?.kind === "engine") return `${head}<span class="hc-what">did not run</span><code class="hc-code">${escape(failure(r, "fnp-io"))}</code>`;
  if (r.ok) return `${head}<span class="hc-what">loaded it</span><span class="tm">${took(r.ms)}</span><code class="hc-code">${escape(r.format ?? "")}</code>`;
  // A narrow card wraps a long reason code at its underscores, not in the middle of a word.
  const code = escape(r.error?.code ?? r.error?.kind ?? "").replaceAll("_", "_<wbr>");
  return `${head}<span class="hc-what">refused it</span><span class="tm">${took(r.ms)}</span><code class="hc-code">${code}</code>`;
}

/** A crafted file's card. `fnp` is fnp-io's line (the build writes it unseen; the script writes the tab's own). */
export function cardHtml(id: string, label: string, rec: Recorded, fnp: string) {
  const n = numpySaid(rec.numpy);
  const note = NOTES[id]?.(true, rec.numpy.loaded) ?? "";
  return `<li><details class="hc${n.trusted ? " trusted" : ""}" data-file="${id}"><summary><span class="hc-top"><span class="hc-name">${escape(label)}</span><span class="hc-size">${grouped(rec.hex.length / 2)} B</span></span><span class="hc-row np"><span class="hc-who">NumPy</span><span class="hc-what">${escape(n.what)}</span><span class="hc-why">${escape(n.why)}</span></span><span class="hc-row fnp" data-fnp>${fnp}</span><span class="hc-more">See the bytes</span></summary><div class="hc-body"><p class="hc-note">${escape(note)}</p><div data-bytes></div></div></details></li>`;
}

/* ---------- The X-ray ---------- */

/** NumPy's dtype name for a .npy descriptor such as "<f8" or "|u1". */
const dtypeOf = (descr: string) => {
  const m = /^[<>|=]?([biufc])(\d+)$/.exec(descr);
  if (!m) return descr;
  const size = Number(m[2]) * 8;
  return { b: "bool", i: `int${size}`, u: `uint${size}`, f: `float${size}`, c: `complex${size}` }[m[1] as "b"];
};
const itemsize = (descr: string) => Number(/(\d+)$/.exec(descr)?.[1] ?? NaN);
/** A byte budget as the checklist prints it: 64 KiB, 2 GiB. */
const size = (b: number) => (b >= 2 ** 30 && b % 2 ** 30 === 0 ? `${b / 2 ** 30} GiB` : b >= 1024 && b % 1024 === 0 ? `${b / 1024} KiB` : `${grouped(b)} bytes`);
const shortNum = (v: unknown) => {
  const x = Number(v);
  return Number.isFinite(x) ? String(Number(x.toPrecision(6))) : String(v);
};

/**
 * What the X-ray says about a file fnp-io read (`r`): its name and size, shape and dtype, the checks fnp-io made before
 * it allocated, and the numbers fnp-ufunc computed from it. Always the same lines, so the panel never changes height.
 */
export function xrayHtml(name: string, bytes: Uint8Array, r: Reply, b: Budgets) {
  const ok = (t: string) => `<li class="ok">${t}</li>`;
  const no = (t: string) => `<li class="no">${t}</li>`;
  const blank = "<li>&nbsp;</li>";
  const top = `<p class="xr-name"><b>${escape(name)}</b><span>${grouped(bytes.length)} bytes</span></p>`;
  // One line that never wraps (hardened.css), so the time needs no box of its own.
  const time = (verb: string) => `<p class="xr-time">${verb} in <span class="tm">${took(r.ms)}</span>, in this tab</p>`;
  if (r.error?.kind === "engine")
    return `${top}<p class="xr-shape bad">The engine did not run</p><ul class="xr-checks">${no(escape(failure(r, "fnp-io")))}${blank}${blank}${blank}</ul><p class="xr-stats">&nbsp;</p><p class="xr-time">&nbsp;</p>`;
  if (!r.ok)
    return `${top}<p class="xr-shape bad">Refused: <code>${escape(r.error?.code ?? r.error?.kind ?? "")}</code></p><ul class="xr-checks">${no(escape(r.error?.message ?? ""))}${no("Nothing allocated for the array")}${no("Nothing decoded")}${blank}</ul><p class="xr-stats">&nbsp;</p>${time("fnp-io refused it")}`;
  if (r.format === "npz") {
    const members = (r.members as { name: string; shape: number[]; descr: string }[]) ?? [];
    return `${top}<p class="xr-shape">.npz archive, ${members.length} member${members.length === 1 ? "" : "s"}</p><ul class="xr-checks">${ok(`${members.length} members, at most ${grouped(b.members)}`)}${ok(`Declared size within ${size(b.archive)} decoded`)}${ok(
      escape(members.slice(0, 3).map((m) => `${m.name} ${fmtShape(m.shape)} ${m.descr}`).join(", ") || "no members"),
    )}${blank}</ul><p class="xr-stats">&nbsp;</p>${time("fnp-io read it")}`;
  }
  if (r.format !== "npy") return `${top}<p class="xr-shape">${escape(String(r.format))}</p><ul class="xr-checks">${blank}${blank}${blank}${blank}</ul><p class="xr-stats">&nbsp;</p>${time("fnp-io read it")}`;
  const shape = r.shape as number[];
  const each = itemsize(r.descr);
  const st = r.stats;
  return `${top}<p class="xr-shape">shape ${fmtShape(shape)} · ${escape(dtypeOf(r.descr) ?? r.descr)} <code>${escape(r.descr)}</code></p><ul class="xr-checks">${ok(
    `Magic string, format version ${(r.version as number[]).join(".")}`,
  )}${ok(`Header ${grouped(headerLength(bytes))} bytes, budget ${size(b.header)}`)}${ok(`Rank ${shape.length}, at most ${b.rank}`)}${ok(
    Number.isFinite(each) ? `${grouped(r.count)} × ${each} byte${each === 1 ? "" : "s"} = ${grouped(r.payload_bytes)}-byte payload` : `${grouped(r.payload_bytes)}-byte payload, as the shape says`,
  )}</ul><p class="xr-stats">${st ? `min ${escape(shortNum(st.min))} · max ${escape(shortNum(st.max))} · mean ${escape(shortNum(st.mean))}` : "&nbsp;"}</p>${time("fnp-io read it")}`;
}

/** The X-ray's picture of what fnp-io decoded: a 2-D uint8 array as an image, 1-D as a waveform, a table otherwise. */
function preview(canvas: HTMLCanvasElement, table: HTMLElement, r: any, w: number, h: number) {
  const ratio = Math.min(devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(w * ratio));
  canvas.height = Math.max(1, Math.round(h * ratio));
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  table.innerHTML = "";
  if (r && !r.ok && r.error?.kind !== "engine") table.innerHTML = `<p class="xr-none">0 bytes allocated</p>`;
  if (!r?.ok) return;
  const W = canvas.width;
  const H = canvas.height;
  const grey = r.descr === "|u1" || r.descr === "u1";
  const shape0 = (r.shape as number[] | undefined) ?? [];
  // A picture for an 8-bit image or any array wide enough in both directions to look like one; a table of a few
  // columns (342 penguins × 4 measurements) reads better as its numbers.
  if (r.grid?.values && (grey || Math.min(shape0[0] ?? 0, shape0[1] ?? 0) >= 16)) {
    // A picture of the array: grey for 8-bit values, a heatmap otherwise; block means, at most 96 × 96 (the engine's).
    const { rows, cols, values, channels } = r.grid as { rows: number; cols: number; values: (number | null)[]; channels?: number };
    const img = new ImageData(cols, rows);
    for (let i = 0; i < rows * cols; i++) {
      let rgb: number[];
      if (channels === 3) rgb = [0, 1, 2].map((c) => Math.round((values[i * 3 + c] ?? 0) * 255));
      else if (grey) rgb = [0, 0, 0].map(() => Math.round((values[i] ?? 0) * 255));
      else rgb = ramp(values[i] ?? 0);
      img.data.set([...rgb, values[i] === null ? 0 : 255], i * 4);
    }
    const shape = (r.shape as number[]) ?? [rows, cols];
    const scale = Math.min(W / (shape[1] ?? cols), H / (shape[0] ?? rows));
    const dw = (shape[1] ?? cols) * scale;
    const dh = (shape[0] ?? rows) * scale;
    // Through a bitmap of its own so it scales smoothly.
    const small = new OffscreenCanvas(cols, rows);
    small.getContext("2d")!.putImageData(img, 0, 0);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(small, (W - dw) / 2, (H - dh) / 2, dw, dh);
    return;
  }
  if (r.line?.points?.length > 1) {
    // A 1-D array as a waveform, from the engine's block means.
    const pts = (r.line.points as (number | null)[]).map((p) => p ?? 0);
    const lo = Math.min(0, ...pts);
    const hi = Math.max(0, ...pts);
    const y = (v: number) => H - 4 * ratio - ((v - lo) / (hi - lo || 1)) * (H - 8 * ratio);
    ctx.fillStyle = "#fb7185";
    const bw = W / pts.length;
    pts.forEach((p, i) => {
      const a = y(0);
      const b = y(p);
      ctx.fillRect(i * bw, Math.min(a, b), Math.max(1, bw * 0.8), Math.max(1, Math.abs(b - a)));
    });
    return;
  }
  // Anything else: its first values, as NumPy prints them, in the array's own rows.
  const first = (r.preview as string[] | undefined) ?? [];
  const shape = r.shape as number[];
  const cols = shape.length === 2 ? Math.min(shape[1]!, 6) : Math.min(first.length, 4);
  const per = shape.length === 2 ? shape[1]! : cols;
  let rows = "";
  for (let i = 0; i < 6 && i * per < first.length; i++)
    rows += `<tr>${first
      .slice(i * per, i * per + cols)
      .map((v) => `<td>${escape(v)}</td>`)
      .join("")}</tr>`;
  table.innerHTML = rows ? `<table><tbody>${rows}</tbody></table>` : "";
}

export default async function hostile(root: HTMLElement) {
  warm();
  const box = $(root, "[data-hostile]");
  const said = $(box, "[data-said]");
  quietUntilUsed(root, said);
  const budgets = embedded<Budgets>(root, "budgets");
  const recorded: Promise<Record<string, Recorded>> = fetch(box.dataset.src!).then((r) => r.json());
  const cards = $$<HTMLDetailsElement>(box, "details.hc");

  /* ---------- The cards: every crafted file through fnp-io, then every card's line in one update ---------- */
  async function verdicts() {
    const files = await recorded;
    const lines: [HTMLElement, string][] = [];
    for (const card of cards) {
      const rec = files[card.dataset.file!];
      if (!rec) continue;
      // `call` never rejects: a missing or crashed engine comes back as an error of kind "engine".
      const r = await call("npy_load", { hex: rec.hex, allow_pickle: false });
      lines.push([$(card, "[data-fnp]"), fnpLine(r)]);
    }
    for (const [el, html] of lines) el.innerHTML = html;
  }
  // A card's bytes are drawn the first time it opens.
  for (const card of cards)
    card.addEventListener("toggle", async () => {
      const at = $(card, "[data-bytes]");
      if (!card.open || at.childElementCount) return;
      const rec = (await recorded)[card.dataset.file!];
      if (rec) at.innerHTML = bytesHtml(card.dataset.file!, rec.hex);
      const fnp = $(card, "[data-fnp]");
      const code = fnp.querySelector(".hc-code")?.textContent;
      said.textContent = `${$(card, ".hc-name").textContent}: NumPy ${$(card, ".hc-row.np .hc-what").textContent}; fnp-io ${fnp.querySelector(".hc-what")?.textContent ?? ""}${code ? ` with ${code}` : ""}.`;
    });

  /* ---------- The X-ray ---------- */
  const xr = $(box, "[data-xray]");
  const facts = $(xr, "[data-xr]");
  const canvas = $<HTMLCanvasElement>(xr, "[data-xr-pic]");
  const table = $(xr, "[data-xr-table]");
  const samples = $$<HTMLButtonElement>(xr, "[data-sample]");
  const ownInput = $<HTMLInputElement>(xr, "[data-own-input]");
  let picW = 0;
  let picH = 0;
  let shown: any;
  new ResizeObserver(([e]) => {
    if (!e) return;
    picW = e.contentRect.width;
    picH = e.contentRect.height;
    if (shown) preview(canvas, table, shown, picW, picH);
  }).observe(canvas);
  let revision = 0;
  /** Reads bytes through fnp-io and writes the X-ray, all in one update. */
  async function read(name: string, bytes: Uint8Array, b64: string) {
    const mine = ++revision;
    const r = await call("npy_load", { b64, allow_pickle: false });
    if (mine !== revision) return;
    shown = r;
    facts.innerHTML = xrayHtml(name, bytes, r, budgets);
    if (picW) preview(canvas, table, r, picW, picH);
    said.textContent = r.ok
      ? `${name}: fnp-io loaded it${r.shape ? `, shape ${fmtShape(r.shape)}, ${dtypeOf(r.descr)}` : ""}.`
      : `${name}: ${r.error?.kind === "engine" ? "the engine did not run" : `fnp-io refused it with ${r.error?.code ?? r.error?.kind}`}.`;
  }
  const press = (file: string | null) => {
    for (const s of samples) s.setAttribute("aria-pressed", String(s.dataset.sample === file));
  };
  async function sample(file: string) {
    press(file);
    const res = await fetch(`/samples/${file}`);
    if (!res.ok) {
      said.textContent = `${file} did not load.`;
      return;
    }
    const blob = await res.blob();
    await read(file, new Uint8Array(await blob.arrayBuffer()), await base64(blob));
  }
  for (const s of samples) s.addEventListener("click", () => void sample(s.dataset.sample!));

  /* ---------- A file of the reader's own: read in this tab, never sent anywhere ---------- */
  async function openOwn(file: File) {
    press(null);
    if (file.size > OWN_LIMIT) {
      ++revision;
      shown = undefined;
      facts.innerHTML = `<p class="xr-name"><b>${escape(file.name)}</b><span>${grouped(file.size)} bytes</span></p><p class="xr-shape bad">Larger than the ${OWN_LIMIT / 1024 / 1024} MiB this page reads</p><ul class="xr-checks"><li>fnp_io itself takes far larger files from Rust or Python.</li><li>&nbsp;</li><li>&nbsp;</li><li>&nbsp;</li></ul><p class="xr-stats">&nbsp;</p><p class="xr-time">&nbsp;</p>`;
      if (picW) preview(canvas, table, undefined, picW, picH);
      said.textContent = `${file.name} is ${grouped(file.size)} bytes; this page opens files up to ${grouped(OWN_LIMIT)} bytes.`;
      return;
    }
    await read(file.name, new Uint8Array(await file.arrayBuffer()), await base64(file));
  }
  ownInput.addEventListener("change", () => {
    const file = ownInput.files?.[0];
    if (file) void openOwn(file);
    ownInput.value = "";
  });
  xr.addEventListener("dragover", (e) => {
    e.preventDefault();
    xr.dataset.drop = "";
  });
  xr.addEventListener("dragleave", () => delete xr.dataset.drop);
  xr.addEventListener("drop", (e) => {
    e.preventDefault();
    delete xr.dataset.drop;
    const file = e.dataTransfer?.files?.[0];
    if (file) void openOwn(file);
  });

  const first = samples.find((s) => s.getAttribute("aria-pressed") === "true")?.dataset.sample;
  await Promise.all([verdicts(), first ? sample(first) : Promise.resolve()]);
}
