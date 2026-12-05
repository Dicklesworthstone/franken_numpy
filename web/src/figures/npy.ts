/**
 * A .npy file, written by fnp-io in the page and compared byte for byte with what
 * numpy.save wrote for the same array on the CI oracle.
 */
import { call, warm } from "../client/engine";
import { $, $$, escape, failure, pick, quietUntilUsed, seg } from "./lib";

interface Case {
  descr: string;
  shape: number[];
  fortran: boolean;
  values: number[];
  hex: string;
}

type Region = "magic" | "version" | "hlen" | "dict" | "pad" | "payload";
const REGIONS: [Region, string][] = [
  ["magic", "Magic \\x93NUMPY"],
  ["version", "Version"],
  ["hlen", "Header length"],
  ["dict", "Header dictionary"],
  ["pad", "Padding to 64 bytes"],
  ["payload", "Payload"],
];

const bytesOf = (hex: string) => {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
};

/** Which part of the format each byte belongs to, read from the bytes themselves. */
function regions(b: Uint8Array) {
  const map: Region[] = new Array(b.length).fill("payload");
  const major = b[6] ?? 1;
  const lenBytes = major === 1 ? 2 : 4;
  const start = 8 + lenBytes;
  const headerLen = lenBytes === 2 ? (b[8] ?? 0) | ((b[9] ?? 0) << 8) : (b[8] ?? 0) | ((b[9] ?? 0) << 8) | ((b[10] ?? 0) << 16) | ((b[11] ?? 0) << 24);
  const end = Math.min(b.length, start + headerLen);
  let close = start;
  for (let i = end - 1; i >= start; i--)
    if (b[i] === 0x7d) {
      close = i;
      break;
    }
  for (let i = 0; i < b.length; i++) {
    if (i < 6) map[i] = "magic";
    else if (i < 8) map[i] = "version";
    else if (i < start) map[i] = "hlen";
    else if (i <= close) map[i] = "dict";
    else if (i < end) map[i] = "pad";
  }
  const text = new TextDecoder("latin1").decode(b.subarray(start, close + 1));
  return { map, start, end, headerLen, text, version: `${b[6]}.${b[7]}` };
}

const ascii = (x: number) => (x >= 0x20 && x < 0x7f ? String.fromCharCode(x) : "·");

/** The engine run time as the tally prints it. */
const took = (ms: number) => (ms < 0.1 ? "under 0.1 ms" : `${ms.toFixed(1)} ms`);

export default async function mount(root: HTMLElement) {
  warm();
  const host = $(root, "[data-npy]");
  const cases: Case[] = await (await fetch(host.dataset.src!)).json();
  const state = { descr: "<f8", shape: "2,4", order: "C" };
  const narrow = matchMedia("(max-width: 640px)");
  const orderButtons = $$<HTMLButtonElement>(root, '[data-seg="order"] button');
  const setOrder = seg(root, "order", (v) => {
    state.order = v;
    void render();
  });
  seg(root, "shape", (v) => {
    state.shape = v;
    void render();
  });
  pick(root, "descr", (v) => {
    state.descr = v;
    void render();
  });

  host.innerHTML = `<div class="npy-meta" data-meta></div><ul class="legend npy-legend">${REGIONS.map(([r, label]) => `<li class="r-${r}">${escape(label)}</li>`).join("")}</ul><div class="npy-dump scroll-x" data-dump></div><p class="npy-header"><span class="micro">The header, decoded</span><code data-dict></code></p><p class="npy-verdict" data-verdict aria-live="polite"></p>`;
  const meta = $(host, "[data-meta]");
  const dump = $(host, "[data-dump]");
  const dict = $(host, "[data-dict]");
  const verdict = $(host, "[data-verdict]");
  quietUntilUsed(root, verdict);
  let last: { ours: Uint8Array; theirs: Uint8Array; ms: number } | undefined;
  let revision = 0;

  function draw() {
    if (!last) return;
    const { ours, theirs, ms } = last;
    const r = regions(ours);
    const per = narrow.matches ? 8 : 16;
    let rows = "";
    let differ = 0;
    const n = Math.max(ours.length, theirs.length);
    for (let i = 0; i < n; i++) if (ours[i] !== theirs[i]) differ++;
    for (let row = 0; row < ours.length; row += per) {
      let hex = "";
      let text = "";
      for (let i = row; i < row + per; i++) {
        if (i >= ours.length) {
          hex += `<span class="b gap"></span>`;
          continue;
        }
        const off = ours[i] !== theirs[i];
        const title = !off
          ? ""
          : theirs[i] === undefined
            ? ` title="numpy.save’s file ends before this byte"`
            : ` title="numpy.save wrote ${theirs[i]!.toString(16).padStart(2, "0")} here"`;
        hex += `<span class="b r-${r.map[i]}${off ? " diff" : ""}"${title}>${ours[i]!.toString(16).padStart(2, "0")}</span>`;
        text += `<span class="r-${r.map[i]}${off ? " diff" : ""}">${escape(ascii(ours[i]!))}</span>`;
      }
      rows += `<div class="dump-row"><span class="off">${row.toString(16).padStart(4, "0")}</span><span class="hex" style="--per:${per}">${hex}</span><span class="asc">${text}</span></div>`;
    }
    dump.innerHTML = `<div class="dump" role="img" aria-label="Hex dump of the ${ours.length}-byte file fnp-io wrote">${rows}</div>`;
    dict.textContent = r.text;
    const payload = ours.length - r.end;
    meta.innerHTML = `<span><b>${ours.length}</b> bytes</span><span><b>${r.end}</b> of header, version ${r.version}</span><span><b>${payload}</b> of payload</span>${
      state.shape === "8" ? `<span class="note">A 1-D array is both C- and Fortran-contiguous, so numpy.save writes it in C order.</span>` : ""
    }`;
    const same = n - differ;
    verdict.innerHTML =
      differ === 0
        ? `<b class="all"><span aria-hidden="true">✓</span> ${same} of ${n} bytes identical to numpy.save</b> <span class="ms">fnp-io in WebAssembly, ${took(ms)}</span>`
        : `<b class="some"><span aria-hidden="true">≠</span> ${differ} of ${n} bytes differ from numpy.save</b>${
            ours.length !== theirs.length ? `; fnp-io wrote ${ours.length} bytes and NumPy ${theirs.length}` : ""
          }. The differing bytes are marked. <span class="ms">fnp-io in WebAssembly, ${took(ms)}</span>`;
  }

  async function render() {
    const oneD = state.shape === "8";
    for (const b of orderButtons) {
      const f = b.dataset.v === "F";
      b.disabled = oneD && f;
      b.title = oneD && f ? "A 1-D array is both C- and Fortran-contiguous; numpy.save writes it in C order." : "";
    }
    if (oneD && state.order === "F") {
      state.order = "C";
      setOrder("C");
    }
    const shape = state.shape.split(",").map(Number);
    const fortran = state.order === "F";
    // Any newer choice makes a reply still on its way stale, even one that never calls the engine.
    const mine = ++revision;
    const clear = (message: string) => {
      last = undefined;
      dump.innerHTML = "";
      meta.innerHTML = "";
      dict.textContent = "";
      verdict.textContent = message;
    };
    const found = cases.find((c) => c.descr === state.descr && c.shape.join(",") === state.shape && c.fortran === fortran);
    if (!found) return clear("NumPy’s file for this combination was not captured.");
    const reply = await call("npy_save", { descr: found.descr, shape, values: found.values, fortran });
    if (mine !== revision) return;
    if (!reply.ok) return clear(failure(reply, "fnp-io"));
    last = { ours: bytesOf(reply.hex), theirs: bytesOf(found.hex), ms: reply.ms };
    draw();
  }

  narrow.addEventListener("change", draw);
  await render();
}
