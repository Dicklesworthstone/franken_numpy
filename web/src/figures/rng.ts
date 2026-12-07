/**
 * Random streams, bit for bit: fnp-random's first draws in the page, beside NumPy's draws for the same
 * generator, seed and method, recorded by src/oracle/capture.py and shipped with the page. This is the "See the
 * first 12 draws" part of the fingerprint figure (figures/fingerprint.ts), which owns the generator and method
 * controls; the seed controls are its own. It is not a figure of its own any more.
 */
import { call, fromHex, pyRepr, type Reply } from "../client/engine";
import { $, $$, escape, failure, powers, quietUntilUsed } from "./lib";

interface Oracle {
  seeds: number[];
  draws: number;
  bitgens: string[];
  dists: Record<string, string>;
  series: Record<string, Record<string, string[]>>;
}

/** The arguments each method takes in the Python line, with `n` last; the engine uses the same defaults. */
export const ARGS: Record<string, string> = {
  random: "",
  standard_normal: "",
  standard_exponential: "",
  normal: "0.0, 1.0, ",
  uniform: "0.0, 1.0, ",
  exponential: "1.0, ",
  gamma: "2.0, 1.0, ",
  beta: "2.0, 5.0, ",
  standard_t: "3.0, ",
  vonmises: "0.0, 4.0, ",
  laplace: "0.0, 1.0, ",
  integers: "0, 100, ",
  binomial: "10, 0.5, ",
  poisson: "4.0, ",
  geometric: "0.25, ",
  hypergeometric: "20, 30, 10, ",
  permutation: "",
};

const MAX_SEED = (1n << 128n) - 1n;

/** The 64 bits a draw is stored in, as 16 hex digits: floats as IEEE-754, integers as two's complement. */
function bitsOf(kind: string, value: string) {
  if (kind === "int64") return BigInt.asUintN(64, BigInt(value)).toString(16).padStart(16, "0");
  return value;
}
/** How NumPy prints the draw. */
function shown(kind: string, value: string) {
  if (kind === "float64") return pyRepr(fromHex(value));
  if (kind === "uint64") return BigInt("0x" + value).toString();
  return value;
}
/** The hex digits, with the ones that differ from `other` marked. */
function nibbles(hex: string, other?: string) {
  if (!other) return escape(hex);
  let out = "";
  for (let i = 0; i < hex.length; i++) out += hex[i] === other[i] ? hex[i] : `<mark>${hex[i]}</mark>`;
  return out;
}
/** Units in the last place between two doubles of the same sign. */
function ulps(a: string, b: string) {
  const d = BigInt("0x" + a) - BigInt("0x" + b);
  return d < 0n ? -d : d;
}

/** The engine run time as the tally prints it. */
const took = (ms: number) => (ms < 0.1 ? "under 0.1 ms" : `${ms.toFixed(1)} ms`);

interface Choice {
  bitgen: string;
  dist: string;
  seed: string;
}
/** What the figure opens on. */
export const FIRST: Choice = { bitgen: "PCG64DXSM", dist: "standard_normal", seed: "12345" };

function pythonLine({ bitgen, dist, seed }: Choice, n: number) {
  if (dist === "raw") return `numpy.random.${bitgen}(${seed}).random_raw(${n})`;
  const args = dist === "permutation" ? String(n) : `${ARGS[dist] ?? ""}${n}`;
  return `numpy.random.Generator(numpy.random.${bitgen}(${seed})).${dist}(${args})`;
}
/** The line of Python that draws NumPy's side. */
export const callHtml = (c: Choice, n: number) => `<span class="c"># NumPy’s side, in Python</span>\n${escape(pythonLine(c, n))}`;
/** The engine's op and request for a choice. */
export const request = ({ bitgen, dist, seed }: Choice, n: number): [string, Record<string, unknown>] =>
  dist === "raw" ? ["raw", { bitgen, seed, n }] : ["rng", { bitgen, seed, dist, n }];

/**
 * What the figure writes from an answer of fnp-random: the rows of draws beside NumPy's (`theirs`, if NumPy's were
 * captured), and the tally under them. The build writes these for the first choice into the page (exact.ts),
 * unseen, so the figure has their height before the engine answers.
 */
export function drawn(reply: Reply, theirs: string[] | undefined, numpy: string, seed: string) {
  const kind: string = reply.kind;
  const ours: string[] = reply.values;
  const head = `<div class="draw-row draw-head" role="row"><span role="columnheader">#</span><span role="columnheader">FrankenNumPy <small>in this tab</small></span>${
    theirs ? `<span role="columnheader">NumPy ${escape(numpy)} <small>Linux x86-64</small></span><span role="columnheader" class="sr">Match</span>` : ""
  }</div>`;
  let same = 0;
  let worst = 0n;
  const rows = ours
    .map((v, i) => {
      const a = bitsOf(kind, v);
      const want = theirs?.[i];
      const b = want === undefined ? undefined : bitsOf(kind, want);
      const ok = b !== undefined && a === b;
      if (ok) same++;
      else if (b !== undefined && kind === "float64") {
        const d = ulps(a, b);
        if (d > worst) worst = d;
      }
      const cell = (value: string, bits: string, other?: string, who = "") =>
        `<span role="cell" class="val ${who === "fnp" ? "ours" : "theirs"}"><span class="who" aria-hidden="true">${who}</span><b>${escape(shown(kind, value))}</b><code class="bits" aria-label="bits ${bits}">${nibbles(bits, other)}</code></span>`;
      return `<div class="draw-row${b === undefined ? "" : ok ? " ok" : " off"}" role="row"><span role="cell" class="idx">${i}</span>${cell(v, a, b, "fnp")}${
        want === undefined || b === undefined
          ? ""
          : `${cell(want, b, a, "NumPy")}<span role="cell" class="mark" aria-label="${ok ? "bit-identical" : "differs"}">${ok ? "✓" : "≠"}</span>`
      }</div>`;
    })
    .join("");
  const ms = `fnp-random in WebAssembly, ${took(reply.ms)}`;
  let tally: string;
  if (!theirs) {
    tally = `This page carries NumPy’s values for the preset seeds; for seed ${escape(seed)}, run the line above in Python and compare. <span class="ms">${ms}</span>`;
  } else if (same === ours.length) {
    tally = `<b class="all">${same} of ${ours.length} draws bit-identical</b> <span class="ms">${ms}</span>`;
  } else {
    const off = ours.length - same;
    const by = worst > 0n ? `, the largest gap ${worst} unit${worst === 1n ? "" : "s"} in the last place` : "";
    tally = `<b class="some">${same} of ${ours.length} draws bit-identical</b>; ${off} differ${off === 1 ? "s" : ""} in the last bits${by}. This method calls the math library; see the note below. <span class="ms">${ms}</span>`;
  }
  return { rows: head + rows, tally };
}

/**
 * The first draws, inside the closed disclosure `details`: nothing is fetched or drawn until a reader opens it. `root`
 * is the figure, which quiets the live regions until it is used. Returns the setter the figure's generator and method
 * controls call.
 */
export function firstDraws(root: HTMLElement, details: HTMLDetailsElement) {
  const board = $(details, "[data-draws]");
  const tally = $(details, "[data-tally]");
  const callLine = $(details, "[data-call]");
  const seedInput = $<HTMLInputElement>(details, "[data-seed-input]");
  const seedField = seedInput.closest<HTMLElement>(".field")!;
  const seedButtons = $$<HTMLButtonElement>(details, "[data-seed]");
  let loading: Promise<Oracle> | undefined;
  let oracle: Oracle | undefined;

  const state = { ...FIRST };
  /** The last preset pressed: where an emptied seed field goes back to. */
  let preset = "12345";
  let revision = 0;
  // Input errors get their own line, so a typo does not wipe the tally of the draws still shown.
  const seedError = document.createElement("p");
  seedError.className = "seed-error";
  seedError.hidden = true;
  seedField.closest(".seed-pick")!.append(seedError);
  quietUntilUsed(root, tally, seedError);

  const pressSeed = (seed: string | null) => {
    for (const b of seedButtons) b.setAttribute("aria-pressed", String(b.dataset.seed === seed));
  };

  async function draw() {
    if (!details.open) return;
    const mine = ++revision;
    if (!oracle) {
      try {
        oracle = await (loading ??= fetch(board.dataset.src!).then((r) => {
          if (!r.ok) throw Error(`${r.status}`);
          return r.json() as Promise<Oracle>;
        }));
      } catch {
        loading = undefined;
        tally.textContent = "NumPy’s draws did not load. Closing and opening this again tries once more.";
        return;
      }
      if (mine !== revision) return;
    }
    const { bitgen, dist, seed } = state;
    callLine.innerHTML = callHtml(state, oracle.draws);
    const reply = await call(...request(state, oracle.draws));
    if (mine !== revision) return;
    if (!reply.ok) {
      board.innerHTML = "";
      tally.textContent = failure(reply, "fnp-random");
      return;
    }
    const theirs = oracle.series[`${bitgen}/${seed}`]?.[dist];
    const { rows, tally: said } = drawn(reply, theirs, board.dataset.numpy ?? "", seed);
    board.className = `draws${theirs ? "" : " solo"}`;
    board.setAttribute("role", "table");
    board.setAttribute("aria-label", `${reply.values.length} draws from ${pythonLine(state, oracle.draws)}`);
    board.innerHTML = rows;
    tally.innerHTML = said;
  }

  details.addEventListener("toggle", () => void draw());
  let timer = 0;
  const seedOk = () => {
    delete seedField.dataset.bad;
    seedError.hidden = true;
  };
  for (const b of seedButtons)
    b.addEventListener("click", () => {
      // A typed seed still waiting on its debounce must not replace the preset just pressed.
      clearTimeout(timer);
      state.seed = preset = b.dataset.seed!;
      seedInput.value = "";
      seedOk();
      pressSeed(state.seed);
      void draw();
    });

  seedInput.addEventListener("input", () => {
    clearTimeout(timer);
    const text = seedInput.value.trim().replace(/[_,\s]/g, "");
    if (!text) {
      // An emptied field goes back to the last preset.
      seedOk();
      if (state.seed !== preset) {
        state.seed = preset;
        pressSeed(preset);
        void draw();
      }
      return;
    }
    if (!/^\d+$/.test(text) || BigInt(text) > MAX_SEED) {
      seedField.dataset.bad = "";
      seedError.innerHTML = powers("A seed is a whole number from 0 to 2^128 − 1.");
      seedError.hidden = false;
      return;
    }
    seedOk();
    timer = window.setTimeout(() => {
      state.seed = BigInt(text).toString();
      pressSeed(state.seed);
      void draw();
    }, 220);
  });

  return (bitgen: string, dist: string) => {
    state.bitgen = bitgen;
    state.dist = dist;
    void draw();
  };
}
