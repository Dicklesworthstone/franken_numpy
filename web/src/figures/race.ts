/**
 * A race in the reader's own tab: fnp-ufunc's sort, compiled to WebAssembly, against the
 * browser's built-in typed-array sort, each on 1,048,576 standard-normal values of the same dtype.
 * Each lane times its sort alone, not the data it is given, and runs off the page's thread: the
 * engine's in its worker, the browser's in one of its own. The lanes run one after the other.
 */
import { sortTime, type Lane } from "../client/browser-sort";
import { call, warm } from "../client/engine";
import { $, $$, failure, quietUntilUsed, seg } from "./lib";

declare const FNP_SORT_WORKER: string;

const N = 1 << 20;

/* ---------- The browser's lane ---------- */
// It runs in src/client/browser-sort-worker.ts. Where that worker cannot start or stops, or has
// no Float16Array, the lane runs on this thread instead, as it always did.
let sorter: Worker | null | undefined;
let waiting: ((ms: number | null) => void) | undefined;

function settle(ms: number | null) {
  const done = waiting;
  waiting = undefined;
  done?.(ms);
}

/** The browser lane's worker, started on first use; null once it cannot run. */
function thread() {
  if (sorter === undefined) {
    try {
      sorter = new Worker(FNP_SORT_WORKER, { name: "fnp-race" });
      sorter.onmessage = (e: MessageEvent<number | null>) => settle(e.data);
      sorter.onerror = sorter.onmessageerror = () => {
        sorter?.terminate();
        sorter = null;
        settle(null);
      };
    } catch {
      sorter = null;
    }
  }
  return sorter;
}

/** The lane on this thread. The page offers float16 only where it has a Float16Array, so this always times a sort. */
const here = (lane: Lane) => sortTime(lane) as number;

/** Milliseconds the browser's own sort took on the lane's values: in the worker, or here. */
function browserLane(lane: Lane): Promise<number> {
  const w = thread();
  if (!w) return Promise.resolve(here(lane));
  return new Promise((done) => {
    waiting = (ms) => done(ms ?? here(lane));
    w.postMessage(lane);
  });
}

export default async function mount(root: HTMLElement) {
  warm();
  thread();
  const lanes = $(root, "[data-lanes]");
  const said = $(root, "[data-said]");
  const run = $<HTMLButtonElement>(root, "[data-run]");
  quietUntilUsed(root, said);
  // float16 only where the browser has a Float16Array to race with.
  const hasF16 = typeof (globalThis as any).Float16Array === "function";
  if (!hasF16) for (const b of $$<HTMLButtonElement>(root, '[data-seg="dtype"] button')) if (b.dataset.v === "float16") b.remove();
  let dtype = "float64";
  let busy = false;
  // A dtype picked while a race runs gets a race of its own once that one ends, as it did when
  // the browser's lane held the page's thread and the click waited for it.
  let picked = false;

  const lane = (who: string, ms: number | null, top: number, cls: string) =>
    `<div class="rl ${cls}"><span class="rl-who">${who}</span><span class="rl-track"><i style="--w:${ms === null ? 0 : Math.max(1.5, (ms / top) * 100).toFixed(1)}%"></i></span><b class="num">${ms === null ? "…" : `${ms.toFixed(1)} ms`}</b></div>`;

  async function race() {
    if (busy) {
      picked = true;
      return;
    }
    busy = true;
    run.disabled = true;
    // Both lanes sort this dtype, whatever is picked meanwhile.
    const d = dtype;
    lanes.innerHTML = lane("fnp-ufunc, WebAssembly", null, 1, "fnp") + lane("Your browser’s sort", null, 1, "js");
    said.textContent = `Sorting ${N.toLocaleString("en-US")} ${d} values, twice…`;
    // Let the page paint the empty lanes before the work starts.
    await new Promise((r) => setTimeout(r, 30));
    const r = await call("ufunc_bench", { kernel: "sort", dtype: d, n: N, seed: Math.floor(Math.random() * 1e9), bitgen: "PCG64DXSM" });
    const js = await browserLane({ dtype: d, n: N });
    busy = false;
    run.disabled = false;
    if (!r.ok) said.textContent = failure(r, "fnp-ufunc");
    else {
      // The engine's own time for the sort, as the browser's lane times its sort: not the draw before it.
      const fnp = r.kernelMs ?? r.ms;
      const top = Math.max(fnp, js);
      lanes.innerHTML = lane("fnp-ufunc, WebAssembly", fnp, top, "fnp") + lane(`Your browser’s ${d === "float16" ? "Float16Array" : "Float64Array"}.sort`, js, top, "js");
      const x = js / fnp;
      said.innerHTML =
        x >= 1.05
          ? `<b class="win">${x.toFixed(1)}× faster</b> than your browser’s own sort, on ${N.toLocaleString("en-US")} ${d} values, in this tab.`
          : x >= 0.95
            ? `Level with your browser’s own sort on this run. Timings in a busy tab vary: run it again.`
            : `Your browser’s sort took this run. Timings in a busy tab vary: run it again.`;
    }
    if (picked) {
      picked = false;
      void race();
    }
  }

  seg(root, "dtype", (v) => {
    dtype = v;
    void race();
  });
  run.addEventListener("click", () => void race());
  await race();
}
