/**
 * The engine the page runs: FrankenNumPy's own crates (fnp-ndarray, fnp-dtype, fnp-random,
 * fnp-io) compiled to one WebAssembly command. Each call instantiates it, writes one JSON
 * request to its stdin and reads one JSON reply from its stdout. It is fetched and
 * compiled once, when a figure first needs it, and runs in a worker of its own
 * (src/client/engine-worker.ts), so that a long run does not hold up the page.
 */
import { run, type Run } from "./wasi";

declare const FNP_WEB_WASM: string;
declare const FNP_WEB_WORKER: string;

/** A request to the worker: the JSON for the engine's stdin. The module goes first, on its own. */
export interface Ask {
  id: number;
  stdin: string;
}
/**
 * The worker's reply: the run; `threw` when the run stopped with an error instead of an exit or a
 * trap (a stack deeper than a worker's, which is about half the page's, or memory it could not get);
 * or `lost` when no module arrived.
 */
export type Answer = { id: number; run: Run } | { id: number; threw: true } | { id: number; lost: true };

let module: Promise<WebAssembly.Module> | undefined;
function load() {
  if (!module) {
    module = (async () => {
      try {
        return await WebAssembly.compileStreaming(fetch(FNP_WEB_WASM));
      } catch {
        // A server that sends the wrong type: compile from the bytes instead.
        return WebAssembly.compile(await (await fetch(FNP_WEB_WASM)).arrayBuffer());
      }
    })();
    module.catch(() => (module = undefined));
  }
  return module;
}

/* ---------- The engine's thread ---------- */
// Where a worker cannot start, cannot take the module or stops, requests run on this thread
// instead, as they always did: the same run, the same reply.
let worker: Worker | null | undefined;
let sent = false;
let ids = 0;
const waiting = new Map<number, { module: WebAssembly.Module; stdin: string; done: (r: Run | Promise<Run>) => void }>();

function thread() {
  if (worker === undefined) {
    try {
      worker = new Worker(FNP_WEB_WORKER, { name: "fnp-engine" });
      worker.onmessage = (e: MessageEvent<Answer>) => answer(e.data);
      worker.onerror = worker.onmessageerror = () => here();
    } catch {
      worker = null;
    }
  }
  return worker;
}

/** Gives up on the worker: what it still owes runs here, in the order it was asked, and so does everything after. */
function here() {
  worker?.terminate();
  worker = null;
  for (const [id, w] of waiting) {
    waiting.delete(id);
    w.done(run(w.module, { stdin: w.stdin }));
  }
}

function answer(a: Answer) {
  const w = waiting.get(a.id);
  if (!w) return;
  if ("lost" in a) return here();
  waiting.delete(a.id);
  // A run that threw runs again here, so that it ends as it would have on this thread: done, or the same error.
  w.done("run" in a ? a.run : run(w.module, { stdin: w.stdin }));
}

/** Runs the command once with this stdin: in the worker if there is one, here if not. */
function execute(compiled: WebAssembly.Module, stdin: string): Promise<Run> {
  const w = thread();
  if (w && !sent) {
    // The module goes once, before the first request; a browser that cannot send one gets no worker.
    try {
      w.postMessage(compiled);
      sent = true;
    } catch {
      here();
    }
  }
  if (!worker) return run(compiled, { stdin });
  const id = ++ids;
  const reply = new Promise<Run>((done) => waiting.set(id, { module: compiled, stdin, done }));
  worker.postMessage({ id, stdin } satisfies Ask);
  return reply;
}

/** Starts fetching the engine and its worker early, for a figure that is about to need them. */
export const warm = () => {
  void load().catch(() => {});
  thread();
};

export interface Reply {
  ok: boolean;
  error?: { kind: string; message: string; code?: string };
  /** Milliseconds the engine ran, measured around its `_start`. */
  ms: number;
  /**
   * Milliseconds of the op's own work as the engine timed it, for ops that report one: for
   * `ufunc_bench`, the kernel alone, without drawing its data.
   */
  kernelMs?: number;
  [key: string]: any;
}

/**
 * The requests the engine has run on this page so far, answered or refused: each request of a `batch` counts once, as
 * the engine answers each on its own. A request whose engine did not load is not counted. The engine section's counter
 * (figures/calls.ts) reads it.
 */
let runs = 0;
export const answered = () => runs;

/**
 * One request to the engine. A reply always arrives: a refused request, a panic in the engine
 * (reported with its message) and an engine that will not load all come back as `ok: false`.
 */
export async function call(op: string, request: Record<string, unknown> = {}): Promise<Reply> {
  let r: Run;
  try {
    r = await execute(await load(), JSON.stringify({ op, ...request }));
  } catch (e) {
    return { ok: false, error: { kind: "engine", message: `The engine did not load: ${e instanceof Error ? e.message : String(e)}` }, ms: 0 };
  }
  runs += op === "batch" && Array.isArray(request.requests) ? request.requests.length : 1;
  let reply: Reply;
  try {
    if (r.trapped) throw new Error("trapped");
    reply = JSON.parse(new TextDecoder().decode(r.stdout));
    // The engine's own `ms` is kept as `kernelMs`; `ms` becomes the whole run's, as every figure reads it.
    if (typeof reply?.ms === "number") reply.kernelMs = reply.ms;
  } catch {
    const said = r.stderr.trim().split("\n").find((l) => l.includes("panicked")) ?? r.stderr.trim();
    reply = { ok: false, error: { kind: "engine", message: said || `the engine stopped with code ${r.code}` }, ms: 0 };
  }
  reply.ms = r.ms;
  return reply;
}

/* ---------- Floats as NumPy prints them ---------- */
const scratch = new DataView(new ArrayBuffer(8));
/** The IEEE-754 double whose bits are this hex string. */
export function fromHex(hex: string) {
  scratch.setBigUint64(0, BigInt("0x" + hex));
  return scratch.getFloat64(0);
}
/** Python's repr of a float: the shortest string that reads back to the same double. */
export function pyRepr(x: number) {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (Object.is(x, -0)) return "-0.0";
  const abs = Math.abs(x);
  if (abs !== 0 && (abs < 1e-4 || abs >= 1e16)) {
    // Python: 1e-05, 1.5e+16; JavaScript: 1e-5, 1.5e+16.
    const [m, e] = x.toExponential().split("e");
    const exp = Number(e);
    return `${m}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
  }
  const s = String(x);
  return s.includes(".") || s.includes("e") ? s : s + ".0";
}
