/**
 * The engine's own thread. src/client/engine.ts starts this worker the first time a figure
 * needs the engine, sends it the compiled module once, then one message per request. Each
 * request runs the WASI command once, exactly as it would on the page, and requests are
 * served one at a time in the order they arrive, so replies come back in that order too.
 */
import type { Answer, Ask } from "./engine";
import { run } from "./wasi";

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<WebAssembly.Module | Ask>) => void) | null;
  postMessage(message: Answer, transfer?: Transferable[]): void;
};

let module: WebAssembly.Module | undefined;
let line: Promise<void> = Promise.resolve();

scope.onmessage = (e) => {
  const m = e.data;
  if (m instanceof WebAssembly.Module) {
    module = m;
    return;
  }
  line = line.then(() => serve(m));
};

async function serve({ id, stdin }: Ask) {
  if (!module) return scope.postMessage({ id, lost: true });
  try {
    const r = await run(module, { stdin });
    // stdout is a fresh buffer of exactly its length: hand it over instead of copying it.
    scope.postMessage({ id, run: r }, [r.stdout.buffer as ArrayBuffer]);
  } catch {
    // The run stopped with an error, or its reply could not be sent: the page runs it again itself.
    // Either way this never rejects, so the requests behind it are still served.
    scope.postMessage({ id, threw: true });
  }
}
