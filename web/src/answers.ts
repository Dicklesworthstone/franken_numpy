/**
 * The engine's first answers, at build time: the same WebAssembly command the page runs (engine/dist/fnp-web.wasm),
 * run here on the request each live figure starts with. The build writes what the figure shows with that answer
 * into the page, unseen, so the figure has that height from the first frame (`mark` in parts.ts); the page asks
 * the engine again and writes its own answer over it.
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Reply } from "./client/engine";
import { run } from "./client/wasi";

const file = join(import.meta.dir, "../engine/dist/fnp-web.wasm");
if (!existsSync(file)) throw Error(`${file} is missing: run \`bun run wasm\` first.`);
const engine = new WebAssembly.Module(readFileSync(file));

/**
 * One request, answered as `call` in client/engine.ts answers it. A run's time differs from run to run and from this
 * machine to the reader's, so `ms` is the given one: about what a reader's browser takes.
 */
export async function answer(op: string, request: Record<string, unknown>, ms: number): Promise<Reply> {
  const r = await run(engine, { stdin: JSON.stringify({ op, ...request }) });
  let reply: Reply;
  try {
    if (r.trapped) throw Error("trapped");
    reply = JSON.parse(new TextDecoder().decode(r.stdout));
  } catch {
    throw Error(`The engine stopped on the first request of a figure (${op}): ${r.stderr.trim() || `code ${r.code}`}`);
  }
  if (typeof reply.ms === "number") reply.kernelMs = reply.ms;
  reply.ms = ms;
  return reply;
}
