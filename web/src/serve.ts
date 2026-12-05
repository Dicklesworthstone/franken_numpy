/** Serves out/ the way the Worker does: index.html for directories, 404.html for anything missing, wasm typed. */
import { existsSync, statSync } from "node:fs";
import { join, resolve } from "node:path";

const out = resolve(import.meta.dir, "..", process.env.OUT_DIR ?? "out");
const port = Number(process.env.PORT ?? 4321);
Bun.serve({
  port,
  fetch(request) {
    const url = new URL(request.url);
    let path = join(out, decodeURIComponent(url.pathname));
    if (existsSync(path) && statSync(path).isDirectory()) path = join(path, "index.html");
    if (!existsSync(path)) return new Response(Bun.file(join(out, "404.html")), { status: 404, headers: { "Content-Type": "text/html" } });
    const headers: Record<string, string> = { "Cache-Control": "no-store" };
    if (path.endsWith(".wasm")) headers["Content-Type"] = "application/wasm";
    return new Response(Bun.file(path), { headers });
  },
});
console.log(`Serving ${out} at http://localhost:${port}/`);
