/**
 * The browser's lane of the sorting race (src/figures/race.ts): standard normals drawn here, held
 * in the dtype's typed array, and the browser's own sort of them timed alone. It runs in a worker
 * of its own (src/client/browser-sort-worker.ts), or on the page where there is none.
 */

/** One lane to run: the typed array's dtype and how many values it holds. */
export interface Lane {
  dtype: string;
  n: number;
}

/** Standard normals for the browser's lane, by Box–Muller, as the engine's lane draws them. */
export function normals(n: number) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = 1 - Math.random();
    const v = Math.random();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

/**
 * Milliseconds `Float64Array.prototype.sort` (or `Float16Array.prototype.sort`) takes on the lane's
 * values, the sort alone; null where this thread has no Float16Array for a float16 lane.
 */
export function sortTime({ dtype, n }: Lane): number | null {
  const F16 = (globalThis as any).Float16Array;
  if (dtype === "float16" && typeof F16 !== "function") return null;
  const data = normals(n);
  const arr = dtype === "float16" ? new F16(data) : data;
  const t = performance.now();
  arr.sort();
  return performance.now() - t;
}
