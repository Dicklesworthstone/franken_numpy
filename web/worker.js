// Runs before the static assets: one canonical host, and the right type for the engine.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.franken-numpy.com") {
      url.hostname = "franken-numpy.com";
      return Response.redirect(url.href, 308);
    }
    const response = await env.ASSETS.fetch(request);
    // Files under these paths carry a content hash in their names, so a found one never changes;
    // the fonts keep fixed names and are kept for a week. A miss is not cached at all. A 304 gets
    // the same header, since a browser stores the headers of a revalidation over the ones it had.
    const hashed = /^\/(assets|data|wasm)\//.test(url.pathname);
    const found = response.ok || response.status === 304;
    if (found && (hashed || url.pathname.startsWith("/fonts/"))) {
      const kept = new Response(response.body, response);
      kept.headers.set("Cache-Control", hashed ? "public, max-age=31536000, immutable" : "public, max-age=604800");
      // Streaming compilation needs application/wasm.
      if (url.pathname.endsWith(".wasm")) kept.headers.set("Content-Type", "application/wasm");
      return kept;
    }
    return response;
  },
};
