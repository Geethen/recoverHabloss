// Read-only data middleware for the labeller (dev and preview): the nine-class W1ac25 maps on disk and
// the deployed app's config.js. Plain node, no dependencies, so tests/test_labeller_step2.py can run it
// under a bare http server.
//
//   /maps/index.json          the runs found by GLOB: run, seed block, patch, bounds, epsg, size
//   /maps/<run>/<file>        one map (.tif) or its colour sidecar (.qml), with Range support
//   /app-config.js            app/config.js of the deployed app, read at request time -- the /exec URL and
//                             the submit token live THERE and are never copied into labeller source
//
// WHITELIST, NOT A PATH JOIN. A request names a run and a file; both must equal a name the glob found,
// byte for byte. Nothing the client sends is ever joined onto the data directory, so there is no
// traversal to get wrong (`..`, encoded slashes, backslashes and absolute paths simply match nothing).
import fs from "node:fs";
import path from "node:path";

// The run list and the file pattern live in runs.mjs (no node imports) so the browser's folder picker
// (src/patchmap/local.ts) labels runs exactly as this server does.
import { EXTRA_RUNS, NINE_RE, RUN_RE } from "./runs.mjs";
export { EXTRA_RUNS, NINE_RE, RUN_RE };

/** Every `*_nature4_nine.tif` of every matching run, with the geometry its sidecar json carries. */
export function discoverMaps(inferenceDir) {
  const out = [];
  let runs = [];
  try { runs = fs.readdirSync(inferenceDir); } catch { return out; }
  for (const run of runs.sort()) {
    const m = RUN_RE.exec(run);
    const extra = Object.hasOwn(EXTRA_RUNS, run) ? EXTRA_RUNS[run] : null;
    if (!m && !extra) continue;
    const dir = path.join(inferenceDir, run);
    let files = [];
    try { files = fs.readdirSync(dir); } catch { continue; }
    for (const file of files.sort()) {
      const n = NINE_RE.exec(file);
      if (!n) continue;
      const patch = n[1];
      const qml = file.replace(/\.tif$/, ".qml");
      // step 3: the 9-band posterior x 250 beside the class map, served by the same whitelist (loaded lazily by the client)
      // (shared by the sharpened map: sharpening moves the arg-max only, the posterior is the same)
      const probs = `${patch}_nature4_nine_probs.tif`;
      if (!files.includes(qml)) continue;                      // no legend, no map: codes come from the qml
      let meta = null;
      try { meta = JSON.parse(fs.readFileSync(path.join(dir, `${patch}_nature4.json`), "utf8")); } catch { /* geometry is read from the tif by the client */ }
      const [h, w] = meta?.shape ?? [null, null];
      out.push({
        run, block: (extra ?? `s${m[1]}`) + (n[2] ? " sharp" : ""), patch, file, qml, probs: files.includes(probs) ? probs : null,
        bounds: meta?.bbox ?? null,                            // [west, south, east, north], lon/lat
        epsg: meta?.epsg ?? null,
        size: w != null ? [w, h] : null,                       // [width, height] in 10 m cells
        bytes: (() => { try { return fs.statSync(path.join(dir, file)).size; } catch { return 0; } })(),
      });
    }
  }
  return out;
}

function sendJson(res, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(200, { "content-type": "application/json", "cache-control": "no-store", "cross-origin-resource-policy": "same-origin", "content-length": Buffer.byteLength(body) });
  res.end(body);
}

/** The real path of `file` if (and only if) it lies inside the real `root`: a symlink in the data directory
 *  that points elsewhere is refused, whatever its name says. */
function confined(root, file) {
  try {
    const base = fs.realpathSync(root), real = fs.realpathSync(file);
    return real === base || real.startsWith(base + path.sep) ? real : null;
  } catch { return null; }
}

function fail(res, code, msg) {
  if (!res.headersSent) res.writeHead(code, { "content-type": "text/plain" });
  res.end(msg);
}

/** Serve `file` with RFC 7233 single-range support. A stat or stream error is a 404/500, never a crash. */
function sendFile(req, res, file, type) {
  let st;
  try { st = fs.statSync(file); } catch { fail(res, 404, "not found"); return; }
  const size = st.size;
  const base = { "cross-origin-resource-policy": "same-origin", "content-type": type, "accept-ranges": "bytes", "cache-control": "no-cache" };
  const pipe = (opts) => {
    const rs = fs.createReadStream(file, opts);
    rs.on("error", () => { if (!res.writableEnded) { res.destroy(); } });
    res.on("close", () => rs.destroy());
    rs.pipe(res);
  };
  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(String(range).trim());
    let start = 0, end = size - 1, ok = !!m;
    if (m) {
      if (m[1] === "" && m[2] === "") ok = false;
      else if (m[1] === "") { start = Math.max(0, size - Number(m[2])); }       // suffix: the last N bytes
      else { start = Number(m[1]); if (m[2] !== "") end = Math.min(size - 1, Number(m[2])); }
      if (start > end || start >= size) ok = false;
    }
    if (!ok) { res.writeHead(416, { ...base, "content-range": `bytes */${size}` }); res.end(); return; }
    res.writeHead(206, { ...base, "content-range": `bytes ${start}-${end}/${size}`, "content-length": end - start + 1 });
    if (req.method === "HEAD") { res.end(); return; }
    pipe({ start, end });
    return;
  }
  res.writeHead(200, { ...base, "content-length": size });
  if (req.method === "HEAD") { res.end(); return; }
  pipe({});
}

/** Connect-style middleware. `opts.inferenceDir` and `opts.appConfig` are absolute paths. */
export function mapsMiddleware(opts) {
  return function labellerData(req, res, next) {
    const url = (req.url || "").split("?")[0];
    const mine = url === "/app-config.js" || url.startsWith("/maps/");
    if (!mine) return next();
    // read-only: GET and HEAD answer, everything else is a 405 (the config included)
    if (req.method !== "GET" && req.method !== "HEAD") { res.writeHead(405, { allow: "GET, HEAD" }); res.end(); return; }
    if (url === "/app-config.js") {
      let text;
      try { text = fs.readFileSync(opts.appConfig, "utf8"); }
      catch { fail(res, 404, "no app/config.js"); return; }
      // The file is public by design (CLAUDE.md: every browser that opens the app already has it) but it is
      // not for another origin's page to read through this server.
      res.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store",
        "cross-origin-resource-policy": "same-origin", "content-length": Buffer.byteLength(text) });
      res.end(req.method === "HEAD" ? undefined : text);
      return;
    }
    const maps = discoverMaps(opts.inferenceDir);                 // a fresh glob each time: a new run appears without a restart
    if (url === "/maps/index.json") return sendJson(res, { dir: "data/inference", maps });
    let parts;
    try { parts = url.slice("/maps/".length).split("/").map(decodeURIComponent); } catch { res.writeHead(400); res.end("bad path"); return; }
    if (parts.length !== 2) { res.writeHead(404); res.end("not found"); return; }
    const [run, file] = parts;
    const hit = maps.find((m) => m.run === run && (m.file === file || m.qml === file || (m.probs !== null && m.probs === file)));
    if (!hit) { res.writeHead(404); res.end("not found"); return; }
    const type = file.endsWith(".qml") ? "text/xml; charset=utf-8" : "image/tiff";
    const real = confined(opts.inferenceDir, path.join(opts.inferenceDir, run, file));
    if (!real) { fail(res, 404, "not found"); return; }
    sendFile(req, res, real, type);
  };
}

/** The vite plugin: the same middleware under `vite` and `vite preview`. */
export function labellerData(opts) {
  const mw = mapsMiddleware(opts);
  return {
    name: "labeller-data",
    configureServer(server) { server.middlewares.use(mw); },
    configurePreviewServer(server) { server.middlewares.use(mw); },
  };
}
