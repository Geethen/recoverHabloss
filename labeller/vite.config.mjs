// node_modules lives outside the repo (CIFS has no symlinks): every bare import from our own source
// is resolved from there by one plugin, so a new package needs no change to this file.
// Same approach as errapp/web/vite.config.mjs.
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { labellerData } from "./server/maps.mjs";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const NM = process.env.LABELLER_NODE_MODULES || path.join(os.homedir(), ".cache", "labeller-node", "node_modules");

// The config itself sits outside node_modules, so its own imports are loaded by path.
const react = (await import(pathToFileURL(path.join(NM, "@vitejs", "plugin-react", "dist", "index.js")).href)).default;

const externalNodeModules = {
  name: "labeller-external-node-modules",
  enforce: "pre",
  async resolveId(id, importer, opts) {
    if (!importer || !importer.startsWith(HERE) || importer.includes("/node_modules/")) return null;
    if (id.startsWith(".") || id.startsWith("/") || id.startsWith("\0") || id.startsWith("virtual:") || /^[a-z]+:/.test(id)) return null;
    return this.resolve(id, path.join(NM, ".package-lock.json"), { ...opts, skipSelf: true });
  },
};

// Read-only data for step 2: the W1ac25 nine-class maps (/maps/...) and the deployed app's config.js
// (/app-config.js). Both are paths into the repo, resolved here, and served by server/maps.mjs.
const REPO = path.resolve(HERE, "..");
const data = labellerData({
  inferenceDir: process.env.LABELLER_INFERENCE_DIR || path.join(REPO, "data", "inference"),
  appConfig: process.env.LABELLER_APP_CONFIG || path.join(REPO, "app", "config.js"),
});

// The country-scale Norway mosaic: XYZ tiles from labeller/server/norway_tiles.py (start it beside `npm run dev`).
const NORWAY_TILES = process.env.LABELLER_NORWAY_TILES || "http://127.0.0.1:5181";
const proxy = { "/norway": { target: NORWAY_TILES, changeOrigin: true } };

export default {
  root: HERE,
  // "/" locally; the Pages workflow sets LABELLER_BASE=/recoverHabloss/ (a project site lives under the repo name)
  base: process.env.LABELLER_BASE || "/",
  // LABELLER_VITE_CACHE: a second dev server (the tests start their own) must not share the user's
  // dependency cache, which vite rewrites while it optimises.
  cacheDir: process.env.LABELLER_VITE_CACHE || path.join(os.homedir(), ".cache", "labeller-node", "vite-cache"),
  // geotiff (the nine-class maps) and proj4 (the exact UTM mesh) are CommonJS-flavoured: pre-bundle them
  // from the first start rather than discovering them on the first page load (which throws once).
  optimizeDeps: { include: ["geotiff", "proj4"] },
  plugins: [externalNodeModules, data, react()],
  // the decode worker (src/patchmap/decode.worker.ts) imports geotiff: its bundle needs the same resolver
  worker: { format: "es", plugins: () => [externalNodeModules] },
  server: { host: "127.0.0.1", port: Number(process.env.LABELLER_PORT || 5180), strictPort: true, proxy, fs: { allow: [NM, HERE, path.join(REPO, "errapp")] } },
  preview: { host: "127.0.0.1", port: Number(process.env.LABELLER_PORT || 5180), strictPort: true, proxy },
  build: { chunkSizeWarningLimit: 6000 },
};
