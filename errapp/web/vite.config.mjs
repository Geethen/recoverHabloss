// node_modules lives outside the repo (CIFS has no symlinks): every bare import from our own source
// is resolved from there by one plugin, so a new package needs no change to this file.
import os from "node:os";
import path from "node:path";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const NM = process.env.ERRAPP_NODE_MODULES || path.join(os.homedir(), ".cache", "errapp-node", "node_modules");
const API = process.env.ERRAPP_API || "http://127.0.0.1:" + (process.env.ERRAPP_PORT || "8765");
const proxy = { "/api": { target: API, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") } };

const externalNodeModules = {
  name: "errapp-external-node-modules",
  enforce: "pre",
  async resolveId(id, importer, opts) {
    if (!importer || !importer.startsWith(HERE) || importer.includes("/node_modules/")) return null;
    if (id.startsWith(".") || id.startsWith("/") || id.startsWith("\0") || id.startsWith("virtual:") || /^[a-z]+:/.test(id)) return null;
    return this.resolve(id, path.join(NM, ".package-lock.json"), { ...opts, skipSelf: true });
  },
};

export default {
  root: HERE,
  cacheDir: path.join(os.homedir(), ".cache", "errapp-node", "vite-cache"),
  esbuild: { jsx: "automatic" },
  plugins: [externalNodeModules],
  server: { port: Number(process.env.ERRAPP_WEB_PORT || 5173), proxy, fs: { allow: [NM, HERE] } },
  preview: { port: Number(process.env.ERRAPP_WEB_PORT || 4173), proxy },
  build: { chunkSizeWarningLimit: 3000 },
};
