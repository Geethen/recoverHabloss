// The labeller's Apps Script (labeller/apps_script/Code.gs) run in node against an in-memory spreadsheet, so the tests
// exercise the script itself rather than a double of its contract (a Python mock of the old app's sheet passed while
// the real script overwrote every second reading: CLAUDE.md, AL8).
//
// The fake behaves like Sheets where that matters to the script: setValues reads an unprotected string as a number
// or a date (as typed input is), a leading apostrophe keeps it text and is not returned, and a cell over 50,000
// characters refuses the whole write.
//
//   node tests/gas_fake.mjs serve <port> [token]   -> an /exec stand-in over HTTP (CORS open, as /exec is)
import fs from "node:fs";
import http from "node:http";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import path from "node:path";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const CODE = path.join(HERE, "..", "labeller", "apps_script", "Code.gs");

function cell(v) {
  if (typeof v !== "string") return v;
  if (v.length > 50000) throw new Error("Your input contains more than the maximum of 50000 characters in a single cell.");
  if (v.startsWith("'")) return v.slice(1);
  if (/^-?\d+(\.\d+)?$/.test(v)) return Number(v);
  if (/^\d{4}-\d\d-\d\dT\d\d:\d\d/.test(v)) return new Date(Math.floor(Date.parse(v) / 1000) * 1000);   // seconds only
  return v;
}
class Sheet {
  constructor(name) { this.name = name; this.rows = []; }
  getLastRow() { return this.rows.length; }
  getLastColumn() { return Math.max(0, ...this.rows.map((r) => r.length)); }
  setFrozenRows() {}
  appendRow(vals) { this.rows.push(vals.map(cell)); }
  getRange(r, c, nr = 1, nc = 1) {
    const sh = this;
    return {
      getValues() {
        return Array.from({ length: nr }, (_, i) => Array.from({ length: nc }, (_, j) => {
          const v = sh.rows[r - 1 + i]?.[c - 1 + j];
          return v === undefined ? "" : v;
        }));
      },
      setValues(vals) {
        const conv = vals.map((row) => row.map(cell));              // all or nothing, as Sheets
        conv.forEach((row, i) => {
          const at = r - 1 + i;
          while (sh.rows.length <= at) sh.rows.push([]);
          row.forEach((v, j) => { sh.rows[at][c - 1 + j] = v; });
        });
      },
    };
  }
}
export function loadScript(token = "") {
  const sheets = new Map();
  const ss = { getSheetByName: (n) => sheets.get(n) ?? null, insertSheet: (n) => { const s = new Sheet(n); sheets.set(n, s); return s; } };
  const out = (text) => ({ text, mime: null, setMimeType(m) { this.mime = m; return this; }, getContent() { return this.text; } });
  const ctx = {
    SpreadsheetApp: { getActiveSpreadsheet: () => ss, flush() {} },
    ContentService: { createTextOutput: out, MimeType: { JSON: "json", CSV: "csv" } },
    LockService: { getScriptLock: () => ({ waitLock() {}, releaseLock() {} }) },
    JSON, Date, Math, Object, String, Number,
  };
  vm.createContext(ctx);
  const src = fs.readFileSync(CODE, "utf8").replace("var SUBMIT_TOKEN = '';", `var SUBMIT_TOKEN = ${JSON.stringify(token)};`);
  vm.runInContext(src, ctx);
  return {
    sheets,
    get: (params) => JSON.parse(ctx.doGet({ parameter: params }).getContent()),
    getText: (params) => ctx.doGet({ parameter: params }).getContent(),
    post: (body) => JSON.parse(ctx.doPost({ postData: { contents: JSON.stringify(body) } }).getContent()),
  };
}

if (process.argv[2] === "serve") {
  const gas = loadScript(process.argv[4] ?? "");
  const port = Number(process.argv[3]);
  http.createServer((req, res) => {
    const u = new URL(req.url, "http://x");
    res.setHeader("Access-Control-Allow-Origin", "*");
    if (req.method === "OPTIONS") { res.writeHead(405); res.end(); return; }   // /exec answers no preflight either
    let body = "";
    req.on("data", (d) => { body += d; });
    req.on("end", () => {
      try {
        const text = req.method === "POST"
          ? JSON.stringify(gas.post(JSON.parse(body)))
          : gas.getText(Object.fromEntries(u.searchParams));
        res.writeHead(200, { "Content-Type": "application/json" }); res.end(text);
      } catch (e) { res.writeHead(500); res.end(String(e)); }
    });
  }).listen(port, "127.0.0.1", () => console.log(`ready ${port}`));
}
