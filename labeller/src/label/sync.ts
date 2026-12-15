// The labels in a Google Sheet (labeller/apps_script/Code.gs), as the old app keeps its own: every label saved here is
// sent there, and a labeller opening the app on another computer gets their labels back.
//
// The browser stays the first copy (localStorage, store.ts): saving never waits on the network, and a label is
// "waiting" until the sheet names it in `accepted` -- then it is "sent". What was sent is remembered per expert as a
// signature of the record, so an edit is sent again, and a label deleted here is sent as a tombstone (its key and
// `deleted_at`) for the other computers to drop. The same for the patches' "checked" marks (cleared = `cleared_at`).
//
// Pulling (`pull`, on start and on switching expert) asks for this expert's rows and merges them newest-wins, as an
// imported CSV is merged: a remote tombstone newer than the local label deletes it.
//
// Configured by labeller-config.js (public/, served beside the page): `sheetUrl` (the /exec URL) and `submitToken`.
// Neither is a secret: every browser that opens the app downloads them (CLAUDE.md, "the split is what a browser can
// see"). With no sheetUrl the labeller works as before: the browser and the CSV export.
import type { CheckedPatch, LabelRecord } from "./store.js";
import { EXPORT_COLS, recordFromExport, slugExpert } from "./store.js";

/** `hosts`: the page hosts the sheet is for (the published site). On any other host -- a dev server, the tests' own
 *  servers -- the sheet is off, so test and development labels never reach the campaign's sheet. Absent = every host. */
type Cfg = { sheetUrl?: string; submitToken?: string; hosts?: string[] };
let cfg: Cfg | null = null;
const forHere = (c: Cfg | undefined): Cfg =>
  !c ? {} : c.hosts && !c.hosts.includes(location.hostname) ? { ...c, sheetUrl: "" } : c;
/** labeller-config.js, once (a missing file is "no sheet"). */
export function loadSheetConfig(): Promise<Cfg> {
  if (cfg) return Promise.resolve(cfg);
  const have = (globalThis as { LABELLER_CONFIG?: Cfg }).LABELLER_CONFIG;
  if (have) return Promise.resolve((cfg = forHere(have)));
  return new Promise((ok) => {
    const el = document.createElement("script");
    el.src = `${import.meta.env.BASE_URL}labeller-config.js`;
    el.onload = () => ok((cfg = forHere((globalThis as { LABELLER_CONFIG?: Cfg }).LABELLER_CONFIG)));
    el.onerror = () => ok((cfg = {}));
    document.head.appendChild(el);
  });
}

export type SyncStatus = { state: "off" | "sent" | "waiting" | "sending" | "error"; waiting: number; message: string };
let status: SyncStatus = { state: "off", waiting: 0, message: "" };
const listeners = new Set<(s: SyncStatus) => void>();
export function onSyncStatus(f: (s: SyncStatus) => void): () => void { listeners.add(f); f(status); return () => listeners.delete(f); }
function setStatus(s: SyncStatus): void { status = s; for (const f of listeners) f(s); }

// ---- what was sent, per expert ----------------------------------------------------------------------------------
type Sent = { labels: Record<string, { s: string; c: string; b: string }>; checked: Record<string, string> };
const lsSentKey = (expertId: string) => `labeller:sheet-sent:v1:${expertId}`;
function loadSent(expertId: string): Sent {
  try { return { labels: {}, checked: {}, ...JSON.parse(localStorage.getItem(lsSentKey(expertId)) ?? "{}") }; }
  catch { return { labels: {}, checked: {} }; }
}
function saveSent(expertId: string, s: Sent): void {
  try { localStorage.setItem(lsSentKey(expertId), JSON.stringify(s)); } catch { /* resent next time: harmless */ }
}
/** A record's signature: any change to what would be sent changes it. */
function sig(o: object): string {
  const t = JSON.stringify(o);
  let h = 0x811c9dc5;
  for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return `${t.length}:${h.toString(16)}`;
}
const TOMBSTONE = "deleted";

function labelRow(r: LabelRecord): Record<string, unknown> {
  const o: Record<string, unknown> = {};
  for (const c of EXPORT_COLS) {
    const v = (r as unknown as Record<string, unknown>)[c];
    o[c] = Array.isArray(v) ? v.join("|") : v ?? "";
  }
  return o;
}

// ---- the current expert's state ----------------------------------------------------------------------------------
let expertName = "";
let labelsNow: Record<string, LabelRecord> = {};
let checkedNow: Record<string, CheckedPatch> = {};
let timer: ReturnType<typeof setTimeout> | null = null;
let inFlight = false, failures = 0;

type Pending = { labels: { id: string; row: Record<string, unknown>; s: string; c: string; b: string }[]; checked: { patch: string; row: Record<string, unknown>; s: string }[] };
function pending(): Pending {
  const sent = loadSent(slugExpert(expertName));
  const out: Pending = { labels: [], checked: [] };
  for (const [id, r] of Object.entries(labelsNow)) {
    const s = sig(labelRow(r));
    if (sent.labels[id]?.s !== s) out.labels.push({ id, row: labelRow(r), s, c: r.campaign, b: r.batch_id });
  }
  for (const [id, was] of Object.entries(sent.labels)) {
    if (labelsNow[id] || was.s === TOMBSTONE) continue;
    out.labels.push({ id, s: TOMBSTONE, c: was.c, b: was.b, row: {
      campaign: was.c, batch_id: was.b, point_id: id, expert_id: slugExpert(expertName), labeller: expertName.trim(),
      deleted_at: new Date().toISOString() } });
  }
  for (const [patch, m] of Object.entries(checkedNow)) {
    const row = { ...m, cleared_at: "" };
    const s = sig(row);
    if (sent.checked[patch] !== s) out.checked.push({ patch, row, s });
  }
  for (const [patch, was] of Object.entries(sent.checked)) {
    if (checkedNow[patch] || was === TOMBSTONE) continue;
    out.checked.push({ patch, s: TOMBSTONE, row: { patch, expert_id: slugExpert(expertName), labeller: expertName.trim(),
      cleared_at: new Date().toISOString() } });
  }
  return out;
}
function count(p: Pending): number { return p.labels.length + p.checked.length; }

/** The labels and checked marks as they are now (App calls this on every change): sends what changed, soon. */
export function noteLocal(expert: string, labels: Record<string, LabelRecord>, checked: Record<string, CheckedPatch>): void {
  expertName = expert; labelsNow = labels; checkedNow = checked;
  if (!cfg?.sheetUrl || !expert.trim()) { setStatus({ state: "off", waiting: 0, message: cfg?.sheetUrl ? "no labeller name" : "" }); return; }
  const n = count(pending());
  if (!inFlight) setStatus(n ? { state: status.state === "error" ? "error" : "waiting", waiting: n, message: status.state === "error" ? status.message : "" }
    : { state: "sent", waiting: 0, message: "" });
  schedule(n ? 1500 : null);
}
function schedule(ms: number | null): void {
  if (timer) { clearTimeout(timer); timer = null; }
  if (ms !== null) timer = setTimeout(() => void flush(), ms);
}

const MAX_ROWS = 200, MAX_BYTES = 1_500_000;
async function post(body: object): Promise<{ ok: boolean; accepted?: string[]; error?: string }> {
  const r = await fetch(cfg!.sheetUrl!, { method: "POST", headers: { "Content-Type": "text/plain;charset=utf-8" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
/** Send everything waiting, in posts of at most MAX_ROWS rows / MAX_BYTES. Retried with backoff while anything waits. */
export async function flush(): Promise<void> {
  if (inFlight || !cfg?.sheetUrl || !expertName.trim()) return;
  const who = expertName, id = slugExpert(who);
  const p = pending();
  if (!count(p)) { setStatus({ state: "sent", waiting: 0, message: "" }); return; }
  inFlight = true;
  setStatus({ state: "sending", waiting: count(p), message: "" });
  try {
    const base = { token: cfg.submitToken ?? "", expert_id: id, labeller: who.trim() };
    for (let i = 0; i < p.labels.length;) {
      const part: typeof p.labels = [];
      let bytes = 0;
      while (i < p.labels.length && part.length < MAX_ROWS && (part.length === 0 || bytes < MAX_BYTES)) {
        bytes += JSON.stringify(p.labels[i]!.row).length; part.push(p.labels[i++]!);
      }
      const res = await post({ ...base, action: "submit", rows: part.map((x) => x.row) });
      if (!res.ok) throw new SheetError(res.error ?? "the sheet refused the labels");
      const acc = new Set(res.accepted ?? []);
      const sent = loadSent(id);
      for (const x of part) if (acc.has(x.id)) sent.labels[x.id] = { s: x.s, c: x.c, b: x.b };
      saveSent(id, sent);
    }
    if (p.checked.length) {
      const res = await post({ ...base, action: "checked", rows: p.checked.map((x) => x.row) });
      if (!res.ok) throw new SheetError(res.error ?? "the sheet refused the checked marks");
      const acc = new Set(res.accepted ?? []);
      const sent = loadSent(id);
      for (const x of p.checked) if (acc.has(x.patch)) sent.checked[x.patch] = x.s;
      saveSent(id, sent);
    }
    failures = 0;
    inFlight = false;
    // an edit made while this was in flight has a new signature, so it is still pending: go round again
    const left = expertName === who ? count(pending()) : 0;
    setStatus(left ? { state: "waiting", waiting: left, message: "" } : { state: "sent", waiting: 0, message: "" });
    schedule(left ? 500 : null);
  } catch (e) {
    inFlight = false;
    failures++;
    const left = expertName === who ? count(pending()) : 0;
    setStatus({ state: "error", waiting: left, message: e instanceof SheetError ? e.message : "not reachable (offline?)" });
    schedule(Math.min(60_000, 5_000 * 2 ** (failures - 1)));
  }
}
class SheetError extends Error {}

/** This expert's labels and checked marks from the sheet, merged into the local ones (`current()`, read when the answer
 *  arrives) newest-wins. Returns the merged
 *  sets (to store and show), or null when there is no sheet or it did not answer. */
export async function pull(expert: string, current: () => { labels: Record<string, LabelRecord>; checked: Record<string, CheckedPatch> }):
  Promise<{ labels: Record<string, LabelRecord>; checked: Record<string, CheckedPatch>; got: number } | null> {
  await loadSheetConfig();
  if (!cfg?.sheetUrl || !expert.trim()) return null;
  const id = slugExpert(expert);
  const u = new URL(cfg.sheetUrl);
  u.searchParams.set("action", "mine"); u.searchParams.set("expert", id);
  if (cfg.submitToken) u.searchParams.set("token", cfg.submitToken);
  let res: { ok: boolean; rows?: Record<string, unknown>[]; checked?: Record<string, unknown>[]; error?: string };
  try { res = await (await fetch(u)).json(); } catch { setStatus({ state: "error", waiting: status.waiting, message: "not reachable (offline?)" }); return null; }
  if (!res.ok) { setStatus({ state: "error", waiting: status.waiting, message: res.error ?? "the sheet refused" }); return null; }
  const str = (o: Record<string, unknown>) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, v == null ? "" : String(v)]));
  const time = (s: string | undefined) => { const t = Date.parse(s ?? ""); return Number.isNaN(t) ? -Infinity : t; };
  // merged into the labels as they are NOW, not when the request left (a label saved meanwhile is kept)
  const { labels, checked } = current();
  const nextL = { ...labels }, nextC = { ...checked }, sent = loadSent(id);
  let got = 0;
  for (const raw of res.rows ?? []) {
    const r = str(raw);
    const have = nextL[r.point_id!];
    if (r.deleted_at) {
      if (have && time(r.deleted_at) > time(have.labelled_at)) { delete nextL[r.point_id!]; got++; }
      if (!nextL[r.point_id!]) sent.labels[r.point_id!] = { s: TOMBSTONE, c: r.campaign!, b: r.batch_id! };
      continue;
    }
    const rec = recordFromExport(r);
    if (!rec) continue;
    if (!have || time(rec.labelled_at) > time(have.labelled_at)) { nextL[rec.point_id] = rec; got++; }
    // what the sheet holds is what was sent: the label is "sent" if the local copy is this one
    if (sig(labelRow(nextL[rec.point_id]!)) === sig(labelRow(rec))) sent.labels[rec.point_id] = { s: sig(labelRow(rec)), c: rec.campaign, b: rec.batch_id };
  }
  for (const raw of res.checked ?? []) {
    const r = str(raw);
    const have = nextC[r.patch!];
    if (r.cleared_at) {
      if (have && time(r.cleared_at) > time(have.checked_at)) { delete nextC[r.patch!]; got++; }
      if (!nextC[r.patch!]) sent.checked[r.patch!] = TOMBSTONE;
      continue;
    }
    const m: CheckedPatch = { patch: r.patch!, block: r.block ?? "", run: r.run ?? "", expert_id: r.expert_id ?? id,
      labeller: r.labeller ?? "", checked_at: r.checked_at ?? "", labels_at_check: Number(r.labels_at_check || 0) };
    if (!have || time(m.checked_at) > time(have.checked_at)) { nextC[m.patch] = m; got++; }
    if (sig({ ...nextC[m.patch]!, cleared_at: "" }) === sig({ ...m, cleared_at: "" })) sent.checked[m.patch] = sig({ ...m, cleared_at: "" });
  }
  saveSent(id, sent);
  return { labels: nextL, checked: nextC, got };
}

if (typeof window !== "undefined") {
  window.addEventListener("online", () => void flush());
  // leaving the page: one last try (a label saved a second ago is otherwise sent on the next visit)
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") void flush(); });
}
