/**
 * labeller - Google Sheet backend for the labels
 * ==============================================
 * The labeller (labeller/, published at geethen.github.io/recoverHabloss) keeps every label in the browser and sends
 * it here, so a label made on one computer is in the Sheet, and back in the labeller on any other computer the same
 * person opens it on.
 *
 * Deploy (once):
 *   1. Create a NEW Google Sheet (not the old app's: see below), Extensions > Apps Script, replace Code.gs with this
 *      file, set SUBMIT_TOKEN below to any long random string, save.
 *   2. Deploy > New deployment > type Web app, "Execute as: Me", "Who has access: Anyone". Authorise.
 *   3. Put the /exec URL and the same token in labeller/public/labeller-config.js (sheetUrl, submitToken).
 *   Check it:  curl -L '<exec-url>?action=ping'   ->  {"ok":true,"service":"labeller-labels",...}
 *   After editing this script: Deploy > Manage deployments > edit > Version: New version (the /exec URL stays).
 *
 * WHY NOT THE OLD APP'S SHEET. The old app's script (app/apps_script/Code.gs) is the old app's deployment, which
 * must not change; its columns have no polygon geometry or cell mask (it would accept those rows and drop them); and
 * the old /exec also mints the Earth Engine tokens this labeller still uses. Two sheets, two scripts.
 *
 * THIS FILE IS THE SOURCE, NOT THE DEPLOYMENT. SUBMIT_TOKEN is '' here and set in the pasted copy; ask the
 * deployment (`?action=ping` -> token_required) what it runs, not this file.
 *
 * WHAT THIS FILE GETS RIGHT (the old app's three, and two of the labeller's own):
 * 1. CONCURRENT WRITERS: every write takes the script lock (two appends racing on the last row overwrite each other).
 * 2. UPSERT, NOT APPEND, keyed (campaign, batch_id, point_id, expert_id). expert_id is in the key: two people's calls
 *    on the same cell sit side by side, they do not overwrite each other.
 * 3. ACKNOWLEDGE BY ID: the labeller keeps a label "waiting" until it is named in `accepted`.
 * 4. DELETES ARE ROWS. A deleted label is its key with `deleted_at` set (and nothing else): a row removed from the
 *    sheet would come back from every browser that still holds it; a tombstone tells them to drop it.
 * 5. LONG VALUES ARE NOT TRUNCATED. A Sheets cell holds 50,000 characters, and a painted polygon's ring or cell mask
 *    can be longer: Sheets would refuse the WHOLE write, and the label would wait forever. A value over LONG_LIMIT is
 *    stored in the `long` sheet in parts, and its cell holds `@long:<received_at>:<parts>`; `mine` and `export` join
 *    it back. (Older parts of a rewritten value stay behind there, unread.) The parts are written BEFORE the row that
 *    points at them, so a failed write never leaves a row pointing at nothing.
 * 6. NEWEST WINS ON THE SHEET TOO. A row older than the one held for its key (by deleted_at, else labelled_at) is
 *    skipped and still acknowledged: a post delayed on a computer that was offline must not overwrite a later edit
 *    made elsewhere, nor bring a deleted label back. The sender's next pull brings the newer copy home.
 * 7. FLUSHED UNDER THE LOCK. Sheets batches writes; SpreadsheetApp.flush() before the lock is let go, so the next
 *    post reads this one's rows (and does not append over them).
 *
 * The client posts Content-Type: text/plain on purpose: Apps Script does not answer the CORS preflight that
 * application/json triggers. The body is still JSON, read from e.postData.contents.
 */

/** Set in the deployed copy, never here (this repository is public). '' = no token required. */
var SUBMIT_TOKEN = '';

var SHEET_NAME = 'labels', CHECKED_NAME = 'checked', LONG_NAME = 'long', LOG_NAME = 'activity';

// Column order. Appending is safe; reordering is not (rows are addressed by position). The first 35 are the
// labeller's EXPORT_COLS (labeller/src/label/store.ts), in its order, so the sheet reads like an export.
var COLS = ['campaign', 'batch_id', 'point_id', 'lon', 'lat',
            'class_2018', 'class_2024', 'transition', 'is_change', 'flags', 'confidence',
            'change_year', 'notes', 'calibration', 'reference', 'channel', 'rank', 'score',
            'expert_id', 'labeller', 'labelled_at', 'seconds_on_point',
            'uninterpretable_reason', 'imagery_a', 'imagery_b', 'app_version',
            'assigned', 'blind_transition', 'mismatch_reason',
            'epsg', 'cell_x', 'cell_y', 'year_shown', 'cell_mask', 'geometry',
            'received_at', 'deleted_at'];
// "Checked" marks on patches (the strip's Y): one row per (patch, expert_id); clearing a mark sets cleared_at.
var CHECKED_COLS = ['patch', 'block', 'run', 'expert_id', 'labeller', 'checked_at', 'labels_at_check',
                    'cleared_at', 'received_at'];
var LONG_COLS = ['key', 'column', 'revision', 'part', 'text'];
var LONG_LIMIT = 45000;

var COL = {};
for (var _c = 0; _c < COLS.length; _c++) COL[COLS[_c]] = _c;
var CCOL = {};
for (var _d = 0; _d < CHECKED_COLS.length; _d++) CCOL[CHECKED_COLS[_d]] = _d;
var KEY_SEP = '\u0000';

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
function sheet_(name, cols) {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var sh = ss.getSheetByName(name);
  if (!sh) {
    sh = ss.insertSheet(name);
    sh.getRange(1, 1, 1, cols.length).setValues([cols]);
    sh.setFrozenRows(1);
    return sh;
  }
  if (sh.getLastColumn() < cols.length) sh.getRange(1, 1, 1, cols.length).setValues([cols]);
  return sh;
}
function tokenOk_(supplied) { return !SUBMIT_TOKEN || String(supplied || '') === SUBMIT_TOKEN; }

/** The label key: FOUR fields, expert_id included (header, note 2). */
function keyOf_(r) {
  return [r.campaign || '', r.batch_id || '', r.point_id || '', r.expert_id || ''].join(KEY_SEP);
}
/** The same key as text a sheet cell keeps intact (no NUL), for the long sheet. */
function longKeyOf_(r) { return JSON.stringify([r.campaign || '', r.batch_id || '', r.point_id || '', r.expert_id || '']); }
function checkedKeyOf_(r) { return [r.patch || '', r.expert_id || ''].join(KEY_SEP); }

/** A row's time: when it was deleted, else when it was labelled (ms; -Infinity when neither parses). */
function rowTime_(a, b) {
  var t = Date.parse(a instanceof Date ? a.toISOString() : String(a || ''));
  if (isNaN(t)) t = Date.parse(b instanceof Date ? b.toISOString() : String(b || ''));
  return isNaN(t) ? -Infinity : t;
}

/** key -> {row, t}, from the key columns (`cols`: 0-based column indices making the key) and the two time columns
 *  (`timeCols`: [deleted, labelled]). */
function index_(sh, cols, timeCols) {
  var index = {}, last = sh.getLastRow();
  if (last < 2) return index;
  var parts = cols.map(function (c) { return sh.getRange(2, c + 1, last - 1, 1).getValues(); });
  var times = timeCols.map(function (c) { return sh.getRange(2, c + 1, last - 1, 1).getValues(); });
  for (var i = 0; i < last - 1; i++)
    index[parts.map(function (p) { return p[i][0]; }).join(KEY_SEP)] = { row: i + 2, t: rowTime_(times[0][i][0], times[1][i][0]) };
  return index;
}

/** Plan the upsert of `rows` into `sh` by `keyFn`: which rows to write where. A row OLDER than the one the sheet holds
 *  for its key is skipped (and still accepted: the sheet has a newer copy, which the sender's next pull brings back) --
 *  a delayed post from a computer that was offline must not overwrite a later edit, nor bring back a deleted label.
 *  `timeOf(r)` is a row's time; `toVals` turns a row into the sheet's values and is called only for rows written.
 *  Nothing is written here: `write_` does it, so the caller can write what the rows point at first. */
function plan_(sh, keyCols, timeCols, rows, keyFn, timeOf, toVals) {
  var index = index_(sh, keyCols, timeCols);
  var next = sh.getLastRow() + 1, updates = [], appended = [], skipped = 0;
  for (var j = 0; j < rows.length; j++) {
    var key = keyFn(rows[j]), have = index[key], t = timeOf(rows[j]);
    if (have && have.t > t) { skipped++; continue; }
    var vals = toVals(rows[j], j);
    if (have && have.row < next) updates.push([have.row, vals]);
    else if (have) appended[have.row - next] = vals;               // the same key twice in one post: the later wins
    else { index[key] = { row: next + appended.length, t: t }; appended.push(vals); continue; }
    have.t = t;
  }
  return { sh: sh, next: next, updates: updates, appended: appended, skipped: skipped };
}
function write_(plan, width) {
  plan.updates.forEach(function (u) { plan.sh.getRange(u[0], 1, 1, width).setValues([u[1]]); });
  if (plan.appended.length) plan.sh.getRange(plan.next, 1, plan.appended.length, width).setValues(plan.appended);
}

function doPost(e) {
  var lock = LockService.getScriptLock();
  try { lock.waitLock(30000); }
  catch (err) { return json_({ ok: false, error: 'busy - could not acquire the write lock' }); }
  try {
    var body = JSON.parse(e.postData.contents);
    if (!tokenOk_(body.token)) return json_({ ok: false, error: 'bad or missing token' });
    var action = body.action || 'submit';
    var rows = body.rows || [];
    var now = new Date().toISOString();
    if (action === 'checked') {
      if (!rows.length) return json_({ ok: true, accepted: [] });
      var csh = sheet_(CHECKED_NAME, CHECKED_COLS);
      write_(plan_(csh, [CCOL.patch, CCOL.expert_id], [CCOL.cleared_at, CCOL.checked_at], rows, checkedKeyOf_,
        function (r) { return rowTime_(r.cleared_at, r.checked_at); },
        function (r) {
          r.received_at = now;
          return CHECKED_COLS.map(function (c) { var v = r[c]; return v === undefined || v === null ? '' : typeof v === 'string' && v !== '' ? "'" + v : v; });
        }), CHECKED_COLS.length);
      SpreadsheetApp.flush();
      return json_({ ok: true, accepted: rows.map(function (r) { return r.patch; }) });
    }
    if (action !== 'submit') return json_({ ok: false, error: 'unknown action ' + action });
    if (!rows.length) return json_({ ok: true, accepted: [] });
    // a column the client sends and this script does not know would be dropped without a word: refuse instead
    var unknown = [];
    rows.forEach(function (r) { for (var k in r) if (!(k in COL) && k !== 'token' && unknown.indexOf(k) < 0) unknown.push(k); });
    if (unknown.length) return json_({ ok: false, error: 'columns this script does not know (redeploy it): ' + unknown.join(', ') });

    var sh = sheet_(SHEET_NAME, COLS);
    var longRows = [];
    var plan = plan_(sh, [COL.campaign, COL.batch_id, COL.point_id, COL.expert_id], [COL.deleted_at, COL.labelled_at], rows, keyOf_,
      function (r) { return rowTime_(r.deleted_at, r.labelled_at); },
      function (r, j) {
      r.received_at = now;
      var rev = now + '#' + j;                    // one revision per row: the same key twice in a post never shares parts
      if (Object.prototype.toString.call(r.flags) === '[object Array]') r.flags = r.flags.join('|');
      var key = longKeyOf_(r);
      return COLS.map(function (c) {
        var v = r[c];
        if (v === undefined || v === null) return '';
        if (typeof v === 'string' && v.length > LONG_LIMIT) {
          var n = Math.ceil(v.length / LONG_LIMIT);
          for (var p = 0; p < n; p++) longRows.push(["'" + key, "'" + c, "'" + rev, p, "'" + v.slice(p * LONG_LIMIT, (p + 1) * LONG_LIMIT)]);
          return "'@long:" + rev + ':' + n;
        }
        // every string is stored as TEXT (the leading apostrophe): Sheets would otherwise read "2026-12-15T10:00:00Z" as a
        // date, "-5" as a number and "=..." as a formula, and hand back something other than what was sent
        if (typeof v === 'string' && v !== '') return "'" + v;
        return v;
      });
    });
    // the long values first, then the rows that point at them: a row is never left pointing at parts that are not there
    if (longRows.length) {
      var lsh = sheet_(LONG_NAME, LONG_COLS);
      lsh.getRange(lsh.getLastRow() + 1, 1, longRows.length, LONG_COLS.length).setValues(longRows);
      SpreadsheetApp.flush();
    }
    write_(plan, COLS.length);
    // written before the lock is let go: Sheets batches writes, and the next post must read this one's rows
    SpreadsheetApp.flush();
    logActivity_(body, rows.length);
    return json_({ ok: true, accepted: rows.map(function (r) { return r.point_id; }), stored: rows.length });
  } catch (err) {
    return json_({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}

function logActivity_(body, n) {
  try {
    var sh = sheet_(LOG_NAME, ['at', 'expert_id', 'labeller', 'action', 'rows']);
    sh.appendRow([new Date().toISOString(), body.expert_id || '', body.labeller || '', body.action || 'submit', n]);
  } catch (err) { /* the log is a convenience; never fail a write for it */ }
}

/** Every value of `data` (sheet rows) as records, `@long:` cells joined back from the long sheet. */
function records_(data) {
  var longs = null, out = [];
  for (var i = 0; i < data.length; i++) {
    var rec = {};
    for (var c = 0; c < COLS.length; c++) {
      var v = data[i][c];
      if (typeof v === 'string' && v.indexOf('@long:') === 0) {
        if (!longs) longs = longValues_();
        var m = /^@long:(.*):(\d+)$/.exec(v);
        var got = m && longs[[longKeyOf_(rowRec_(data[i])), COLS[c], m[1]].join(KEY_SEP)];
        v = got && got.length === Number(m[2]) && got.every(function (x) { return x !== undefined; }) ? got.join('') : '';
      }
      rec[COLS[c]] = v instanceof Date ? v.toISOString() : v;
    }
    out.push(rec);
  }
  return out;
}
function rowRec_(row) { return { campaign: row[COL.campaign], batch_id: row[COL.batch_id], point_id: row[COL.point_id], expert_id: row[COL.expert_id] }; }
function longValues_() {
  var sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(LONG_NAME), out = {};
  if (!sh || sh.getLastRow() < 2) return out;
  var data = sh.getRange(2, 1, sh.getLastRow() - 1, LONG_COLS.length).getValues();
  for (var i = 0; i < data.length; i++) {
    var rev = data[i][2] instanceof Date ? data[i][2].toISOString() : String(data[i][2]);
    var k = [data[i][0], data[i][1], rev].join(KEY_SEP);
    (out[k] = out[k] || [])[Number(data[i][3])] = String(data[i][4]);
  }
  return out;
}
function all_(name, cols) {
  var sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(name);
  if (!sh || sh.getLastRow() < 2) return [];
  return sh.getRange(2, 1, sh.getLastRow() - 1, cols.length).getValues();
}

function doGet(e) {
  var p = (e && e.parameter) || {};
  var action = p.action || 'ping';
  if (action === 'ping')
    return json_({ ok: true, service: 'labeller-labels', key: ['campaign', 'batch_id', 'point_id', 'expert_id'],
                   token_required: !!SUBMIT_TOKEN, cols: COLS, checked_cols: CHECKED_COLS });
  if (!tokenOk_(p.token)) return json_({ ok: false, error: 'bad or missing token' });

  if (action === 'mine') {
    // one expert's labels and checked marks, tombstones included (the labeller drops what was deleted elsewhere)
    var who = String(p.expert || '');
    if (!who) return json_({ ok: false, error: 'expert is required' });
    var rows = all_(SHEET_NAME, COLS).filter(function (r) { return String(r[COL.expert_id]) === who; });
    var checked = all_(CHECKED_NAME, CHECKED_COLS).filter(function (r) { return String(r[CCOL.expert_id]) === who; })
      .map(function (r) { var o = {}; CHECKED_COLS.forEach(function (c, i) { o[c] = r[i] instanceof Date ? r[i].toISOString() : r[i]; }); return o; });
    return json_({ ok: true, rows: records_(rows), checked: checked });
  }
  if (action === 'export') {
    // every live label of every expert, as CSV (deleted ones left out)
    var recs = records_(all_(SHEET_NAME, COLS)).filter(function (r) { return !r.deleted_at; });
    var csv = [COLS.join(',')].concat(recs.map(function (r) {
      return COLS.map(function (c) {
        var v = r[c] === null || r[c] === undefined ? '' : String(r[c]);
        return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
      }).join(',');
    }));
    return ContentService.createTextOutput(csv.join('\n')).setMimeType(ContentService.MimeType.CSV);
  }
  if (action === 'status') {
    var per = {};
    all_(SHEET_NAME, COLS).forEach(function (r) {
      if (r[COL.deleted_at]) return;
      var w = r[COL.expert_id] || '(none)';
      per[w] = (per[w] || 0) + 1;
    });
    return json_({ ok: true, labels_per_expert: per });
  }
  return json_({ ok: false, error: 'unknown action ' + action });
}
