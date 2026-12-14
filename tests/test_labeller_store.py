"""labeller/src/label/store.ts in node (bundled with esbuild): the pieces that are pure logic.

CSV quoting round trip (a bare \\r is quoted; app/js/app.js's toCSV does not quote it, which loses
it on re-import -- noted in labeller/README.md), slugExpert (a port of app.js's, exact),
mergeImport (dates compared as dates, not strings) and the per-expert storage key.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
STORE_TS = ROOT / "labeller" / "src" / "label" / "store.ts"
NODE = shutil.which("node")
NM = Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache" / "labeller-node" / "node_modules")
ESBUILD = NM / "esbuild" / "bin" / "esbuild"

pytestmark = pytest.mark.skipif(not (NODE and ESBUILD.exists()), reason="node/esbuild missing (labeller/setup.sh)")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("storets") / "store.cjs"
    run = subprocess.run([str(ESBUILD), str(STORE_TS), "--bundle", "--format=cjs", "--platform=node",
                          f"--outfile={out}", "--log-level=error"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[:2000]
    return out


def js(bundle: Path, expr: str, arg=None):
    script = (f"const S = require({json.dumps(str(bundle))}); const a = JSON.parse(process.argv[1]);"
              f"console.log(JSON.stringify({expr}));")
    run = subprocess.run([NODE, "-e", script, json.dumps(arg)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[:2000]
    return json.loads(run.stdout)


def test_csv_round_trip_keeps_cr_lf_quotes_and_commas(bundle):
    notes = ['a,b', 'say "hi"', 'line1\nline2', 'old\rmac', 'crlf\r\nend', ' plain']
    out = js(bundle, "(() => { const recs = a.map((n, i) => ({point_id: '32632_1_' + i, labelled_at: 'x', notes: n}));"
                     " const text = S.toCSV(recs, ['point_id', 'labelled_at', 'notes']);"
                     " return {text, back: S.parseCSV(text).map(r => r.notes)}; })()", notes)
    assert '"old\rmac"' in out["text"]          # quoted, so it survives
    assert out["back"] == [n.strip() for n in notes]


def test_slug_is_the_deployed_one(bundle):
    got = js(bundle, "a.map(S.slugExpert)", ["Øyvind", "  Dina  ", "", "Ann", "ann ", "Åse Ærø", "?!"])
    assert got == ["x-oyvind", "x-dina", "x-anon", "x-ann", "x-ann", "x-ase-aero", "x-anon"]


def test_merge_compares_dates_not_strings(bundle):
    mk = lambda pid, at, **kw: dict(point_id=pid, labelled_at=at, lon=10.0, lat=60.0, epsg=32632,
                                    cell_x=1, cell_y=2, **kw)
    existing = {"a": mk("a", "2026-11-25T15:40:00.123Z"), "b": mk("b", "2026-01-01T00:00:00Z")}
    rows = [
        mk("a", "2026-11-25T15:40:00Z"),             # 123 ms OLDER as a date; a string compare says newer ('Z' > '.')
        mk("b", "2026-01-01T01:00:00+01:00"),        # the same instant, other offset: a tie goes to the import
        mk("c", "2026-02-02T00:00:00Z"),             # new cell
        dict(mk("d", "2026-02-02T00:00:00Z"), lon=None),   # non-finite
        None,                                        # not a label row
    ]
    r = js(bundle, "(() => { const m = S.mergeImport(a.existing, a.rows.map(x => x && Object.assign({}, x, "
                   "{lon: x.lon === null ? NaN : x.lon})));"
                   " return {added: m.added, replaced: m.replaced, older: m.older, rejected: m.rejected, ids: Object.keys(m.next)}; })()",
           {"existing": existing, "rows": rows})
    assert (r["added"], r["replaced"], r["older"], r["rejected"]) == (1, 1, 1, 2)
    assert sorted(r["ids"]) == ["a", "b", "c"]
