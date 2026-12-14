"""Build the Nature Direction Ledger as one self-contained HTML fragment.

Reads data/analysis_results/nature4_lab/{paired_s15,paired,paired_ens_s15}.csv
and experiments.json. The output has no doctype/html/head/body: it is wrapped
at publish time. Run with the geo pixi python (pandas).
"""
import argparse
import html
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/analysis_results/nature4_lab"
DEFAULT_OUT = ("/tmp/claude-210017880/-data-P-Prosjekter2-155069-habloss-Geethen-"
               "recoverHabloss/eb74a220-a58a-4b98-81bb-b4aee5f7c455/scratchpad/nature4_report.html")
CLASSES = [("loss", "Nature lost"), ("gain", "Nature gained"),
           ("stable", "Stable Nature"), ("other", "No Nature")]
VERDICTS = {"win": "Win", "partial": "Partial", "flat": "Flat",
            "negative": "Negative", "floor": "Floor"}
THRESH = 0.005
NSER = 6  # series colour tokens


def e(x):
    return html.escape(str(x), quote=True)


def num(v, nd=3):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def sgn(v):
    return "" if pd.isna(v) else f"{v:+.3f}"


def cls_for(v):
    if pd.isna(v):
        return ""
    return "pos" if v > THRESH else "neg" if v < -THRESH else "neu"


def dcell(row, m, counts=False):
    v = row.get(f"d_{m}")
    if v is None or pd.isna(v):
        return '<td class="n neu">&ndash;</td>'
    t = sgn(v)
    if counts:
        t += f' <span class="ud">({int(row[f"up_{m}"])}/{int(row[f"dn_{m}"])})</span>'
    return f'<td class="n {cls_for(v)}">{t}</td>'


def table(headers, rows_html, cls=""):
    th = "".join(f"<th>{h}</th>" for h in headers)
    return (f'<div class="scroll"><table class="{cls}"><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table></div>')


def lookup(df, arm, read):
    r = df[(df.arm == arm) & (df.read == read)]
    return None if r.empty else r.iloc[0]


def compact_rows(df, pairs):
    out = []
    for arm, read in pairs:
        r = lookup(df, arm, read)
        label = f'<td class="arm">{e(arm)} <span class="rd">{e(read)}</span></td>'
        if r is None:
            out.append(f'{label}<td colspan="6" class="neu">not in table</td>')
            continue
        out.append("<tr>" + label + dcell(r, "macro_f1", True) + dcell(r, "f1_loss")
                   + dcell(r, "f1_gain") + dcell(r, "f1_stable") + dcell(r, "f1_other")
                   + dcell(r, "acc") + "</tr>")
    return out


COMPACT_H = ["arm / read", "&Delta; macro-F1 (up/dn)", "&Delta;F1 loss", "&Delta;F1 gain",
             "&Delta;F1 stable", "&Delta;F1 other", "&Delta; acc"]


def compact_table(df, pairs):
    rows = [r if r.startswith("<tr") else "<tr>" + r + "</tr>" for r in compact_rows(df, pairs)]
    return table(COMPACT_H, rows)


def cmp_lookup(cmp, tag, combo, read="argmax"):
    """Last matching row of cmp_log.csv (append-only, so the newest)."""
    if cmp is None:
        return None
    r = cmp[(cmp.tag == tag) & (cmp.combo == combo) & (cmp.read == read)]
    return None if r.empty else r.iloc[-1]


def ccell(row, col, up=None, dn=None):
    v = row.get(col)
    if v is None or pd.isna(v):
        return '<td class="n neu">&ndash;</td>'
    t = sgn(v)
    if up and row.get(up) is not None and not pd.isna(row.get(up)):
        t += f' <span class="ud">({int(row[up])}/{int(row[dn])})</span>'
    return f'<td class="n {cls_for(v)}">{t}</td>'


def is_cmp_arm(a):
    return isinstance(a, dict)


CMP_H = ["combo", "seeds", "macro-F1", "&Delta; macro vs base (up/dn)",
         "&Delta; macro vs ref (up/dn)", "ref", "&Delta;F1 loss", "&Delta;F1 gain",
         "&Delta;F1 stable", "&Delta;F1 other"]


def cmp_table(cmp, arms):
    rows = []
    for a in arms:
        tag, combo, read = a.get("tag", ""), a.get("combo", ""), a.get("read", "argmax")
        label = (f'<td class="arm">{e(combo)} <span class="rd">{e(tag)}</span></td>')
        r = cmp_lookup(cmp, tag, combo, read)
        if r is None:
            rows.append(f'<tr>{label}<td colspan="9" class="neu">not in cmp_log</td></tr>')
            continue
        rows.append(
            "<tr>" + label + f'<td class="n">{int(r["n"])}</td><td class="n">{num(r["macro_f1"])}</td>'
            + ccell(r, "dbase_macro_f1", "upbase_macro_f1", "dnbase_macro_f1")
            + ccell(r, "dref_macro_f1", "upref_macro_f1", "dnref_macro_f1")
            + f'<td class="rd">{e(r["ref"])}</td>'
            + "".join(ccell(r, f"dbase_f1_{k}") for k, _ in CLASSES) + "</tr>")
    return table(CMP_H, rows)


def best_section(cmp, best):
    if not best:
        return ""
    h = (["label", "seeds", "macro-F1"] + [f"F1 {k}" for k, _ in CLASSES]
         + [f"rec {k}" for k, _ in CLASSES] + [f"prec {k}" for k, _ in CLASSES]
         + ["&Delta; macro vs base (up/dn)"])
    rows = []
    for b in best:
        r = cmp_lookup(cmp, b.get("tag", ""), b.get("combo", ""), b.get("read", "argmax"))
        lab = f'<td class="arm">{e(b.get("label", b.get("combo", "")))}</td>'
        if r is None:
            rows.append(f'<tr>{lab}<td colspan="{len(h)-1}" class="neu">not in cmp_log</td></tr>')
            continue
        c = [lab, f'<td class="n">{int(r["n"])}</td>', f'<td class="n">{num(r["macro_f1"])}</td>']
        for p in ("f1", "rec", "prec"):
            c += [f'<td class="n">{num(r[f"{p}_{k}"])}</td>' for k, _ in CLASSES]
        c.append(ccell(r, "dbase_macro_f1", "upbase_macro_f1", "dnbase_macro_f1"))
        rows.append("<tr>" + "".join(c) + "</tr>")
    return f'<section><h2>Best so far</h2>{table(h, rows, "wide")}</section>'


def ceiling_box(c):
    if not c:
        return ""
    rows = "".join(f'<tr><td class="arm">{e(l)}</td><td class="n">{e(v)}</td></tr>'
                   for l, v in c.get("rows", []))
    tb = table(["", ""], [rows]).replace("<thead><tr><th></th><th></th></tr></thead>", "") if rows else ""
    return (f'<aside class="callout"><h3>{e(c.get("title", "Ceiling"))}</h3>'
            f'<p>{e(c.get("text", ""))}</p>{tb}</aside>')


def baseline_card(df):
    b = lookup(df, "base", "argmax")
    if b is None:
        return '<section class="card"><h2>Baseline</h2><p class="muted">base / argmax row not found.</p></section>'
    rows = []
    for k, name in CLASSES:
        rows.append(f'<tr><td class="arm">{name}</td><td class="n">{num(b[f"rec_{k}"])}</td>'
                    f'<td class="n">{num(b[f"prec_{k}"])}</td><td class="n">{num(b[f"f1_{k}"])}</td></tr>')
    return ('<section class="card"><h2>Baseline: base / argmax</h2>'
            + table(["class", "recall", "precision", "F1"], rows)
            + f'<p class="stats"><span>macro-F1 <b class="n">{num(b["macro_f1"])}</b></span>'
              f'<span>accuracy <b class="n">{num(b["acc"])}</b></span>'
              f'<span>seeds <b class="n">{int(b["n_seeds"])}</b></span></p></section>')


def chart(df, exps):
    sel = []
    for x in exps:
        if x.get("verdict") in ("win", "partial"):
            for arm, read in [a for a in x.get("arms", []) if not is_cmp_arm(a)]:
                if (arm, read) not in sel and lookup(df, arm, read) is not None:
                    sel.append((arm, read))
    if not sel:
        return ""
    vals = [[float(lookup(df, a, r)[f"d_f1_{k}"]) for k, _ in CLASSES] for a, r in sel]
    vmax = max(max(abs(v) for v in row) for row in vals) or 0.01
    vmax = max(vmax, 0.01)
    W, H, ml, mr, mt, mb = 640, 280, 46, 10, 14, 42
    ph = H - mt - mb
    y0 = mt + ph / 2
    sc = (ph / 2) / vmax
    gw = (W - ml - mr) / 4
    n = len(sel)
    bw = min(26, (gw * 0.8) / n)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Delta F1 per class for winning and partial arms" class="chart">']
    for t in (-vmax, -vmax / 2, 0, vmax / 2, vmax):
        y = y0 - t * sc
        s.append(f'<line x1="{ml}" x2="{W-mr}" y1="{y:.1f}" y2="{y:.1f}" class="{"zero" if t == 0 else "grid"}"/>'
                 f'<text x="{ml-6}" y="{y+4:.1f}" text-anchor="end" class="ax">{t:+.3f}</text>')
    for gi, (k, name) in enumerate(CLASSES):
        gx = ml + gi * gw + (gw - bw * n) / 2
        for si, row in enumerate(vals):
            v = row[gi]
            h = abs(v) * sc
            y = y0 - h if v >= 0 else y0
            s.append(f'<rect x="{gx+si*bw:.1f}" y="{y:.1f}" width="{bw-2:.1f}" height="{max(h,0.5):.1f}" '
                     f'class="s{si % NSER}"><title>{e(sel[si][0])} / {e(sel[si][1])}, {name}: {v:+.3f}</title></rect>')
        s.append(f'<text x="{ml+gi*gw+gw/2:.1f}" y="{H-mb+18}" text-anchor="middle" class="ax">{name}</text>')
    s.append("</svg>")
    leg = "".join(f'<span><i class="sw s{i % NSER}"></i>{e(a)} / {e(r)}</span>' for i, (a, r) in enumerate(sel))
    return ('<h3>&Delta; F1 per class, win and partial arms</h3>'
            f'<div class="scroll">{"".join(s)}</div><div class="legend">{leg}</div>')


def exp_blocks(df, cmp, exps):
    blocks = []
    for x in exps:
        v = x.get("verdict", "flat")
        arms = x.get("arms", [])
        old = [tuple(p) for p in arms if not is_cmp_arm(p)]
        new = [p for p in arms if is_cmp_arm(p)]
        tabs = (compact_table(df, old) if old else "") + (cmp_table(cmp, new) if new else "")
        blocks.append(
            f'<article class="exp"><header><span class="eid">{e(x.get("id",""))}</span>'
            f'<h3>{e(x.get("title",""))}</h3>'
            f'<span class="pill v-{e(v) if v in VERDICTS else "flat"}">{e(VERDICTS.get(v, v))}</span></header>'
            f'<p><b>Hypothesis.</b> {e(x.get("hypothesis",""))}</p>'
            f'<p class="note">{e(x.get("note",""))}</p>' + tabs + "</article>")
    return "".join(blocks)


def rounds_sections(df, cmp, rounds):
    out = []
    for r in rounds or []:
        out.append(f'<section><h2>{e(r.get("id",""))} &middot; {e(r.get("title",""))}</h2>'
                   f'<p class="lede">{e(r.get("intro",""))}</p>'
                   f'{exp_blocks(df, cmp, r.get("experiments", []))}</section>')
    return "".join(out)


def experiments_section(df, data, cmp=None):
    if not data or not data.get("experiments"):
        return ('<section><h2>Round 1</h2><p class="muted">No experiments.json yet. '
                'Write <code>data/analysis_results/nature4_lab/experiments.json</code> '
                'to list experiments here.</p></section>')
    return (f'<section><h2>Round 1</h2>{exp_blocks(df, cmp, data["experiments"])}'
            f'{chart(df, data["experiments"])}</section>')


def leaderboard(df):
    b = lookup(df, "base", "argmax")
    cols = []
    for k, name in CLASSES:
        top = df.sort_values(f"f1_{k}", ascending=False).head(8)
        rows = []
        for _, r in top.iterrows():
            rows.append(f'<tr><td class="arm">{e(r.arm)} <span class="rd">{e(r.read)}</span></td>'
                        f'<td class="n">{num(r[f"f1_{k}"])}</td><td class="n">{num(r[f"rec_{k}"])}</td>'
                        f'<td class="n">{num(r[f"prec_{k}"])}</td>'
                        + dcell(r, f"f1_{k}") + "</tr>")
        cols.append(f'<div><h3>{name}</h3>' + table(["arm / read", "F1", "recall", "precision", "&Delta;F1"], rows) + "</div>")
    return f'<section><h2>Per-class leaderboard</h2><div class="grid2">{"".join(cols)}</div></section>'


def full_table(df):
    d = df.sort_values("macro_f1", ascending=False)
    h = (["arm", "read", "seeds", "macro-F1", "&Delta; macro-F1 (up/dn)"]
         + [f"F1 {k}" for k, _ in CLASSES] + [f"rec {k}" for k, _ in CLASSES]
         + [f"prec {k}" for k, _ in CLASSES] + ["acc"])
    rows = []
    for _, r in d.iterrows():
        c = [f'<td class="arm">{e(r.arm)}</td><td>{e(r.read)}</td><td class="n">{int(r.n_seeds)}</td>',
             f'<td class="n">{num(r.macro_f1)}</td>', dcell(r, "macro_f1", True)]
        for p in ("f1", "rec", "prec"):
            c += [f'<td class="n">{num(r[f"{p}_{k}"])}</td>' for k, _ in CLASSES]
        c.append(f'<td class="n">{num(r.acc)}</td>')
        rows.append("<tr>" + "".join(c) + "</tr>")
    return (f'<section><details><summary>Full table ({len(d)} rows)</summary>'
            + table(h, rows, "wide") + "</details></section>")


def ens_section(ens):
    d = ens.sort_values("d_macro_f1", ascending=False)
    rows = []
    for _, r in d.iterrows():
        rows.append("<tr>" + f'<td class="arm">{e(r.arm)} <span class="rd">{e(r.read)}</span></td>'
                    + dcell(r, "macro_f1", True) + dcell(r, "f1_loss") + dcell(r, "f1_gain")
                    + dcell(r, "f1_stable") + dcell(r, "f1_other") + dcell(r, "acc") + "</tr>")
    return ('<section><h2>5-seed ensembles (3 disjoint blocks)</h2>'
            '<p class="muted">What the deployed 5-seed map serves; the &ldquo;seeds&rdquo; are three disjoint ensemble blocks.</p>'
            + table(COMPACT_H, rows) + "</section>")


CSS = """
:root{--bg:#f3f5f2;--surface:#fff;--ink:#1d2823;--muted:#5d6b64;--line:#d5dcd7;--accent:#1f6f6b;
--pos:#1e7a46;--posbg:#e1f1e6;--neg:#b03a2e;--negbg:#f6e2df;--amber:#9a6a00;--amberbg:#f6ecd0;
--grey:#5d6b64;--greybg:#e6eae7;--blue:#2a5d9a;--bluebg:#e0eaf6;
--s0:#1f6f6b;--s1:#c0762a;--s2:#4a6fa5;--s3:#8a5a7a;--s4:#6b8e3a;--s5:#a8453b}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141a17;--surface:#1c2420;--ink:#e3eae5;--muted:#9aa8a0;--line:#33403a;--accent:#5cc2b9;
--pos:#6fcf92;--posbg:#1f3a2b;--neg:#f0877a;--negbg:#3e2420;--amber:#e3b55a;--amberbg:#3b3117;
--grey:#9aa8a0;--greybg:#28322d;--blue:#86b3ea;--bluebg:#1f3047;
--s0:#5cc2b9;--s1:#e0a05a;--s2:#8fb0e0;--s3:#c897b8;--s4:#a3c870;--s5:#e5897f;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#141a17;--surface:#1c2420;--ink:#e3eae5;--muted:#9aa8a0;--line:#33403a;--accent:#5cc2b9;
--pos:#6fcf92;--posbg:#1f3a2b;--neg:#f0877a;--negbg:#3e2420;--amber:#e3b55a;--amberbg:#3b3117;
--grey:#9aa8a0;--greybg:#28322d;--blue:#86b3ea;--bluebg:#1f3047;
--s0:#5cc2b9;--s1:#e0a05a;--s2:#8fb0e0;--s3:#c897b8;--s4:#a3c870;--s5:#e5897f;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "IBM Plex Sans",system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1,h2,h3{font-family:"Source Serif 4",Georgia,serif;font-weight:600;line-height:1.2;margin:0}
h1{font-size:2rem}h2{font-size:1.4rem;margin:36px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:1.05rem;margin:0 0 8px}
.lede{color:var(--muted);margin:6px 0}.headline{font-size:1.1rem;margin:12px 0 4px}
.muted{color:var(--muted)}code{font-family:"IBM Plex Mono",monospace;font-size:.9em}
.scroll{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:.88rem}
th,td{padding:5px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{font-weight:600;color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.03em}
.n,td.n{font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums;text-align:right}
th:not(:first-child){}
.pos{color:var(--pos);background:var(--posbg)}.neg{color:var(--neg);background:var(--negbg)}.neu{color:var(--muted)}
.ud{color:var(--muted);font-size:.85em}.rd{color:var(--muted);font-size:.85em;font-family:"IBM Plex Mono",monospace}
.arm{font-weight:500}
.card,.exp{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:14px 16px;margin:14px 0}
.card h2{margin-top:0;border:0;font-size:1.15rem}
.stats{display:flex;gap:20px;flex-wrap:wrap;margin:10px 0 0;color:var(--muted)}
.exp header{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:8px}
.exp header h3{margin:0;flex:1 1 200px}.eid{font-family:"IBM Plex Mono",monospace;color:var(--accent);font-weight:600}
.pill{font-size:.75rem;font-weight:600;padding:2px 10px;border-radius:99px;text-transform:uppercase;letter-spacing:.04em}
.v-win{color:var(--pos);background:var(--posbg)}.v-partial{color:var(--amber);background:var(--amberbg)}
.v-flat{color:var(--grey);background:var(--greybg)}.v-negative{color:var(--neg);background:var(--negbg)}
.v-floor{color:var(--blue);background:var(--bluebg)}
.note{color:var(--muted);margin-top:0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:20px}
details summary{cursor:pointer;font-family:"Source Serif 4",Georgia,serif;font-size:1.2rem;margin:20px 0 10px}
.chart{width:100%;min-width:420px;height:auto;display:block}
.chart .grid{stroke:var(--line);stroke-width:1}.chart .zero{stroke:var(--ink);stroke-width:1.2}
.chart .ax{fill:var(--muted);font:11px "IBM Plex Mono",monospace}
.s0{fill:var(--s0);background:var(--s0)}.s1{fill:var(--s1);background:var(--s1)}.s2{fill:var(--s2);background:var(--s2)}
.s3{fill:var(--s3);background:var(--s3)}.s4{fill:var(--s4);background:var(--s4)}.s5{fill:var(--s5);background:var(--s5)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.85rem;margin-top:6px}
.callout{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:6px;padding:12px 16px;margin:14px 0}
.callout p{margin:4px 0 8px}
.sw{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px;vertical-align:-1px}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--experiments", default=str(D / "experiments.json"))
    ap.add_argument("--dir", default=str(D))
    a = ap.parse_args()
    d = Path(a.dir)
    src = d / "paired_s15.csv"
    if not src.exists():
        src = d / "paired.csv"
    df = pd.read_csv(src)
    ens_p = d / "paired_ens_s15.csv"
    ens = pd.read_csv(ens_p) if ens_p.exists() else None
    cmp_p = d / "cmp_log.csv"
    cmp = pd.read_csv(cmp_p) if cmp_p.exists() else None
    ex_p = Path(a.experiments)
    data = json.loads(ex_p.read_text()) if ex_p.exists() else None

    updated = e(data.get("updated", "")) if data else "no experiments.json"
    headline = e(data.get("headline", "")) if data else "Experiments not yet written up."
    parts = [
        "<title>Nature Direction Ledger</title>", f"<style>{CSS}</style>",
        '<link rel="preconnect" href="https://fonts.googleapis.com">',
        '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:wght@600&display=swap" rel="stylesheet">',
        "<main>", "<h1>Nature Direction Ledger</h1>",
        f'<p class="headline">{headline}</p>',
        f'<p class="lede">Updated {updated} &middot; source <code>{e(src.name)}</code></p>',
        "<p class=\"lede\">Paired deltas vs the deployed model's summed nine-class read (base / argmax). "
        "6,414 plots, 5 spatial folds. A delta counts only if it beats the base_b self-floor.</p>",
        '<p class="lede">Classes: loss = Nature lost, gain = Nature gained, stable = stable Nature, '
        'other = no Nature at either date. Cells: green above +0.005, red below -0.005.</p>',
        best_section(cmp, (data or {}).get("best")), ceiling_box((data or {}).get("ceiling")),
        baseline_card(df), rounds_sections(df, cmp, (data or {}).get("rounds")),
        experiments_section(df, data, cmp), leaderboard(df), full_table(df),
    ]
    if ens is not None:
        parts.append(ens_section(ens))
    parts.append("</main>")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    print(f"wrote {out} from {src.name}" + (" + ens" if ens is not None else ""))


if __name__ == "__main__":
    main()
