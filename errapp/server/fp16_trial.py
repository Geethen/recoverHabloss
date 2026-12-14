"""fp16 trial: members under autocast(fp16) vs fp32 on the same fetched tiles.

    python -m errapp.server.fp16_trial       # writes fp16_trial_results.json

Combination, chain rule and argmax stay fp32 (infer_nature4 does them in numpy)."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

PLACES = [("Oslo", 10.75, 59.92), ("Bergen", 5.33, 60.39), ("Tromso", 18.96, 69.65),
          ("Trondheim", 10.40, 63.43), ("Denver", -105.0, 39.7), ("Nairobi", 36.82, -1.29),
          ("Altiplano", -67.73, -16.20),
          ("cov_p0026", (-111.1704 + -111.0762) / 2, (33.956 + 34.0411) / 2),
          ("cov_p0070", (-104.7075 + -104.6101) / 2, (38.2828 + 38.3681) / 2)]


def change_masks(eng, c4, c9):
    """change = not a stable class (A->A / C->C / N->N; Stable Nature / Other), nodata excluded."""
    ch9 = np.array([a.split(" -> ")[0] != a.split(" -> ")[1] for a in eng.names9] + [False] * 200)
    stable4 = {eng.names4.index("Stable Nature"), eng.names4.index("Other (no Nature)")}
    ch4 = np.array([i not in stable4 for i in range(4)] + [False] * 252)
    return ch4[c4] & (c4 < 4), ch9[c9] & (c9 < 9)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


async def main():
    from .engine import Engine
    eng = Engine(prefetch_enabled=False)
    eng.load_model()
    eng.warmup()
    eng.open_io()
    rows = []
    for name, lon, lat in PLACES:
        tile = await eng.tile_at(lon, lat)
        q18, q24 = await eng.fetch(tile)
        out = {}
        for prec in ("fp32", "fp16", "fp32", "fp16"):          # second pass = warm timing
            eng.precision = prec
            t = time.perf_counter()
            c4, c9, p9, valid, tm = eng.infer_arrays(q18, q24)
            out[prec] = (c4, c9, p9, valid, tm["gpu_s"])
        c4a, c9a, p9a, va, g32 = out["fp32"]
        c4b, c9b, p9b, vb, g16 = out["fp16"]
        assert (va == vb).all()
        n = int(va.sum())
        d4 = int((c4a != c4b).sum())
        d9 = int((c9a != c9b).sum())
        m4a, m9a = change_masks(eng, c4a, c9a)
        m4b, m9b = change_masks(eng, c4b, c9b)
        dp = np.abs(p9a[va].astype(int) - p9b[va].astype(int))
        rows.append({"tile": name, "id": tile.id, "valid_px": n, "gpu_fp32_s": g32, "gpu_fp16_s": g16,
                     "diff4_frac": d4 / n, "diff9_frac": d9 / n,
                     "change_px_4": int(m4a.sum()), "change_px_9": int(m9a.sum()),
                     "iou4": iou(m4a, m4b), "iou9": iou(m9a, m9b), "max_dp250": int(dp.max())})
        print(json.dumps(rows[-1]), flush=True)
    ok = all(r["diff4_frac"] <= 1e-3 and r["diff9_frac"] <= 1e-3 and r["iou4"] >= 0.999
             and r["iou9"] >= 0.999 for r in rows)
    res = {"rows": rows, "accept": ok,
           "criteria": "<=0.1% pixels differ on both reads AND change-IoU >= 0.999 on every tile"}
    (REPO / "errapp" / "server" / "fp16_trial_results.json").write_text(json.dumps(res, indent=2))
    print("ACCEPT" if ok else "REJECT")
    await eng.close()


if __name__ == "__main__":
    asyncio.run(main())
