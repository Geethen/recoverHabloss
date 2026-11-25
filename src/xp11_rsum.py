"""XP11 map counter (copied from the scratch dir that produced xp11_results.json). Run with S=<dir holding NAME_main.log / NAME_p0011.log / NAME_p0008.log / NAME_fix2.log and river_results.json>."""
import sys, os, re, json, glob, numpy as np, rasterio
S = os.environ["S"]
N = "AA AC AN CA CC CN NA NC NN".split()
RET = ["oslo", "p0000", "p0011", "p0096", "p0027", "p0002", "p0018", "p0066", "p0088", "p0030"]
CLEAN = ["p0004", "p0007", "p0013", "p0053"]
def dirs(name):
    out = []
    for suf in ("main", "p0011", "p0008", "fix2"):
        f = f"{S}/{name}_{suf}.log"
        if os.path.exists(f):
            m = re.findall(r"^-> (.*)$", open(f).read(), re.M)
            if m: out.append(m[-1])
    return out
def read(d, aoi, sharp=True):
    t = f"{d}/{aoi}_nature4_nine{'_sharp' if sharp else ''}.tif"
    if not os.path.exists(t): return None
    return rasterio.open(t).read(1)
def summarize(name):
    res = {"dirs": dirs(name), "counts": {}, "channel": {}}
    for d in res["dirs"]:
        for t in glob.glob(f"{d}/*_nature4_nine_sharp.tif"):
            aoi = os.path.basename(t).split("_nature4")[0]
            if aoi in res["counts"]: continue
            a = rasterio.open(t).read(1)
            res["counts"][aoi] = {k: int(v) for k, v in zip(N, np.bincount(a.ravel(), minlength=256)[:9])}
            f4 = t.replace("_nine_sharp", "_sharp")
            if os.path.exists(f4):
                b = rasterio.open(f4).read(1)
                res["counts"][aoi]["four_loss"] = int((b == 0).sum())
                res["counts"][aoi]["four_other"] = int((b == 3).sum())
            pm = f"{S}/pmasks/{aoi}.npz"
            if os.path.exists(pm):
                z = np.load(pm)
                masks = {"belt_swt_agree": z["agree"] > 0, "belt_any": np.isin(z["env"], [2, 3, 4, 6]),
                         "swt_any": (z["b1m"] > 0) | (z["b2m"] > 0)}
                res["channel"][aoi] = {}
                for mk, m in masks.items():
                    res["channel"][aoi][mk] = {"n": int(m.sum()), "AA": int((a[m] == 0).sum()),
                         "nonNN": int((a[m] != 8).sum()), "CC": int((a[m] == 4).sum()),
                         "other4": int((b[m] == 3).sum()) if os.path.exists(f4) else None}
    return res
if __name__ == "__main__":
    name = sys.argv[1]
    f = f"{S}/river_results.json"
    R = json.load(open(f)) if os.path.exists(f) else {"maps": {}}
    R.setdefault("maps", {})[name] = summarize(name)
    json.dump(R, open(f, "w"), indent=1)
    c = R["maps"][name]["counts"]
    for aoi in RET + CLEAN + ["p0008", "cov_p0026"]:
        if aoi in c: print(aoi, c[aoi])
