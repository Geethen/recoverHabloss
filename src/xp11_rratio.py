"""rratio.py NAME [REF=R0] -> ratios of NAME's sharp nine-class counts to REF's per retention AOI."""
import sys, json, os
S = os.environ["S"]
R = json.load(open(f"{S}/river_results.json"))["maps"]
name = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "R0"
RET = ["oslo", "p0000", "p0011", "p0096", "p0027", "p0002", "p0018", "p0066", "p0088", "p0030"]
CLEAN = ["p0004", "p0007", "p0013", "p0053", "cov_p0026"]
a, b = R[name]["counts"], R[ref]["counts"]
def rt(x, y): return f"{x / y:.3f}" if y else ("-" if not x else "inf")
print("retention ratios", name, "/", ref)
for k in ("CC", "AA", "CN", "NA", "AN"):
    print(f" {k}: " + " ".join(f"{p}={rt(a[p][k], b[p][k])}" for p in RET if p in a and p in b))
print("clean (non-NN px) ", {p: (sum(v for k, v in a[p].items() if k in ("AA","AC","AN","CA","CC","CN","NA","NC")), sum(v for k, v in b[p].items() if k in ("AA","AC","AN","CA","CC","CN","NA","NC"))) for p in CLEAN if p in a})
print("cov_p0026 four loss", a.get("cov_p0026", {}).get("four_loss"), "vs", b.get("cov_p0026", {}).get("four_loss"))
