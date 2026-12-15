"""labeller step 3, the logic that needs no browser:

* e-means (labeller/src/analysis/emeans.ts, a port of faiss contrib/e_means NumpyEmeans): the scaling laws and the
  schedule against Python's values for several (n, d, k, nepochs); the fitted loss as a DISTRIBUTION over seeds
  against faiss's own NumpyEmeans on the same recorded Oslo pixels (64-d one year and 128-d 2018 + difference);
  and e-means against the old k-means on the same sample.
* the ONNX graphs (labeller/models/make_models.py -> public/models) against NumPy: one-year, 2018 + difference,
  Euclidean-bias clusters, and the Change graph, nodata included.

The Python reference needs the throwaway venv described in tests/step3_ref/ref_emeans.py (skips cleanly without it).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
LAB = ROOT / "labeller"
NODE = shutil.which("node") or shutil.which("nodejs")
NM = Path(os.environ.get("LABELLER_NODE_MODULES") or Path.home() / ".cache" / "labeller-node" / "node_modules")
ESBUILD = NM / "esbuild" / "bin" / "esbuild"
VENV = Path(os.environ.get("STEP3_VENV", "/var/tmp/lab3/venv")) / "bin" / "python"
SAMPLE = ROOT / "tests" / "data" / "oslo_aef_sample.npz"
REF = ROOT / "tests" / "step3_ref" / "ref_emeans.py"

pytestmark = pytest.mark.skipif(not (NODE and ESBUILD.exists()), reason="node/esbuild missing (labeller/setup.sh)")
need_venv = pytest.mark.skipif(not (VENV.exists() and Path("/var/tmp/lab3/py/e_means/e_means.py").exists()),
                               reason="the throwaway venv with faiss + e_means is not set up (tests/step3_ref/ref_emeans.py)")

HARNESS = r"""
import * as E from "%(lab)s/src/analysis/emeans";
import { sphericalKMeans } from "%(lab)s/src/analysis/kmeans";
import fs from "node:fs";
const G = globalThis;
const loadF32 = (f, n, d) => { const b = fs.readFileSync(f); return new Float32Array(b.buffer, b.byteOffset, n * d); };
G.H = {
  laws: (cases) => cases.map(([n, d, k, nep]) => {
    const [law] = E._resolve_batch_law("auto", d);
    const [batch, alpha0] = E._resolve_recipe(n, k, nep, law, null, null);
    return { law, batch, alpha0, rows: E._epoch_rows(n, nep),
      alphas: [0, 3, 9, 17, 25].map((s) => E._scheduled_alpha(alpha0, s, 17)),
      p2: [0.5, 1, 3, 5.9, 6, 1000.3, n / 2].map(E._round_power_of_two),
      step: [1, 64, 4096].map((b) => E._step_law(n, k, nep, b)),
      seed: [[0, 0], [1, 3], [2 ** 31, 0], [1234, 4]].map(([s, i]) => E._epoch_seed(s, i)) };
  }),
  emeans: ({ file, n, d, k, nep, seeds }) => { const x = loadF32(file, n, d); const out = [];
    for (let s = 0; s < seeds; s++) { const r = E.emeans(x, n, d, k, { nepochs: nep, seed: s }); out.push({ loss: r.loss, ms: r.ms, splits: r.n_splits }); } return out; },
  // Euclidean MSE (nearest centroid by squared distance) of any centroid set on the sample
  mse: ({ file, n, d, k, centroids }) => { const x = loadF32(file, n, d); let t = 0;
    for (let i = 0; i < n; i++) { let b = Infinity; for (let j = 0; j < k; j++) { let s = 0; for (let c = 0; c < d; c++) { const u = x[i*d+c] - centroids[j*d+c]; s += u*u; } if (s < b) b = s; } t += b; } return t / n; },
  kmeans: ({ file, n, d, k, iterations, seed }) => { const x = Float32Array.from(loadF32(file, n, d));
    for (let i = 0; i < n; i++) { let q = 0; for (let c = 0; c < d; c++) q += x[i*d+c]**2; q = Math.sqrt(q) || 1; for (let c = 0; c < d; c++) x[i*d+c] /= q; }
    const t0 = performance.now(); const c = sphericalKMeans(x, d, { k, iterations, seed }); return { centroids: Array.from(c), ms: performance.now() - t0 }; },
  emeansCentroids: ({ file, n, d, k, nep, seed }) => { const r = E.emeans(loadF32(file, n, d), n, d, k, { nepochs: nep, seed }); return { centroids: Array.from(r.centroids), ms: r.ms, loss: r.loss }; },
};
"""


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    out = tmp_path_factory.mktemp("step3ts")
    (out / "h.ts").write_text(HARNESS % {"lab": str(LAB)})
    r = subprocess.run([str(ESBUILD), str(out / "h.ts"), "--bundle", "--format=cjs", "--platform=node", f"--outfile={out / 'h.cjs'}",
                        "--log-level=error"], capture_output=True, text=True, env=dict(os.environ, NODE_PATH=str(NM)))
    assert r.returncode == 0, r.stderr[:2000]
    return out / "h.cjs"


def js(harness, expr, arg):
    script = (f"require({json.dumps(str(harness))}); const a = JSON.parse(require('fs').readFileSync(0,'utf8'));"
              f"Promise.resolve({expr}).then(r => process.stdout.write(JSON.stringify(r))).catch(e => {{ console.error(e && e.stack || e); process.exit(1); }});")
    r = subprocess.run([NODE, "-e", script], input=json.dumps(arg), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[:3000]
    return json.loads(r.stdout)


def py(*args, timeout=900):
    r = subprocess.run([str(VENV), str(REF), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


@pytest.fixture(scope="module")
def sample_files(tmp_path_factory):
    """The recorded Oslo pixels as raw float32 files for node: key -> (path, n, d)."""
    z = np.load(SAMPLE)
    out = {}
    d = tmp_path_factory.mktemp("sample")
    for key in ("year2018", "diff"):
        a = np.ascontiguousarray(z[key], dtype="float32")
        f = d / f"{key}.f32"
        a.tofile(f)
        out[key] = (str(f), a.shape[0], a.shape[1])
    return out


# ---------------------------------------------------------------------------------------------------------
# e-means
# ---------------------------------------------------------------------------------------------------------
LAW_CASES = [[5000, 64, 6, 5], [3528, 128, 6, 5], [3528, 64, 8, 2.5], [100000, 12, 100, 3], [1000000, 16, 1024, 5],
             [20000, 17, 6, 0.4], [20000, 64, 2, 1], [4000000, 64, 16384, 2.8], [4000000, 64, 16384, 3], [777, 3, 5, 5]]


@need_venv
def test_scaling_laws_schedule_and_seeds_equal_python(harness):
    want = py("laws", _write_json(LAW_CASES))
    got = js(harness, "H.laws(a)", LAW_CASES)
    for case, w, g in zip(LAW_CASES, want, got):
        assert g["law"] == w["law"], case
        assert g["batch"] == w["batch"], (case, g["batch"], w["batch"])
        assert g["rows"] == w["rows"], case
        for k in ("alpha0", "alphas", "step"):
            assert np.allclose(g[k], w[k], rtol=1e-12, atol=0), (case, k, g[k], w[k])
        assert g["p2"] == w["p2"] and g["seed"] == w["seed"], case
    # the d <= 16 quality-batch rule, by name: d = 16 is quality, d = 17 is throughput
    laws = {tuple(c[:2]): g["law"] for c, g in zip(LAW_CASES, got)}
    assert laws[(1000000, 16)] == "quality" and laws[(20000, 17)] == "throughput" and laws[(5000, 64)] == "throughput"


def _write_json(obj):
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(obj, f)
    f.close()
    return f.name


SEEDS = 12


@need_venv
@pytest.mark.parametrize("key,k", [("year2018", 6), ("diff", 6), ("diff", 10)])
def test_emeans_loss_distribution_matches_faiss_numpy_emeans(harness, sample_files, key, k):
    """TS e-means vs faiss NumpyEmeans (closing_handover=False, the path this port implements), same pixels, same k and
    nepochs, 12 seeds each. The RNG streams differ, so the comparison is of distributions: the means must agree
    within 3 standard errors of their difference (and at least 1.5%, the sample being only 3.5k pixels)."""
    f, n, d = sample_files[key]
    ts = np.array([r["loss"] for r in js(harness, "H.emeans(a)", dict(file=f, n=n, d=d, k=k, nep=5, seeds=SEEDS))])
    ref = py("fit", SAMPLE, key, k, 5, SEEDS, 0)
    pm = np.array(ref["mse"])
    se = np.sqrt(ts.var(ddof=1) / SEEDS + pm.var(ddof=1) / SEEDS)
    tol = max(3 * se, 0.015 * pm.mean())
    print(f"\n{key} k={k}: TS {ts.mean():.5f} (sd {ts.std(ddof=1):.5f}) PY {pm.mean():.5f} (sd {pm.std(ddof=1):.5f})  diff {ts.mean() - pm.mean():+.5f}  tol {tol:.5f}")
    assert abs(ts.mean() - pm.mean()) <= tol
    # same spread of outcomes too (a broken revival would show as a heavy tail): ranges overlap
    assert ts.min() <= pm.max() and pm.min() <= ts.max()
    default = py("fit", SAMPLE, key, k, 5, 4, 1)           # faiss default (with the closing handover): within the same band
    assert abs(np.mean(default["mse"]) - pm.mean()) <= 0.02 * pm.mean()


@pytest.mark.parametrize("key,k", [("year2018", 6), ("diff", 6)])
def test_emeans_beats_kmeans_at_equal_or_fewer_epochs_on_the_same_sample(harness, sample_files, key, k):
    """Euclidean MSE of the centroids each method returns on the same pixels (nearest centroid by squared distance).
    Old k-means: spherical, 25 Lloyd iterations (the app's setting) and 5; e-means: 5 and 2 passes."""
    f, n, d = sample_files[key]
    base = dict(file=f, n=n, d=d, k=k)
    km = {it: js(harness, "H.kmeans(a)", dict(base, iterations=it, seed=7)) for it in (5, 25)}
    km_mse = {it: js(harness, "H.mse(a)", dict(base, centroids=r["centroids"])) for it, r in km.items()}
    em = {nep: [js(harness, "H.emeansCentroids(a)", dict(base, nep=nep, seed=s)) for s in range(5)] for nep in (2, 5)}
    em_mse = {nep: [js(harness, "H.mse(a)", dict(base, centroids=r["centroids"])) for r in rs] for nep, rs in em.items()}
    em_ms = {nep: float(np.median([r["ms"] for r in rs])) for nep, rs in em.items()}
    print(f"\n{key} k={k}: k-means 25 it MSE {km_mse[25]:.5f} ({km[25]['ms']:.0f} ms), 5 it {km_mse[5]:.5f} ({km[5]['ms']:.0f} ms); "
          f"e-means 5 ep median MSE {np.median(em_mse[5]):.5f} ({em_ms[5]:.0f} ms), 2 ep {np.median(em_mse[2]):.5f} ({em_ms[2]:.0f} ms)")
    # e-means at 5 passes (and at 2) is at least as good as k-means at 25 iterations and at 5 (the old fit)
    assert np.median(em_mse[5]) <= km_mse[25] and np.median(em_mse[5]) <= km_mse[5]
    assert np.median(em_mse[2]) <= km_mse[5]
    assert max(em_mse[5]) <= km_mse[5]


# ---------------------------------------------------------------------------------------------------------
# the graphs against NumPy
# ---------------------------------------------------------------------------------------------------------
GRAPH_CHECK = r"""
import sys, pathlib
sys.path.insert(0, sys.argv[1])
import make_models
make_models.check(pathlib.Path(sys.argv[2]))
"""


@need_venv
def test_committed_onnx_graphs_match_numpy_in_onnxruntime():
    """Every shipped graph (public/models) on a random tile with nodata pixels in both years, against NumPy: one-year
    similarity / clusters (Euclidean bias and zero bias == the upstream dot product) / classifier, the three
    2018 + difference graphs, and Change (1 - cos, -1 on nodata)."""
    r = subprocess.run([str(VENV), "-c", GRAPH_CHECK, str(LAB / "models"), str(LAB / "public" / "models")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    lines = {l.split(":")[0]: float(l.rsplit(" ", 1)[1]) for l in r.stdout.strip().splitlines() if "max error" in l}
    assert set(lines) == {"similarity", "clusters", "clusters_zero_bias_is_the_upstream_dot_product", "clusters_tied_scores_take_the_first_index",
                          "similarity_diff", "clusters_diff", "clusters_diff_tied_scores_take_the_first_index", "classifier_diff", "change",
                          "classifier"}, lines
    assert max(lines.values()) < 1e-4, lines


@need_venv
def test_graph_inputs_outputs_are_what_the_runner_feeds():
    """The runner (onnx/model-runner.ts) feeds `embeddings` or `embeddings_2018` + `embeddings_2024`, and reads these outputs."""
    code = ("import onnx, json, sys; out = {}\n"
            "for n in ['similarity','clusters','classifier','similarity_diff','clusters_diff','classifier_diff','change']:\n"
            "    m = onnx.load(sys.argv[1] + '/' + n + '.onnx'); out[n] = [[i.name for i in m.graph.input], [o.name for o in m.graph.output]]\n"
            "print(json.dumps(out))")
    r = subprocess.run([str(VENV), "-c", code, str(LAB / "public" / "models")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    io = json.loads(r.stdout)
    two = ["embeddings_2018", "embeddings_2024"]
    assert io["similarity"] == [["embeddings", "query"], ["similarity"]]
    assert io["clusters"] == [["embeddings", "centroids", "bias", "cluster_ids"], ["cluster"]]
    assert io["classifier"] == [["embeddings", "weights", "bias"], ["probability"]]
    assert io["similarity_diff"] == [two + ["query"], ["similarity"]]
    assert io["clusters_diff"] == [two + ["centroids", "bias", "cluster_ids"], ["cluster"]]
    assert io["classifier_diff"] == [two + ["weights", "bias"], ["probability"]]
    assert io["change"] == [two, ["change_value"]]


# ---------------------------------------------------------------------------------------------------------
# the probability tifs (`*_nine_probs.tif`): order, argmax, serving
# ---------------------------------------------------------------------------------------------------------
def _maps():
    """the four W1ac25 patch maps of the fixed fixture (tests/labeller_maps_fixture.py), one run of it"""
    import labeller_maps_fixture as FX
    d = FX.inference_dir() / FX.runs()[0]
    return [(d, f) for f in sorted(d.glob("*_nature4_nine.tif"))]


def test_probs_band_order_is_the_qml_code_order_and_argmax_is_the_class_map():
    import xml.etree.ElementTree as ET

    import rasterio
    maps = _maps()
    assert len(maps) == 4
    total_first_argmax_disagree = 0
    for _d, f in maps:
        names = {int(e.get("value")): e.get("label") for e in ET.parse(f.with_suffix(".qml")).getroot().iter("paletteEntry")}
        pf = f.with_name(f.name.replace("_nine.tif", "_nine_probs.tif"))
        with rasterio.open(f) as r:
            cls = r.read(1)
        with rasterio.open(pf) as r:
            probs, desc = r.read(), r.descriptions
        # the band order is VERIFIED from the band descriptions against the qml, not assumed
        assert list(desc) == [f"P({names[k]}) x 250" for k in range(9)], (f.name, desc)
        valid = probs[0] != 255
        assert ((cls != 255) == valid).all(), "no-data masks differ"
        assert (probs[:, valid].astype(int).sum(0) - 250).__abs__().max() <= 5        # posterior x 250, rounded per band
        first = probs.argmax(0)
        bad = (first != cls) & valid
        total_first_argmax_disagree += int(bad.sum())
        # every disagreement of the FIRST-index argmax is an exact uint8 tie that the class map resolved differently
        p_cls = np.take_along_axis(probs, np.where(valid, cls, 0)[None].astype(int), 0)[0]
        assert (p_cls[bad] == probs.max(0)[bad]).all(), f"{f.name}: a genuine argmax disagreement"
        # with the class map's pick winning ties (what the layer does), the argmax IS the class map, everywhere
        arg = np.where(valid & (p_cls == probs.max(0)), cls, first)
        assert ((arg == cls) | ~valid).all()
        print(f"\n{f.parent.name[-12:]} {f.name}: {int(valid.sum()):,} valid px, first-index argmax differs from the class map at {int(bad.sum()):,} "
              f"({100 * bad.sum() / valid.sum():.3f}%), all uint8 ties; max p in [{int(probs.max(0)[valid].min())}, {int(probs.max(0)[valid].max())}]/250")
    assert total_first_argmax_disagree > 0     # the tie case is real: the tie-break is not dead code


def test_index_lists_the_probs_files_and_serves_them_with_range(mapserver):  # noqa: F811  (the imported fixture)
    st, _, body = _get_probs(mapserver, "/maps/index.json")
    maps = json.loads(body)["maps"]
    import labeller_maps_fixture as FX
    assert len(maps) == 8 and all(m["probs"] == m["file"].replace("_nine.tif", "_nine_probs.tif") for m in maps)
    m = maps[0]
    full = (FX.inference_dir() / m["run"] / m["probs"]).read_bytes()
    st, h, body = _get_probs(mapserver, f"/maps/{m['run']}/{m['probs']}", {"Range": "bytes=0-7"})
    assert st == 206 and body == full[:8]
    st, _, _ = _get_probs(mapserver, f"/maps/{m['run']}/{m['probs']}.bak")
    assert st == 404
    st, _, _ = _get_probs(mapserver, f"/maps/{m['run']}/{m['file'].replace('_nine.tif', '_probs.tif')}")      # a real sibling that is not whitelisted
    assert st == 404


from test_labeller_step2 import _get as _get_probs  # noqa: E402,I001
from test_labeller_step2 import mapserver  # noqa: E402,F401,F811  (a pytest fixture, used by name)


# ---------------------------------------------------------------------------------------------------------
# review fixes: nodata in ONE year only, tied scores, decodeProbs verification, the runner's retry and its refusal
# ---------------------------------------------------------------------------------------------------------
@need_venv
def test_two_year_graphs_drop_pixels_that_are_nodata_in_only_one_year():
    """2018-only, 2024-only and both-years nodata, for every two-year graph (the check() inside make_models asserts the three
    pixels exist and compares each graph with NumPy): -2 for similarity, -1 for clusters / probability / change."""
    code = ("import sys, pathlib, numpy as np, onnxruntime as ort\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "rng = np.random.default_rng(1)\n"
            "a = rng.integers(-127, 128, (1, 64, 8, 8), dtype=np.int8); b = rng.integers(-127, 128, (1, 64, 8, 8), dtype=np.int8)\n"
            "a[0, 0, 1, 1] = -128   # 2018 only\n"
            "b[0, 0, 2, 2] = -128   # 2024 only\n"
            "def run(n, extra):\n"
            "    return ort.InferenceSession(sys.argv[2] + '/' + n + '.onnx').run(None, {'embeddings_2018': a, 'embeddings_2024': b, **extra})[0].reshape(8, 8)\n"
            "q = rng.normal(size=(1, 128)).astype('float32'); q /= np.linalg.norm(q)\n"
            "c = rng.normal(size=(4, 128)).astype('float32'); w = rng.normal(size=(1, 128)).astype('float32')\n"
            "out = {'sim': run('similarity_diff', {'query': q}), 'clu': run('clusters_diff', {'centroids': c, 'bias': np.zeros((4, 1), 'float32'), 'cluster_ids': np.arange(4, dtype='float32').reshape(1, 4)}),\n"
            "       'clf': run('classifier_diff', {'weights': w, 'bias': np.zeros(1, 'float32')}), 'chg': run('change', {})}\n"
            "for k, v in out.items():\n"
            "    want = -2.0 if k == 'sim' else -1.0\n"
            "    assert v[1, 1] == want and v[2, 2] == want, (k, v[1, 1], v[2, 2])\n"
            "    ok = np.ones((8, 8), bool); ok[1, 1] = ok[2, 2] = False\n"
            "    assert (v[ok] > want).all(), k\n"
            "print('ok')")
    r = subprocess.run([str(VENV), "-c", code, str(LAB / "models"), str(LAB / "public" / "models")], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]


def _probs_tif(path, descriptions, w=5, h=4, nodata_band=None, values=None):
    import rasterio
    from rasterio.transform import from_origin
    rng = np.random.default_rng(3)
    arr = values if values is not None else rng.integers(0, 28, (9, h, w), dtype=np.uint8)
    arr = arr.copy()
    if nodata_band is not None:
        arr[nodata_band, 0, 0] = 255
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=9, dtype="uint8", crs="EPSG:32632",
                       transform=from_origin(500000, 6650000, 10, 10)) as r:
        r.write(arr)
        for k, d in enumerate(descriptions):
            if d is not None:
                r.set_band_description(k + 1, d)
    return arr


DECODE_HARNESS = r"""
import { decodeProbs } from "%(lab)s/src/patchmap/load";
import { parseQml, } from "%(lab)s/src/patchmap/qml";
import { probLut } from "%(lab)s/src/patchmap/render";
import fs from "node:fs";
globalThis.H = {
  decode: async ({ tif, qml, w, h }) => {
    const legend = parseQml(fs.readFileSync(qml, "utf8"));
    const patch = { entry: { probs: "x_probs.tif", patch: "x" }, grid: { w, h }, legend, codes: new Uint8Array(w * h).fill(8) };
    try { const b = fs.readFileSync(tif); const r = await decodeProbs(patch, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); return { ok: true, maxp: Array.from(r.maxp), arg: Array.from(r.arg) }; }
    catch (e) { return { ok: false, error: String(e.message) }; }
  },
  lut: () => Array.from(probLut()),
};
"""


@pytest.fixture(scope="module")
def decode_harness(tmp_path_factory):
    out = tmp_path_factory.mktemp("decode")
    (out / "h.ts").write_text(DECODE_HARNESS % {"lab": str(LAB)})
    r = subprocess.run([str(ESBUILD), str(out / "h.ts"), "--bundle", "--format=cjs", "--platform=node", f"--outfile={out / 'h.cjs'}", "--log-level=error"],
                       capture_output=True, text=True, env=dict(os.environ, NODE_PATH=str(NM)))
    assert r.returncode == 0, r.stderr[:2000]
    return out / "h.cjs"


def test_decode_probs_refuses_missing_or_misordered_band_descriptions_and_masks_any_band_nodata(decode_harness, tmp_path):
    import xml.etree.ElementTree as ET
    qml = next(iter(sorted((ROOT / "data" / "inference").glob("nature4_*_20261118b_W1ac25_s0/cov_p0026_nature4_nine.qml"))))
    names = {int(e.get("value")): e.get("label") for e in ET.parse(qml).getroot().iter("paletteEntry")}
    good = [f"P({names[k]}) x 250" for k in range(9)]
    run = lambda tif: js(decode_harness, "H.decode(a)", dict(tif=str(tif), qml=str(qml), w=5, h=4))
    ok = _probs_tif(tmp_path / "ok.tif", good)
    r = run(tmp_path / "ok.tif")
    assert r["ok"], r
    assert r["maxp"] == ok.max(0).reshape(-1).tolist()
    # a swapped pair, a missing description, a wrong name and no descriptions at all: each refuses the layer
    swapped = good.copy(); swapped[0], swapped[1] = swapped[1], swapped[0]
    for label, descs in (("swapped", swapped), ("missing", good[:4] + [None] + good[5:]), ("wrong", good[:8] + ["P(Nature -> Plants) x 250"]), ("none", [None] * 9)):
        _probs_tif(tmp_path / f"{label}.tif", descs)
        r = run(tmp_path / f"{label}.tif")
        assert not r["ok"] and "band" in r["error"], (label, r)
    # one stray 255 in band 5 while band 0 is valid: the pixel is no data, not a probability of 1.02
    arr = _probs_tif(tmp_path / "nd.tif", good, nodata_band=5)
    r = run(tmp_path / "nd.tif")
    assert r["ok"] and r["maxp"][0] == 255 and r["arg"][0] == 255 and r["maxp"][1:] == arr.max(0).reshape(-1).tolist()[1:]


def test_probability_lut_clamps_251_to_254_and_leaves_255_alone(decode_harness):
    lut = np.array(js(decode_harness, "H.lut()", None)).reshape(256, 3)
    assert lut[250].tolist() == [253, 231, 37] == lut[251].tolist() == lut[254].tolist()      # the top of the ramp, not black
    assert lut[28].tolist() == [68, 1, 84] or lut[28].sum() > 0                              # 28/250 = 0.112 ~ 1/9: the bottom of the ramp
    assert lut[255].tolist() == [0, 0, 0] and (lut[:255].sum(1) > 0).all()


RUNNER_BUILD = r"""
const esbuild = require(process.argv[2]);
esbuild.build({
  entryPoints: [process.argv[3]], bundle: true, platform: "node", format: "cjs", outfile: process.argv[4], logLevel: "error",
  define: { "import.meta.env.BASE_URL": '"/"' },
  plugins: [{ name: "stub", setup(b) {
    b.onResolve({ filter: /\?url$/ }, () => ({ path: "stub-url", namespace: "stub" }));
    b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({ contents: "export default 'wasm-url';", loader: "js" }));
    b.onResolve({ filter: /^onnxruntime-web/ }, () => ({ path: "stub-ort", namespace: "stub2" }));
    b.onLoad({ filter: /.*/, namespace: "stub2" }, () => ({ contents: "export const env = { wasm: {} };", loader: "js" }));
  } }],
}).catch((e) => { console.error(e); process.exit(1); });
"""

RUNNER_ENTRY = r"""
import { ModelRunner } from "%(lab)s/src/onnx/model-runner";
import { backendName, currentBackend, demoteToCpu } from "%(lab)s/src/onnx/runtime";
Object.defineProperty(globalThis, "navigator", { value: { gpu: { requestAdapter: async () => ({}) } }, configurable: true });
globalThis.fetch = async () => ({ ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(8) });
const out = (v) => ({ getData: async () => v, dispose() {} });
class Tensor { constructor(t, d, s) { this.type = t; this.data = d; this.dims = s; } }
globalThis.H = {
  // a pair task on a one-year tile must be refused BEFORE any session or zero tensor is made
  refusePair: async () => {
    await backendName();
    let created = 0;
    const ort = { Tensor, InferenceSession: { create: async () => { created++; return { run: async () => ({}) }; } } };
    const r = new ModelRunner(ort);
    try { await r.run({ model: "change" }, { embeddings: new Int8Array(4), embeddings2: null, height: 2, width: 2 }); return { threw: false, created }; }
    catch (e) { return { threw: true, message: String(e.message), created }; }
  },
  // a run in flight on a WebGPU session when ANOTHER session's creation fails and demotes the backend: retried on the CPU
  retryAfterConcurrentDemotion: async () => {
    await backendName();
    const start = currentBackend();
    let release; const gate = new Promise((ok) => (release = ok));
    const log = [];
    const ort = { Tensor, InferenceSession: { create: async (_b, opts) => {
      const ep = opts.executionProviders[0];
      log.push("create " + ep);
      if (ep === "webgpu" && log.filter((l) => l === "create webgpu").length === 2) throw new Error("no kernel on webgpu");
      if (ep === "webgpu") return { release() { log.push("release"); }, run: async () => { await gate; throw new Error("session released"); } };
      return { release() {}, run: async () => ({ similarity: out(new Float32Array([1, 2, 3, 4])) }) };
    } } };
    const runner = new ModelRunner(ort);
    const task = { model: "similarity", feature: "year", query: new Float32Array(64) };
    const tile = { embeddings: new Int8Array(4 * 64), height: 2, width: 2 };
    await runner.prepare("similarity");                       // webgpu session #1
    const run = runner.run(task, tile);                        // in flight, blocked in session.run
    await new Promise((r) => setTimeout(r, 20));
    const prep = runner.prepare("clusters").catch(() => null); // webgpu session #2 fails -> demoteToCpu + release of the running session
    await prep; release();
    const res = await run;
    return { start, end: currentBackend(), values: Array.from(res.values), log };
  },
};
"""


def test_runner_refuses_a_pair_task_without_the_second_year_and_retries_on_cpu_after_a_concurrent_demotion(tmp_path):
    (tmp_path / "build.cjs").write_text(RUNNER_BUILD)
    (tmp_path / "entry.ts").write_text(RUNNER_ENTRY % {"lab": str(LAB)})
    r = subprocess.run([NODE, str(tmp_path / "build.cjs"), str(NM / "esbuild"), str(tmp_path / "entry.ts"), str(tmp_path / "h.cjs")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2500:]
    got = js(tmp_path / "h.cjs", "H.refusePair()", None)
    assert got["threw"] and "needs the 2024 tile" in got["message"] and got["created"] == 0, got
    # fresh process: the backend state is module-global
    got = js(tmp_path / "h.cjs", "H.retryAfterConcurrentDemotion()", None)
    assert got["start"] == "webgpu" and got["end"] == "cpu-fallback" and got["values"] == [1, 2, 3, 4], got
    assert got["log"][-1] == "create wasm", got
