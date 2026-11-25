"""Reference values from faiss's own e_means (contrib/e_means, MIT, Meta), run in a throwaway venv:

    python3 -m venv /var/tmp/lab3/venv && /var/tmp/lab3/venv/bin/pip install numpy onnx onnxruntime onnxscript faiss-cpu scipy
    mkdir -p /var/tmp/lab3/py/e_means && touch /var/tmp/lab3/py/e_means/__init__.py
    gh api repos/facebookresearch/faiss/contents/contrib/e_means/base.py     --jq .content | base64 -d > /var/tmp/lab3/py/e_means/base.py
    gh api repos/facebookresearch/faiss/contents/contrib/e_means/e_means.py  --jq .content | base64 -d > /var/tmp/lab3/py/e_means/e_means.py
    cp tests/step3_ref/faiss_shim.py /var/tmp/lab3/py/

(The pip faiss-cpu 1.16 wheel lacks three C++ helpers e_means calls; faiss_shim.py is a line-by-line NumPy port of
them from faiss/utils/distances.cpp.)  Usage:  ref_emeans.py laws <cases.json>   |   ref_emeans.py fit <npz> <key> <k> <nepochs> <seeds> <handover 0|1>
"""
import json, sys
import numpy as np
sys.path.insert(0, "/var/tmp/lab3/py")
import faiss_shim  # noqa: F401
from e_means import base
from e_means.e_means import NumpyEmeans

if sys.argv[1] == "laws":
    out = []
    for n, d, k, nep in json.load(open(sys.argv[2])):
        law, why = base._resolve_batch_law("auto", d)
        b, a = base._resolve_recipe(n, k, nep, law, None, None)
        out.append({"law": law, "batch": b, "alpha0": a, "rows": base._epoch_rows(n, nep),
                    "alphas": [base._scheduled_alpha(a, s, 17) for s in (0, 3, 9, 17, 25)],
                    "p2": [base._round_power_of_two(v) for v in (0.5, 1, 3, 5.9, 6, 1000.3, n / 2)],
                    "step": [base._step_law(n, k, nep, bb) for bb in (1, 64, 4096)],
                    "seed": [base._epoch_seed(s, i) for s, i in ((0, 0), (1, 3), (2 ** 31, 0), (1234, 4))]})
    print(json.dumps(out))
else:
    x = np.load(sys.argv[2])[sys.argv[3]].astype("float32")
    k, nep, seeds, handover = int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), bool(int(sys.argv[7]))
    res = []
    for s in range(seeds):
        em = NumpyEmeans(x.shape[1], k, nepochs=nep, seed=s, closing_handover=handover)
        em.train(x)
        dist, _ = em.assign(x)
        res.append(float(dist.mean(dtype="float64")))
    print(json.dumps({"mse": res, "recipe": {"batch": em.recipe["batch_size"], "alpha0": em.recipe["alpha0"]}}))
