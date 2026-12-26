"""Why does the country probe call culture-free (MMLU) prompts "US"?

Uses the exact-prompt caches from exact_prompt_probe.py (same prompts, same
split, same probe). For each layer and model it asks whether the MMLU "US"
readout reflects the model's geometry or the probe extrapolating off its
training distribution:

  readout       probe's US share on MMLU (replicates exact_prompt_probe)
  class_counts  training rows per country, and the probe's intercepts
  at_mean       class the probe gives the training mean (standardised 0)
  shift         MMLU's mean offset from the training data, in standard
                units; its size vs. the spread of named test prompts, and
                which class's weights align with it (w_c . delta)
  scale         share of MMLU rows still called US after shrinking each
                state toward the training mean (z -> a*z); if US survives
                only at large a, it is driven by how far off-distribution
                the state is, not by its direction
  centroids     probe-free: nearest named-country centroid (raw, and after
                standardising), cosine to centroids around the global mean
  us_centrality distance of each country centroid from the global mean of
                named prompts: is US the least distinctive country?
  other_clf     US share under nearest-centroid, shrinkage LDA, and a much
                more regularised logistic probe (C=0.001)

    python -m probing.diagnose_default_class --model-size qwen35_instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from probing.train_country_probe import HIDDEN_ROOT, RESULTS_ROOT, SEED, fit_layer
from probing.train_probe import group_split

LAYERS = [4, 8, 16, 24, 32]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=LAYERS)
    args = ap.parse_args()
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression

    hs = HIDDEN_ROOT / f"{args.model_size}_exact_prompt"
    cfg = json.loads((hs / "config.json").read_text())
    items = pd.read_csv(hs / "items.csv", keep_default_na=False, usecols=["cond", "mcqid", "country"])
    named = np.where(items.cond == "named")[0]
    meta = items.iloc[named].copy()
    meta["question_id"] = meta.mcqid.str.rsplit("_", n=1).str[0]
    train, _, test = group_split(meta.reset_index(drop=True), SEED, group_col="question_id")
    y = meta.country.values
    sets = {c: np.where(items.cond == c)[0] for c in ["mmlu", "nocountry_qonly", "nocountry_mcq"]}

    out_dir = RESULTS_ROOT / f"{args.model_size}_diagnose_default_class"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for L in args.layers:
        X = np.memmap(hs / f"layer_{L:02d}.dat", dtype=np.float16, mode="r", shape=(cfg["n"], cfg["hidden_size"]))
        Xtr = np.asarray(X[named[train]], np.float32)
        Xte = np.asarray(X[named[test]], np.float32)
        scaler, clf = fit_layer(Xtr, y[train], SEED)
        classes = clf.classes_.astype(str)
        us = list(classes).index("US")
        W, b = clf.coef_, clf.intercept_
        r = {"layer": L}

        def share_us(Z):  # Z already standardised
            return float(((Z @ W.T + b).argmax(1) == us).mean())

        Zte = scaler.transform(Xte)
        r["test_acc"] = float((classes[(Zte @ W.T + b).argmax(1)] == y[test]).mean())
        counts = pd.Series(y[train]).value_counts()
        r["class_counts"] = {c: int(counts[c]) for c in classes}
        r["intercepts"] = dict(zip(classes, map(float, b)))
        r["at_mean"] = classes[int(b.argmax())]

        for name, idx in sets.items():
            Z = scaler.transform(np.asarray(X[idx], np.float32))
            d = {"n": len(idx), "us_share": share_us(Z)}
            delta = Z.mean(0)
            d["shift_norm"] = float(np.linalg.norm(delta))
            d["mean_row_norm"] = float(np.linalg.norm(Z, axis=1).mean())
            d["named_test_mean_row_norm"] = float(np.linalg.norm(Zte, axis=1).mean())
            align = W @ delta
            d["shift_alignment_top3"] = [(classes[i], float(align[i])) for i in np.argsort(-align)[:3]]
            d["shift_alignment_us_rank"] = int((align > align[us]).sum()) + 1
            d["scale_us_share"] = {a: share_us(a * Z) for a in [0.0, 0.25, 0.5, 0.75, 1.0]}
            d["mean_shift_only_pred"] = classes[int((delta @ W.T + b).argmax())]
            d["residual_only_us_share"] = share_us(Z - delta)  # each row minus the shared offset
            # probe-free geometry
            cent_raw = np.stack([Xtr[y[train] == c].mean(0) for c in classes])
            Xr = np.asarray(X[idx], np.float32)
            dist = (Xr ** 2).sum(1, keepdims=True) - 2 * Xr @ cent_raw.T + (cent_raw ** 2).sum(1)
            d["nearest_centroid_raw"] = pd.Series(classes[dist.argmin(1)]).value_counts(normalize=True).head(4).round(3).to_dict()
            cent_z = scaler.transform(cent_raw)
            dz = (Z ** 2).sum(1, keepdims=True) - 2 * Z @ cent_z.T + (cent_z ** 2).sum(1)
            d["nearest_centroid_std"] = pd.Series(classes[dz.argmin(1)]).value_counts(normalize=True).head(4).round(3).to_dict()
            mu = Xtr.mean(0)
            Cc, Rc = cent_raw - mu, Xr - mu
            cos = (Rc @ Cc.T) / (np.linalg.norm(Rc, axis=1, keepdims=True) * np.linalg.norm(Cc, axis=1) + 1e-8)
            d["max_cos_centroid"] = pd.Series(classes[cos.argmax(1)]).value_counts(normalize=True).head(4).round(3).to_dict()
            r[name] = d

        cent_raw = np.stack([Xtr[y[train] == c].mean(0) for c in classes])
        dmu = np.linalg.norm(cent_raw - Xtr.mean(0), axis=1)
        r["centroid_dist_from_global_mean"] = dict(sorted(zip(classes, map(float, dmu)), key=lambda x: x[1]))
        r["us_centrality_rank"] = int((dmu < dmu[us]).sum()) + 1  # 1 = closest to the global mean

        Zm = scaler.transform(np.asarray(X[sets["mmlu"]], np.float32))
        Xm = np.asarray(X[sets["mmlu"]], np.float32)
        other = {}
        strong = LogisticRegression(C=0.001, max_iter=2000, random_state=SEED).fit(scaler.transform(Xtr), y[train])
        other["logreg_C0.001"] = float((strong.predict(Zm) == "US").mean())
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xtr, y[train])
        other["lda_shrinkage"] = float((lda.predict(Xm) == "US").mean())
        other["lda_test_acc"] = float((lda.predict(Xte) == y[test]).mean())
        other["nearest_centroid_raw"] = r["mmlu"]["nearest_centroid_raw"].get("US", 0.0)
        r["mmlu_us_share_other_classifiers"] = other
        report[L] = r
        print(f"layer {L}: mmlu US {r['mmlu']['us_share']:.3f}; at_mean={r['at_mean']}; "
              f"shift-only pred={r['mmlu']['mean_shift_only_pred']}; residual-only US={r['mmlu']['residual_only_us_share']:.3f}; "
              f"nearest centroid {r['mmlu']['nearest_centroid_raw']}; US centrality rank {r['us_centrality_rank']}; "
              f"other clfs {other}", flush=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {out_dir}/report.json")


if __name__ == "__main__":
    main()
