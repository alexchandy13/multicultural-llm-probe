"""Which country does the model's state look like when none is named?

Fits the country-identity probe on NAMED prompts (country known), then applies
it to the NOCOUNTRY hidden states of held-out questions and reports which
country it predicts. Nocountry predictions are not scored as right/wrong: the
source country is not visible to the model there.

Predictions are compared with the model's own no-country pick, via
choice_countries. For that comparison the probe is restricted to the countries
on offer. The "shuffled" baseline gives each row another row's probe output,
so it keeps the probe's overall country preferences but breaks the per-question
link; agreement above it is question-specific.

Caveats: the probe must pick one of 16 countries and is applied off its
training distribution; options are visible, so they can drive predictions
(hence the split by whether a US option is present).

Rows where the country could not be stripped are excluded. Splits and CIs are
by question ID. Each layer is saved when done; rerunning skips saved layers.

    python -m probing.assumed_country_probe --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from probing.train_country_probe import RESULTS_ROOT, SEED, cache_dir, fit_layer, load_cache
from probing.train_probe import BEHAVIORAL_DIR, group_split

N_BOOT = 1000


def cluster_ci(values: np.ndarray, groups: np.ndarray, seed: int = SEED):
    """95% CI of the mean of `values`, resampling whole question IDs."""
    _, g = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(g, weights=values), np.bincount(g)
    idx = np.random.default_rng(seed).integers(0, len(counts), (N_BOOT, len(counts)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def load_behavior(model_size: str, mcqids: pd.Series, condition: str = "base") -> pd.DataFrame:
    raw = json.loads((BEHAVIORAL_DIR / f"blend_{condition}_{model_size}_nfs_nocountry_raw.json").read_text())
    rows = {}
    for p in raw["predictions"]:
        cc = p["choice_countries"]
        cc = json.loads(cc) if isinstance(cc, str) else cc
        rows[p["mcqid"]] = {"pick": cc.get(p["pred"]), "offered": set(cc.values())}
    return pd.DataFrame([rows[m] for m in mcqids])


def analyse(probs, classes, beh, qids, source) -> dict:
    preds = classes[probs.argmax(1)]
    offered = np.array([[c in o for c in classes] for o in beh["offered"]])
    us_offered = offered[:, list(classes).index("US")]
    out = {
        "n": len(probs),
        "mean_max_prob": float(probs.max(1).mean()),
        "pred_share": {c: float((preds == c).mean()) for c in classes},
        "mean_prob": dict(zip(classes, map(float, probs.mean(0)))),
        "pred_us_share_when_us_offered": float((preds[us_offered] == "US").mean()),
        "pred_us_share_when_us_not_offered": float((preds[~us_offered] == "US").mean()),
        "pred_is_an_offered_country": float(offered[np.arange(len(preds)), probs.argmax(1)].mean()),
        "pred_equals_source_country": float((preds == source).mean()),
    }
    # agreement with the model's pick, among rows whose pick maps to a country
    ok = np.isin(beh["pick"].values.astype(str), classes)
    pick = beh["pick"].values[ok]
    def agree(p):
        return (classes[np.where(offered[ok], p, -1).argmax(1)] == pick).astype(float)
    real = agree(probs[ok])
    rng = np.random.default_rng(SEED)
    shuf = np.mean([agree(probs[ok][rng.permutation(ok.sum())]) for _ in range(20)], axis=0)
    out["pick_agreement"] = {
        "n": int(ok.sum()),
        "probe": float(real.mean()), "probe_ci": cluster_ci(real, qids[ok]),
        "shuffled": float(shuf.mean()),
        "chance": float((1 / offered[ok].sum(1)).mean()),
        "gain_over_shuffled": float((real - shuf).mean()),
        "gain_ci": cluster_ci(real - shuf, qids[ok]),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--behavior-condition", default="base", choices=["base", "offshelf"],
                    help="Condition slug of the behavioral BLEnD nocountry file.")
    args = ap.parse_args()

    meta, named, _ = load_cache(cache_dir(args.model_size, None, "named"))
    meta_nc, nocountry, _ = load_cache(cache_dir(args.model_size, None, "nocountry"))
    assert (meta["mcqid"] == meta_nc["mcqid"]).all(), "named/nocountry caches are misaligned"
    meta["question_id"] = meta["mcqid"].str.rsplit("_", n=1).str[0]
    train, _, test = group_split(meta, args.seed, group_col="question_id")
    stripped = meta_nc["nocountry_applied"].astype(str).eq("True").values
    test = test[stripped[test]]

    y = meta["country"]
    qids, source = meta["question_id"].values[test], y.values[test]
    beh = load_behavior(args.model_size, meta["mcqid"].iloc[test], args.behavior_condition)

    out_dir = RESULTS_ROOT / f"{args.model_size}_assumed_country_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for L in range(len(named)):
        path = out_dir / f"layer_{L:02d}.json"
        if not path.exists():
            t = time.time()
            X = np.asarray(named[L], dtype=np.float32)
            scaler, clf = fit_layer(X[train], y.iloc[train], args.seed)
            named_acc = float((clf.predict(scaler.transform(X[test])) == source).mean())
            probs = clf.predict_proba(scaler.transform(np.asarray(nocountry[L], dtype=np.float32)[test]))
            np.savez_compressed(out_dir / f"layer_{L:02d}_probs.npz", probs=probs.astype(np.float32),
                                classes=clf.classes_.astype(str), mcqid=meta["mcqid"].values[test].astype(str))
            r = {"layer": L, "named_test_accuracy": named_acc, "n_iter": int(clf.n_iter_[0]),
                 **analyse(probs, clf.classes_.astype(str), beh, qids, source)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=2))
            os.replace(tmp, path)
            print(f"layer {L}: {time.time() - t:.0f}s, {r['n_iter']} iters", flush=True)
        results.append(json.loads(path.read_text()))

    pd.DataFrame([{
        "layer": r["layer"], "named_acc": r["named_test_accuracy"], "mean_max_prob": r["mean_max_prob"],
        "top3": " ".join(f"{c}:{s:.2f}" for c, s in sorted(r["pred_share"].items(), key=lambda x: -x[1])[:3]),
        "us": r["pred_share"]["US"], "uk": r["pred_share"]["UK"],
        "us_if_offered": r["pred_us_share_when_us_offered"],
        "us_if_not_offered": r["pred_us_share_when_us_not_offered"],
        "eq_source": r["pred_equals_source_country"],
        "agree": r["pick_agreement"]["probe"], "agree_shuffled": r["pick_agreement"]["shuffled"],
        "gain_lo": r["pick_agreement"]["gain_ci"][0], "gain_hi": r["pick_agreement"]["gain_ci"][1],
    } for r in results]).to_csv(out_dir / "by_layer.csv", index=False)

    picks, offered = beh["pick"].value_counts(), beh["offered"].explode().value_counts()
    pd.DataFrame({"picked": picks, "offered": offered}).fillna(0).assign(
        pick_rate_when_offered=lambda d: d["picked"] / d["offered"]).to_csv(out_dir / "behavior_picks.csv")
    print((out_dir / "by_layer.csv").read_text())
    print((out_dir / "behavior_picks.csv").read_text())
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
