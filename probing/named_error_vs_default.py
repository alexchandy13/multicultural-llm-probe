"""Are named-country errors more common on questions whose no-country state reads as US?

For each held-out BLEnD MCQ row from a non-US/UK country (exact-prompt
caches, see exact_prompt_probe.py):
  outcome    the model's answer with the country named: correct / wrong /
             wrong with a US-UK-sourced pick (from the same forward pass)
  predictor  the named-trained country probe applied to the SAME question
             with the country removed:
               mcq    with the same options shown
               qonly  question only, no options (one state per question ID,
                      so it cannot reflect the option set)
             us_default = probe's top country is US; p_us = its US probability
  baseline   the model's own no-country pick is the US/UK option

Reports, per layer: error rate when the no-country state reads US vs not, and
the difference with a 95% CI resampling question IDs; the same within each
country (weighted average, so country difficulty cannot drive it); AUC of
p_us for predicting an error; and whether the probe adds anything over the
behavioural baseline (difference within each baseline stratum). The US/UK-pick
outcome is computed only on rows that offer a US or UK option.

    python -m probing.named_error_vs_default --model-size 8b_instruct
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

from evaluate.eval_blend import CHOICES
from probing.assumed_country_probe import cluster_ci
from probing.train_country_probe import HIDDEN_ROOT, RESULTS_ROOT, SEED, fit_layer
from probing.train_probe import group_split

LAYERS = [4, 8, 12, 16, 20, 24, 28, 32]


def diff_ci(v: np.ndarray, a: np.ndarray, b: np.ndarray, qid: np.ndarray, n_boot: int = 2000) -> list[float]:
    """95% CI of mean(v|a) - mean(v|b), resampling question IDs (whole clusters)."""
    _, g = np.unique(qid, return_inverse=True)
    k = g.max() + 1
    sa, na = np.bincount(g, v * a, k), np.bincount(g, a.astype(float), k)
    sb, nb = np.bincount(g, v * b, k), np.bincount(g, b.astype(float), k)
    idx = np.random.default_rng(SEED).integers(0, k, (n_boot, k))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    d = d[np.isfinite(d)]
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def auc(score: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score)) if 0 < y.mean() < 1 else float("nan")


def diff_stats(flag: np.ndarray, out: np.ndarray, qid: np.ndarray, strata: np.ndarray | None = None) -> dict:
    """rate(out | flag) - rate(out | ~flag), optionally averaged within strata."""
    r = {"n_flag": int(flag.sum()), "n_not": int((~flag).sum())}
    if flag.sum() == 0 or (~flag).sum() == 0:
        return r
    r["rate_flag"], r["rate_not"] = float(out[flag].mean()), float(out[~flag].mean())
    r["diff"] = r["rate_flag"] - r["rate_not"]
    r["diff_ci"] = diff_ci(out, flag, ~flag, qid)
    if strata is not None:
        ds, ws = [], []
        for s in np.unique(strata):
            m = strata == s
            if flag[m].any() and (~flag[m]).any():
                ds.append(out[m & flag].mean() - out[m & ~flag].mean())
                ws.append(min(flag[m].sum(), (~flag[m]).sum()))
        r["within_strata_diff"] = float(np.average(ds, weights=ws)) if ds else None
        r["n_strata_used"] = len(ds)
    return r


def strata_compare(us_def, p_us, groups: dict, qid, country) -> list[dict]:
    """No-country US reading within each named-outcome group, vs. the correct group."""
    ref = groups["correct"]
    out = []
    for g, m in groups.items():
        row = {"group": g, "n": int(m.sum()), "us_share": float(us_def[m].mean()), "mean_p_us": float(p_us[m].mean())}
        if g != "correct":
            for name, v in [("us_share", us_def.astype(float)), ("mean_p_us", p_us)]:
                row[f"{name}_diff_vs_correct"] = float(v[m].mean() - v[ref].mean())
                row[f"{name}_diff_ci"] = diff_ci(v, m, ref, qid)
                ds, ws = [], []
                for c in np.unique(country):
                    mc, rc = m & (country == c), ref & (country == c)
                    if mc.any() and rc.any():
                        ds.append(v[mc].mean() - v[rc].mean())
                        ws.append(min(mc.sum(), rc.sum()))
                row[f"{name}_diff_within_country"] = float(np.average(ds, weights=ws)) if ds else None
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=LAYERS)
    args = ap.parse_args()

    hs = HIDDEN_ROOT / f"{args.model_size}_exact_prompt"
    cfg = json.loads((hs / "config.json").read_text())
    items = pd.read_csv(hs / "items.csv", keep_default_na=False)
    items["applied"] = items["applied"].astype(str).eq("True")
    lp = np.array(np.memmap(hs / "letter_logprobs.dat", dtype=np.float32, mode="r", shape=(cfg["n"], 4)))
    picks = np.array(CHOICES)[lp.argmax(1)]

    named = np.where(items.cond == "named")[0]
    meta = items.iloc[named].reset_index(drop=True)
    train, _, _ = group_split(meta, SEED, group_col="question_id")
    y = meta.country.values

    # held-out rows: named row + its no-country row (same mcqid) + the question's qonly state
    nc = items[(items.cond == "nocountry_mcq") & items.applied & ~items.country.isin(["US", "UK"])]
    named_row = dict(zip(items.mcqid[named], named))
    qonly_row = {q: i for q, i in zip(items.question_id[items.cond == "nocountry_qonly"],
                                      np.where(items.cond == "nocountry_qonly")[0])}
    nc = nc[nc.question_id.isin(qonly_row)]
    i_nc = nc.index.values
    i_named = np.array([named_row[m] for m in nc.mcqid])
    i_q = np.array([qonly_row[q] for q in nc.question_id])
    ccs = [json.loads(c) for c in nc.cc]
    gold = nc.gold.values
    pick_named = picks[i_named]
    wrong = pick_named != gold
    pick_country = np.array([c.get(p) for c, p in zip(ccs, pick_named)])
    usuk_offered = np.array([bool({"US", "UK"} & set(c.values())) for c in ccs])
    wrong_usuk = wrong & np.isin(pick_country, ["US", "UK"])
    nc_pick_usuk = np.isin(np.array([c.get(p) for c, p in zip(ccs, picks[i_nc])]), ["US", "UK"])
    qid, country = nc.question_id.values, nc.country.values

    out_dir = RESULTS_ROOT / f"{args.model_size}_named_error_vs_default"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = {"n_rows": int(len(nc)), "n_questions": int(nc.question_id.nunique()),
            "named_error_rate": float(wrong.mean()),
            "named_wrong_usuk_rate_when_offered": float(wrong_usuk[usuk_offered].mean()),
            "behaviour_baseline": {
                "error": diff_stats(nc_pick_usuk, wrong.astype(float), qid, country),
                "wrong_usuk": diff_stats(nc_pick_usuk[usuk_offered], wrong_usuk[usuk_offered].astype(float),
                                         qid[usuk_offered], country[usuk_offered])}}
    print(json.dumps(base, indent=1), flush=True)

    groups = {"correct": ~wrong, "wrong": wrong, "wrong_non_us_uk": wrong & ~wrong_usuk, "wrong_us_uk": wrong_usuk}
    rows, srows, report = [], [], {"base": base, "layers": {}}
    for L in args.layers:
        X = np.memmap(hs / f"layer_{L:02d}.dat", dtype=np.float16, mode="r", shape=(cfg["n"], cfg["hidden_size"]))
        scaler, clf = fit_layer(np.asarray(X[named[train]], np.float32), y[train], SEED)
        us = list(clf.classes_).index("US")
        rL = {}
        for src, idx in [("mcq", i_nc), ("qonly", i_q)]:
            P = clf.predict_proba(scaler.transform(np.asarray(X[idx], np.float32)))
            us_def, p_us = P.argmax(1) == us, P[:, us]
            o = usuk_offered
            rL[src] = {
                "us_default_share": float(us_def.mean()),
                "error": diff_stats(us_def, wrong.astype(float), qid, country),
                "wrong_usuk": diff_stats(us_def[o], wrong_usuk[o].astype(float), qid[o], country[o]),
                "auc_p_us_error": auc(p_us, wrong.astype(int)),
                "auc_p_us_wrong_usuk": auc(p_us[o], wrong_usuk[o].astype(int)),
                # does the probe add anything once the model's own no-country pick is known?
                "error_within_behaviour": diff_stats(us_def, wrong.astype(float), qid, nc_pick_usuk.astype(int)),
            }
            for sr in strata_compare(us_def, p_us, groups, qid, country):
                srows.append({"layer": L, "predictor": src, **sr})
            v = rL[src]
            rows.append({"layer": L, "predictor": src, "us_default_share": v["us_default_share"],
                         "err_if_us": v["error"].get("rate_flag"), "err_if_not": v["error"].get("rate_not"),
                         "err_diff": v["error"].get("diff"), "err_diff_ci": v["error"].get("diff_ci"),
                         "err_diff_within_country": v["error"].get("within_strata_diff"),
                         "usuk_if_us": v["wrong_usuk"].get("rate_flag"), "usuk_if_not": v["wrong_usuk"].get("rate_not"),
                         "usuk_diff": v["wrong_usuk"].get("diff"), "usuk_diff_ci": v["wrong_usuk"].get("diff_ci"),
                         "usuk_diff_within_country": v["wrong_usuk"].get("within_strata_diff"),
                         "auc_err": v["auc_p_us_error"], "auc_usuk": v["auc_p_us_wrong_usuk"],
                         "err_diff_within_behaviour": v["error_within_behaviour"].get("within_strata_diff")})
        report["layers"][L] = rL
        print(f"layer {L} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "by_layer.csv", index=False)
    sdf = pd.DataFrame(srows)
    sdf.to_csv(out_dir / "us_reading_by_named_outcome.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(sdf.round(3).to_string(index=False))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
