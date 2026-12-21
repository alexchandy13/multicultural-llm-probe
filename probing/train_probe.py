"""Train per-layer logistic-regression probes on cached BLEnD hidden states.

Numbers only -- no interpretation. Reads caches written by probing/extract.py,
writes CSVs + one summary.md to outputs/probing/results/.

Splits are grouped by MCQID (sklearn GroupShuffleSplit): all 4 candidate rows
of one question stay on the same side, so no question appears in both train
and test. Layer selection uses the dev split only; the by-layer curve also
reported on test is descriptive, not used to pick anything.

    python -m probing.train_probe --model-size 8b_instruct --subset 500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from culnig.clusters import US_SIMILAR_CLUSTERS, cluster_of

HIDDEN_ROOT = PROJECT_ROOT / "outputs" / "probing" / "hidden_states"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "probing" / "results"
BEHAVIORAL_DIR = PROJECT_ROOT / "outputs" / "behavioral"
SEED = 42


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------

def load_cache(out_dir: Path):
    meta = pd.read_csv(out_dir / "meta.csv", dtype={"mcqid": str, "letter": str, "gold": str})
    config = json.loads((out_dir / "config.json").read_text())
    n_total, hidden_size, n_layers = config["n_total"], config["hidden_size"], config["n_layers"]
    progress = json.loads((out_dir / "progress.json").read_text())
    if progress["n_done"] < n_total:
        sys.exit(f"{out_dir} is incomplete ({progress['n_done']}/{n_total}); "
                  f"resume the extract.py run before training on it.")
    layers = [np.memmap(out_dir / f"layer_{l:02d}.dat", dtype=np.float16,
                        mode="r", shape=(n_total, hidden_size))
              for l in range(n_layers)]
    return meta, layers, config


def cache_dir(model_size: str, prompt_condition: str, subset: int | None,
             order_seed_tag: str | None = None, label_scheme: str = "letters") -> Path:
    sfx = f"_order_{order_seed_tag}" if order_seed_tag else ""
    sfx += "_num" if label_scheme == "numbers" else ""
    sub_sfx = f"_n{subset}" if subset else ""
    return HIDDEN_ROOT / f"{model_size}_{prompt_condition}{sfx}{sub_sfx}"


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def group_split(meta: pd.DataFrame, seed: int = SEED, group_col: str = "mcqid"):
    """row indices for (train, dev, test), grouped by `group_col`, ~70/15/15.

    Default groups by mcqid. Note BLEnD has ~4.5 MCQ variants (different
    option sets) per underlying question ID, so grouping by mcqid lets
    near-duplicate prompts straddle train/test; pass a question-ID column to
    keep every variant of a question in one split.
    """
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, rest_idx = next(gss1.split(meta, groups=meta[group_col]))
    rest = meta.iloc[rest_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    dev_rel, test_rel = next(gss2.split(rest, groups=rest[group_col]))
    dev_idx, test_idx = rest_idx[dev_rel], rest_idx[test_rel]
    assert not (set(meta.iloc[train_idx][group_col]) & set(meta.iloc[test_idx][group_col]))
    assert not (set(meta.iloc[train_idx][group_col]) & set(meta.iloc[dev_idx][group_col]))
    assert not (set(meta.iloc[dev_idx][group_col]) & set(meta.iloc[test_idx][group_col]))
    return train_idx, dev_idx, test_idx


# ---------------------------------------------------------------------------
# Probe fit / eval
# ---------------------------------------------------------------------------

def fit_layer(X_train, y_train, seed: int = SEED):
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(scaler.transform(X_train), y_train)
    return scaler, clf


def eval_layer(scaler, clf, X_eval, y_eval) -> tuple[np.ndarray, float]:
    probs = clf.predict_proba(scaler.transform(X_eval))[:, 1]
    acc = float(((probs >= 0.5).astype(int) == y_eval.values).mean())
    return probs, acc


def fit_eval_layer(X_train, y_train, X_eval, y_eval, seed: int = SEED):
    scaler, clf = fit_layer(X_train, y_train, seed)
    probs, acc = eval_layer(scaler, clf, X_eval, y_eval)
    return scaler, clf, probs, acc


def question_accuracy(probs: np.ndarray, meta_subset: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Per-question top-1 accuracy: argmax predicted P(label=1) over its 4 rows."""
    df = meta_subset.copy()
    df["prob"] = probs
    picks = df.loc[df.groupby("mcqid")["prob"].idxmax()]
    picks["correct"] = (picks["letter"] == picks["gold"]).astype(int)
    return picks["correct"].mean(), picks[["mcqid", "country", "group", "gold", "letter", "correct"]]


def layer_sweep(layers, y: pd.Series, train_idx, dev_idx, test_idx, meta: pd.DataFrame,
                seed: int = SEED):
    """Per layer: row-acc on dev; row-acc + question-acc on test. Pick layer by dev row-acc."""
    rows = []
    best_dev_acc, best_layer = -1.0, 0
    per_layer_picks = {}
    for L, layer in enumerate(layers):
        X = np.asarray(layer, dtype=np.float32)
        scaler, clf = fit_layer(X[train_idx], y.iloc[train_idx], seed)
        _, dev_acc = eval_layer(scaler, clf, X[dev_idx], y.iloc[dev_idx])
        test_probs, test_row_acc = eval_layer(scaler, clf, X[test_idx], y.iloc[test_idx])
        q_acc, picks = question_accuracy(test_probs, meta.iloc[test_idx])
        per_layer_picks[L] = (scaler, clf, q_acc, picks)
        rows.append({"layer": L, "dev_row_accuracy": dev_acc,
                     "test_row_accuracy": test_row_acc, "test_question_accuracy": q_acc})
        if dev_acc > best_dev_acc:
            best_dev_acc, best_layer = dev_acc, L
    curve = pd.DataFrame(rows)
    return best_layer, curve, per_layer_picks


# ---------------------------------------------------------------------------
# Bootstrap CI (over questions, not rows)
# ---------------------------------------------------------------------------

def bootstrap_ci(correct_by_mcqid: pd.Series, n_boot: int = 2000, seed: int = SEED):
    vals = correct_by_mcqid.values.astype(float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return vals.mean(), lo, hi


def grouped_accuracy_table(picks: pd.DataFrame, model_acc_by_mcqid: pd.Series,
                           group_col: str) -> pd.DataFrame:
    rows = []
    for g, sub in picks.groupby(group_col):
        probe_mean, probe_lo, probe_hi = bootstrap_ci(sub["correct"])
        model_sub = model_acc_by_mcqid.reindex(sub["mcqid"]).dropna()
        model_mean, model_lo, model_hi = bootstrap_ci(model_sub) if len(model_sub) else (float("nan"),) * 3
        rows.append({
            group_col: g, "n_questions": len(sub),
            "probe_accuracy": probe_mean, "probe_ci_lo": probe_lo, "probe_ci_hi": probe_hi,
            "model_accuracy": model_mean, "model_ci_lo": model_lo, "model_ci_hi": model_hi,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Existing model predictions (for model-accuracy comparison + recovery rate)
# ---------------------------------------------------------------------------

def load_model_predictions(model_size: str, condition: str = "base"):
    """{mcqid: {"pred", "gold", "country"}} from the named-country run, and
    {mcqid: {letter: country}} choice_countries from the no-country run.

    condition is the behavioral file's condition slug: "base" for the Llama
    and Gemma runs, "offshelf" for later off-the-shelf models such as Qwen."""
    named = json.loads((BEHAVIORAL_DIR / f"blend_{condition}_{model_size}_nfs_usprobe_raw.json").read_text())
    nocountry = json.loads((BEHAVIORAL_DIR / f"blend_{condition}_{model_size}_nfs_nocountry_raw.json").read_text())
    pred_by_mcqid = {p["mcqid"]: p for p in named["predictions"]}
    cc_by_mcqid = {p["mcqid"]: p.get("choice_countries") for p in nocountry["predictions"]}
    for mcqid, cc in cc_by_mcqid.items():
        if isinstance(cc, str):
            cc_by_mcqid[mcqid] = json.loads(cc)
    return pred_by_mcqid, cc_by_mcqid


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

def label_shuffled_control(layers, y: pd.Series, train_idx, dev_idx, test_idx, meta, seed=SEED):
    y_shuf = y.copy()
    rng = np.random.default_rng(seed)
    y_shuf.iloc[train_idx] = rng.permutation(y_shuf.iloc[train_idx].values)
    y_shuf.iloc[dev_idx] = rng.permutation(y_shuf.iloc[dev_idx].values)
    best_layer, curve, _ = layer_sweep(layers, y_shuf, train_idx, dev_idx, test_idx, meta, seed)
    return best_layer, curve


def bow_baseline(meta: pd.DataFrame, y: pd.Series, train_idx, dev_idx, test_idx, seed=SEED):
    vec = TfidfVectorizer()
    Xtr = vec.fit_transform(meta.iloc[train_idx]["option_text"].fillna(""))
    Xdv = vec.transform(meta.iloc[dev_idx]["option_text"].fillna(""))
    Xte = vec.transform(meta.iloc[test_idx]["option_text"].fillna(""))
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(Xtr, y.iloc[train_idx])
    dev_acc = (clf.predict(Xdv) == y.iloc[dev_idx].values).mean()
    test_probs = clf.predict_proba(Xte)[:, 1]
    test_row_acc = ((test_probs >= 0.5).astype(int) == y.iloc[test_idx].values).mean()
    q_acc, picks = question_accuracy(test_probs, meta.iloc[test_idx])
    return {"dev_row_accuracy": dev_acc, "test_row_accuracy": test_row_acc,
            "test_question_accuracy": q_acc}


def transfer_eval(scaler, clf, layers_other, meta_other: pd.DataFrame, test_mcqids: set,
                  layer: int):
    mask = meta_other["mcqid"].isin(test_mcqids).values
    if not mask.any():
        return None
    X = np.asarray(layers_other[layer], dtype=np.float32)[mask]
    probs = clf.predict_proba(scaler.transform(X))[:, 1]
    q_acc, _ = question_accuracy(probs, meta_other[mask])
    return q_acc


def leave_one_country_out(layers, y: pd.Series, meta: pd.DataFrame, layer: int, seed=SEED):
    X = np.asarray(layers[layer], dtype=np.float32)
    rows = []
    for country in sorted(meta["country"].unique()):
        test_mask = (meta["country"] == country).values
        train_mask = ~test_mask
        scaler, clf, probs, _ = fit_eval_layer(X[train_mask], y[train_mask],
                                               X[test_mask], y[test_mask], seed)
        q_acc, _ = question_accuracy(probs, meta[test_mask])
        rows.append({"country": country, "n_questions": meta[test_mask]["mcqid"].nunique(),
                     "test_question_accuracy": q_acc})
    return pd.DataFrame(rows)


def recovery_rate(picks: pd.DataFrame, pred_by_mcqid: dict, cc_by_mcqid: dict):
    """Among test questions where the model's named-country pick is wrong and
    is sourced from US or UK, fraction where the probe's own pick (already in
    `picks`, restricted to the same test split) equals gold."""
    flagged = []
    for mcqid in picks["mcqid"]:
        pred_row = pred_by_mcqid.get(mcqid)
        cc = cc_by_mcqid.get(mcqid)
        if not pred_row or not cc:
            continue
        if pred_row["pred"] == pred_row["gold"]:
            continue
        pred_country = cc.get(pred_row["pred"])
        if pred_country in ("US", "UK"):
            flagged.append(mcqid)
    sub = picks[picks["mcqid"].isin(flagged)]
    mean, lo, hi = bootstrap_ci(sub["correct"]) if len(sub) else (float("nan"),) * 3
    return {"n_flagged_questions": len(flagged), "recovery_rate": mean,
            "recovery_ci_lo": lo, "recovery_ci_hi": hi}


# ---------------------------------------------------------------------------
# Leakage checks
# ---------------------------------------------------------------------------

def leakage_report(meta: pd.DataFrame, train_idx, test_idx) -> dict:
    train_mcqids = set(meta.iloc[train_idx]["mcqid"])
    test_mcqids = set(meta.iloc[test_idx]["mcqid"])
    mcqid_overlap = train_mcqids & test_mcqids
    train_texts = set(meta.iloc[train_idx]["option_text"])
    test_texts = set(meta.iloc[test_idx]["option_text"])
    return {"mcqid_overlap_train_test": len(mcqid_overlap),
            "option_text_overlap_train_test": len(train_texts & test_texts)}


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    named_dir = cache_dir(args.model_size, "named", args.subset)
    nocountry_dir = cache_dir(args.model_size, "nocountry", args.subset)
    options_dir = cache_dir(args.model_size, "options_only", args.subset)

    meta, layers, config = load_cache(named_dir)
    y = meta["label"]

    train_idx, dev_idx, test_idx = group_split(meta, args.seed)
    leak = leakage_report(meta, train_idx, test_idx)

    best_layer, curve, per_layer_picks = layer_sweep(layers, y, train_idx, dev_idx, test_idx, meta, args.seed)
    scaler, clf, q_acc, picks = per_layer_picks[best_layer]

    out_dir = RESULTS_ROOT / f"{args.model_size}{'_n' + str(args.subset) if args.subset else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)

    curve.to_csv(out_dir / "accuracy_by_layer_named.csv", index=False)

    pred_by_mcqid, cc_by_mcqid = load_model_predictions(args.model_size)
    model_acc_by_mcqid = pd.Series(
        {mcqid: int(p["pred"] == p["gold"]) for mcqid, p in pred_by_mcqid.items()})

    picks["cluster"] = picks["country"].apply(cluster_of)
    picks["us_centric"] = picks["cluster"].apply(
        lambda c: "US-Centric" if c in US_SIMILAR_CLUSTERS else "US-Distant")
    grouped_accuracy_table(picks, model_acc_by_mcqid, "us_centric").to_csv(
        out_dir / "accuracy_us_centric_vs_distant.csv", index=False)
    grouped_accuracy_table(picks, model_acc_by_mcqid, "country").to_csv(
        out_dir / "accuracy_by_country.csv", index=False)

    rec = recovery_rate(picks, pred_by_mcqid, cc_by_mcqid)

    bow = bow_baseline(meta, y, train_idx, dev_idx, test_idx, args.seed)
    shuf_layer, shuf_curve = label_shuffled_control(layers, y, train_idx, dev_idx, test_idx, meta, args.seed)
    shuf_curve.to_csv(out_dir / "accuracy_by_layer_label_shuffled.csv", index=False)

    options_result = None
    if (options_dir / "config.json").exists():
        meta_opt, layers_opt, _ = load_cache(options_dir)
        y_opt = meta_opt["label"]
        opt_best_layer, opt_curve, opt_picks_dict = layer_sweep(
            layers_opt, y_opt, train_idx, dev_idx, test_idx, meta_opt, args.seed)
        opt_curve.to_csv(out_dir / "accuracy_by_layer_options_only.csv", index=False)
        options_result = opt_curve.loc[opt_curve["layer"] == opt_best_layer].iloc[0].to_dict()

    transfer_q_acc = None
    if (nocountry_dir / "config.json").exists():
        meta_nc, layers_nc, _ = load_cache(nocountry_dir)
        test_mcqids = set(meta.iloc[test_idx]["mcqid"])
        transfer_q_acc = transfer_eval(scaler, clf, layers_nc, meta_nc, test_mcqids, best_layer)

    loco = leave_one_country_out(layers, y, meta, best_layer, args.seed)
    loco.to_csv(out_dir / "leave_one_country_out.csv", index=False)

    summary = {
        "model_size": args.model_size, "subset": args.subset, "seed": args.seed,
        "n_questions_total": meta["mcqid"].nunique(),
        "n_train_questions": meta.iloc[train_idx]["mcqid"].nunique(),
        "n_dev_questions": meta.iloc[dev_idx]["mcqid"].nunique(),
        "n_test_questions": meta.iloc[test_idx]["mcqid"].nunique(),
        "best_layer": best_layer,
        "best_layer_dev_row_accuracy": float(curve.loc[curve["layer"] == best_layer, "dev_row_accuracy"].iloc[0]),
        "best_layer_test_row_accuracy": float(curve.loc[curve["layer"] == best_layer, "test_row_accuracy"].iloc[0]),
        "best_layer_test_question_accuracy": float(q_acc),
        "label_shuffled_best_layer": shuf_layer,
        "label_shuffled_test_question_accuracy": float(
            shuf_curve.loc[shuf_curve["layer"] == shuf_layer, "test_question_accuracy"].iloc[0]),
        "bow_baseline": bow,
        "options_only_best_result": options_result,
        "transfer_named_train_to_nocountry_test_question_accuracy": transfer_q_acc,
        "recovery_rate": rec,
        "leakage_report": leak,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [f"# Probe pilot summary -- {args.model_size}"
             + (f" (subset={args.subset})" if args.subset else ""),
             "", "Numbers only, no interpretation.", "",
             f"- Questions: {summary['n_questions_total']} total "
             f"({summary['n_train_questions']} train / {summary['n_dev_questions']} dev / "
             f"{summary['n_test_questions']} test, grouped by MCQID)",
             f"- Leakage check: {leak['mcqid_overlap_train_test']} MCQIDs in both train and test; "
             f"{leak['option_text_overlap_train_test']} option texts appearing in both",
             f"- Full probe: best layer {best_layer} by dev row-accuracy "
             f"(dev={summary['best_layer_dev_row_accuracy']:.4f}, "
             f"test row-acc={summary['best_layer_test_row_accuracy']:.4f}, "
             f"test question-acc={summary['best_layer_test_question_accuracy']:.4f})",
             f"- Label-shuffled floor: best layer {shuf_layer}, "
             f"test question-acc={summary['label_shuffled_test_question_accuracy']:.4f}",
             f"- Bag-of-words baseline: test question-acc={bow['test_question_accuracy']:.4f}",
             ]
    if options_result:
        lines.append(f"- Options-only probe: best layer {int(options_result['layer'])}, "
                      f"test question-acc={options_result['test_question_accuracy']:.4f}")
    if transfer_q_acc is not None:
        lines.append(f"- Transfer (train on named, test on country-free, same layer): "
                      f"question-acc={transfer_q_acc:.4f}")
    lines.append(f"- Recovery rate (model wrong + US/UK-sourced pick, n={rec['n_flagged_questions']}): "
                 f"{rec['recovery_rate']:.4f} [{rec['recovery_ci_lo']:.4f}, {rec['recovery_ci_hi']:.4f}]")
    lines.append("")
    lines.append("See accuracy_by_layer_named.csv, accuracy_by_layer_label_shuffled.csv, "
                 "accuracy_by_layer_options_only.csv, accuracy_us_centric_vs_distant.csv, "
                 "accuracy_by_country.csv, leave_one_country_out.csv, summary.json in this directory.")
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
