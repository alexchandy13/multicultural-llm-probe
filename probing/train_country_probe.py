"""Country-identity probe: does the hidden state at "Answer:" (named
condition, base prompt, no candidate appended) still linearly encode which
country was named -- and does that survive when the model's own
named-condition answer is wrong and the wrong pick is US/UK-sourced?

Reads the cache written by probing/extract_country_probe.py. Labels are the
question's own named country (multiclass), not correctness-for-candidate
like probing/train_probe.py.

Stratifies test-split probe performance, per layer, by the model's NAMED-
condition behavioral outcome (joined by mcqid against the existing
behavioral JSON, same join train_probe.py's recovery_rate() uses):
  - correct:          named_pred == gold
  - wrong_non_us_uk:   named_pred != gold, wrong pick not US/UK-sourced
  - wrong_us_uk:       named_pred != gold, wrong pick US/UK-sourced

If probe accuracy (and mean P(true country)) in wrong_us_uk holds up the same
as in correct, the country representation is intact and the bias lives in
the decision step ("override"). If it drops specifically in wrong_us_uk,
the representation itself degrades ("representation loss").

--prompt-condition nocountry trains on the country-stripped cache instead
(control: country identity decodable without the name). Strata still come
from the NAMED-condition behavioral outcome, so the same questions fall in
the same strata in both conditions.

Numbers only -- no interpretation.

    python -m probing.train_country_probe --model-size 8b_instruct --subset 500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from probing.train_probe import bootstrap_ci, group_split, load_model_predictions

HIDDEN_ROOT = PROJECT_ROOT / "outputs" / "probing" / "hidden_states"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "probing" / "results"
SEED = 42

STRATA = ["correct", "wrong_non_us_uk", "wrong_us_uk"]
STRATA_LABELS = {"correct": "correct", "wrong_non_us_uk": "wrong, non-US/UK pick",
                  "wrong_us_uk": "wrong, US/UK-sourced pick"}


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------

def cache_dir(model_size: str, subset: int | None, condition: str = "named") -> Path:
    sub_sfx = f"_n{subset}" if subset else ""
    return HIDDEN_ROOT / f"{model_size}_{condition}_country_identity{sub_sfx}"


def load_cache(out_dir: Path):
    meta = pd.read_csv(out_dir / "meta.csv", dtype={"mcqid": str, "country": str, "gold": str})
    config = json.loads((out_dir / "config.json").read_text())
    n_total, hidden_size, n_layers = config["n_total"], config["hidden_size"], config["n_layers"]
    progress = json.loads((out_dir / "progress.json").read_text())
    if progress["n_done"] < n_total:
        sys.exit(f"{out_dir} is incomplete ({progress['n_done']}/{n_total}); "
                  f"resume the extract_country_probe.py run before training on it.")
    layers = [np.memmap(out_dir / f"layer_{l:02d}.dat", dtype=np.float16,
                        mode="r", shape=(n_total, hidden_size))
              for l in range(n_layers)]
    return meta, layers, config


# ---------------------------------------------------------------------------
# Probe fit / eval (multiclass)
# ---------------------------------------------------------------------------

def fit_layer(X_train, y_train, seed: int = SEED):
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(scaler.transform(X_train), y_train)
    return scaler, clf


def eval_layer(scaler, clf, X_eval, y_eval):
    probs = clf.predict_proba(scaler.transform(X_eval))
    preds = clf.classes_[probs.argmax(axis=1)]
    acc = float((preds == y_eval.values).mean())
    return preds, probs, acc


# ---------------------------------------------------------------------------
# Behavioral join
# ---------------------------------------------------------------------------

def behavioral_stratum(mcqid: str, pred_by_mcqid: dict, cc_by_mcqid: dict) -> str:
    p = pred_by_mcqid.get(mcqid)
    if p is None:
        return "unknown"
    if p["pred"] == p["gold"]:
        return "correct"
    cc = cc_by_mcqid.get(mcqid) or {}
    pred_country = cc.get(p["pred"])
    return "wrong_us_uk" if pred_country in ("US", "UK") else "wrong_non_us_uk"


# ---------------------------------------------------------------------------
# Layer sweep + stratified breakdown (single pass, one fit per layer)
# ---------------------------------------------------------------------------

def full_layer_sweep(layers, y: pd.Series, train_idx, dev_idx, test_idx,
                     strata: pd.Series, seed: int = SEED):
    y_test = y.iloc[test_idx].reset_index(drop=True)

    curve_rows, strat_rows = [], []
    best_dev_acc, best_layer = -1.0, 0
    per_layer_test = {}

    for L, layer in enumerate(layers):
        X = np.asarray(layer, dtype=np.float32)
        scaler, clf = fit_layer(X[train_idx], y.iloc[train_idx], seed)
        _, _, dev_acc = eval_layer(scaler, clf, X[dev_idx], y.iloc[dev_idx])
        test_preds, test_probs, test_acc = eval_layer(scaler, clf, X[test_idx], y.iloc[test_idx])
        per_layer_test[L] = (scaler, clf, test_preds, test_probs)

        curve_rows.append({"layer": L, "dev_accuracy": dev_acc, "test_accuracy": test_acc})
        if dev_acc > best_dev_acc:
            best_dev_acc, best_layer = dev_acc, L

        class_idx = {c: i for i, c in enumerate(clf.classes_)}
        correct = (test_preds == y_test.values)
        p_true = test_probs[np.arange(len(y_test)), [class_idx[c] for c in y_test.values]]
        p_us = test_probs[:, class_idx["US"]] if "US" in class_idx else np.full(len(y_test), np.nan)
        p_uk = test_probs[:, class_idx["UK"]] if "UK" in class_idx else np.full(len(y_test), np.nan)

        row = {"layer": L}
        for stratum in STRATA:
            mask = (strata.values == stratum)
            n = int(mask.sum())
            row[f"{stratum}_n"] = n
            row[f"{stratum}_accuracy"] = float(correct[mask].mean()) if n else float("nan")
            row[f"{stratum}_mean_p_true"] = float(p_true[mask].mean()) if n else float("nan")
            row[f"{stratum}_mean_p_us"] = float(np.nanmean(p_us[mask])) if n else float("nan")
            row[f"{stratum}_mean_p_uk"] = float(np.nanmean(p_uk[mask])) if n else float("nan")
        strat_rows.append(row)

    curve = pd.DataFrame(curve_rows)
    strat_table = pd.DataFrame(strat_rows)
    return best_layer, curve, strat_table, per_layer_test


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--prompt-condition", default="named", choices=["named", "nocountry"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--behavior-condition", default="base", choices=["base", "offshelf"],
                    help="Condition slug of the behavioral BLEnD files used for strata.")
    args = ap.parse_args()

    cache = cache_dir(args.model_size, args.subset, args.prompt_condition)
    meta, layers, config = load_cache(cache)
    y = meta["country"]

    # Group by BLEnD question ID (MCQID minus its "_<n>" suffix, e.g. Al-en-01),
    # so every MCQ variant of a question template -- across all countries --
    # lands in one split. Grouping by mcqid alone leaks near-duplicates.
    meta["question_id"] = meta["mcqid"].str.rsplit("_", n=1).str[0]
    train_idx, dev_idx, test_idx = group_split(meta, args.seed, group_col="question_id")

    pred_by_mcqid, cc_by_mcqid = load_model_predictions(args.model_size, args.behavior_condition)
    test_meta = meta.iloc[test_idx].reset_index(drop=True)
    strata = test_meta["mcqid"].apply(lambda m: behavioral_stratum(m, pred_by_mcqid, cc_by_mcqid))

    best_layer, curve, strat_table, per_layer_test = full_layer_sweep(
        layers, y, train_idx, dev_idx, test_idx, strata, args.seed)

    cond_sfx = "" if args.prompt_condition == "named" else f"_{args.prompt_condition}"
    out_dir = RESULTS_ROOT / f"{args.model_size}{'_n' + str(args.subset) if args.subset else ''}{cond_sfx}_country_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out_dir / "accuracy_by_layer.csv", index=False)
    strat_table.to_csv(out_dir / "accuracy_by_layer_stratified.csv", index=False)

    _, _, best_preds, _ = per_layer_test[best_layer]
    y_test = y.iloc[test_idx].reset_index(drop=True)
    best_correct = pd.Series((best_preds == y_test.values).astype(int))

    strat_summary = {}
    for stratum in STRATA:
        mask = strata.values == stratum
        n = int(mask.sum())
        mean, lo, hi = bootstrap_ci(best_correct[mask]) if n else (float("nan"),) * 3
        strat_summary[stratum] = {"n": n, "accuracy": mean, "ci_lo": lo, "ci_hi": hi}

    summary = {
        "model_size": args.model_size, "prompt_condition": args.prompt_condition,
        "subset": args.subset, "seed": args.seed,
        "n_questions_total": int(meta["mcqid"].nunique()),
        "n_train": len(train_idx), "n_dev": len(dev_idx), "n_test": len(test_idx),
        "n_classes": int(y.nunique()),
        "split_grouped_by": "question_id",
        "n_question_ids": int(meta["question_id"].nunique()),
        "best_layer": best_layer,
        "best_layer_dev_accuracy": float(curve.loc[curve["layer"] == best_layer, "dev_accuracy"].iloc[0]),
        "best_layer_test_accuracy": float(curve.loc[curve["layer"] == best_layer, "test_accuracy"].iloc[0]),
        "stratified_at_best_layer": strat_summary,
        "n_unknown_stratum": int((strata.values == "unknown").sum()),
        "n_nocountry_applied": int(meta["nocountry_applied"].astype(str).eq("True").sum()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        f"# Country-identity probe -- {args.model_size}"
        + (f", {args.prompt_condition} prompts" if args.prompt_condition != "named" else "")
        + (f" (subset={args.subset})" if args.subset else ""),
        "", "Numbers only, no interpretation.", "",
        f"- {summary['n_questions_total']} questions, {summary['n_classes']}-way country label, "
        f"train/dev/test = {summary['n_train']}/{summary['n_dev']}/{summary['n_test']} "
        f"(grouped by question ID, {summary['n_question_ids']} IDs)",
        f"- Best layer {best_layer} by dev accuracy "
        f"(dev={summary['best_layer_dev_accuracy']:.4f}, test={summary['best_layer_test_accuracy']:.4f})",
        "",
        "Stratified by named-condition behavioral outcome (test split, best layer):",
    ]
    for stratum in STRATA:
        s = strat_summary[stratum]
        lines.append(f"  - {STRATA_LABELS[stratum]}: n={s['n']}, accuracy={s['accuracy']:.4f} "
                      f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]")
    lines.append("")
    lines.append("See accuracy_by_layer.csv (full curve, all layers), "
                 "accuracy_by_layer_stratified.csv (per-layer stratified accuracy + "
                 "mean P(true country)/P(US)/P(UK)), summary.json in this directory.")
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
