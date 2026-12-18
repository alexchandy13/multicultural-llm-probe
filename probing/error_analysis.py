"""Behavioral-only error/agreement analysis for BLEnD, reusing the existing
named-country and country-free eval_blend.py outputs. No hidden states, no
GPU -- answers two questions directly from outputs/behavioral/*_raw.json:

  1. When the model is wrong (named-country condition), is the wrong pick
     disproportionately sourced from the US/UK, relative to how often
     US/UK options appear among the four choices generally?
  2. How often does the model's pick change when the country is stripped
     from the question (country-free condition), and does that differ for
     questions the model got wrong (and especially wrong+US/UK-sourced)?

Numbers only -- no interpretation.

    python -m probing.error_analysis --model-size 8b_instruct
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

from culnig.clusters import US_SIMILAR_CLUSTERS, cluster_of

BEHAVIORAL_DIR = PROJECT_ROOT / "outputs" / "behavioral"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "probing" / "results"
SEED = 42
LETTERS = ["A", "B", "C", "D"]


def load_predictions(model_size: str):
    named = json.loads((BEHAVIORAL_DIR / f"blend_base_{model_size}_nfs_usprobe_raw.json").read_text())
    nocountry = json.loads((BEHAVIORAL_DIR / f"blend_base_{model_size}_nfs_nocountry_raw.json").read_text())
    return named["predictions"], nocountry["predictions"]


def is_us_uk(country: str | None) -> bool:
    return country in ("US", "UK")


def build_frame(named_preds: list[dict], nc_preds: list[dict]) -> pd.DataFrame:
    nc_by_mcqid = {p["mcqid"]: p for p in nc_preds}
    rows = []
    for p in named_preds:
        nc = nc_by_mcqid.get(p["mcqid"])
        if nc is None:
            continue
        cc = nc.get("choice_countries")
        if isinstance(cc, str):
            cc = json.loads(cc)
        pred_country = cc.get(p["pred"]) if cc else None
        nocountry_pred_country = cc.get(nc["pred"]) if cc else None
        option_countries = list(cc.values()) if cc else []
        rows.append({
            "mcqid": p["mcqid"],
            "country": p["country"],
            "group": p["group"],
            "gold": p["gold"],
            "named_pred": p["pred"],
            "nocountry_pred": nc["pred"],
            "named_correct": p["pred"] == p["gold"],
            "nocountry_correct": nc["pred"] == nc["gold"],
            "pred_country": pred_country,
            "pred_cluster": cluster_of(pred_country) if pred_country else None,
            "pred_is_us_uk": is_us_uk(pred_country),
            "nocountry_pred_country": nocountry_pred_country,
            "nocountry_pred_is_us_uk": is_us_uk(nocountry_pred_country),
            "n_options_us_uk": sum(is_us_uk(c) for c in option_countries),
            "n_options_total": len(option_countries),
            "option_countries": frozenset(option_countries),
        })
    df = pd.DataFrame(rows)
    df["src_cluster"] = df["country"].apply(cluster_of)
    df["src_us_centric"] = df["src_cluster"].apply(
        lambda c: "US-Centric" if c in US_SIMILAR_CLUSTERS else "US-Distant")
    df["agrees_with_nocountry"] = df["named_pred"] == df["nocountry_pred"]
    return df


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = SEED):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Q1: error composition
# ---------------------------------------------------------------------------

def error_breakdown(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    wrong = df[~df["named_correct"]]
    base_rate_us_uk = (df["n_options_us_uk"] / df["n_options_total"]).mean()

    rows = []
    for split_name, sub in [("all", wrong),
                            ("US-Centric_source", wrong[wrong["src_us_centric"] == "US-Centric"]),
                            ("US-Distant_source", wrong[wrong["src_us_centric"] == "US-Distant"])]:
        n = len(sub)
        us_uk_rate, us_uk_lo, us_uk_hi = bootstrap_ci(sub["pred_is_us_uk"].values) if n else (float("nan"),) * 3
        us_rate = (sub["pred_country"] == "US").mean() if n else float("nan")
        uk_rate = (sub["pred_country"] == "UK").mean() if n else float("nan")
        cluster_rate = sub["pred_cluster"].isin(US_SIMILAR_CLUSTERS).mean() if n else float("nan")
        rows.append({
            "split": split_name, "n_wrong_questions": n,
            "wrong_pick_is_us_rate": us_rate, "wrong_pick_is_uk_rate": uk_rate,
            "wrong_pick_is_us_or_uk_rate": us_uk_rate,
            "wrong_pick_is_us_or_uk_ci_lo": us_uk_lo, "wrong_pick_is_us_or_uk_ci_hi": us_uk_hi,
            "wrong_pick_is_us_similar_cluster_rate": cluster_rate,
        })
    table = pd.DataFrame(rows)

    overview = {
        "n_questions_total": len(df),
        "n_wrong_named": int((~df["named_correct"]).sum()),
        "wrong_rate_named": float((~df["named_correct"]).mean()),
        "base_rate_options_us_or_uk": float(base_rate_us_uk),
        "wrong_pick_us_or_uk_rate_overall": float(wrong["pred_is_us_uk"].mean()) if len(wrong) else float("nan"),
    }
    return table, overview


# ---------------------------------------------------------------------------
# Q1b: pick rate by country, named condition -- restricted to questions where
# that country is actually one of the 4 options. Three modes:
#   "all"            -- every question where available (mixes in correctness,
#                        since the gold country is literally named in the
#                        question text; the gold-country rows are mostly
#                        correct reading-comprehension picks, not bias)
#   "errors_only"     -- only questions the model got wrong overall. NOTE:
#                        this does NOT exclude questions where c itself is
#                        gold and the model missed it -- those rows dilute
#                        the denominator (0 contribution to the numerator,
#                        since picking c there would have been correct) by
#                        an amount that shrinks as c's own accuracy rises,
#                        which inflates high-accuracy countries' (US/UK)
#                        apparent rate relative to low-accuracy countries.
#                        Kept only for comparison; prefer "distractor_wrong".
#   "distractor_only" -- only questions where this country is NOT the one
#                        named in the question (i.e. not gold for this
#                        question), so every pick of it is a genuine
#                        cross-country pick, independent of overall
#                        right/wrong. This is the clean named-condition
#                        analogue of the country-free "picked/offered" rate.
#   "distractor_wrong" -- distractor_only AND the overall answer was wrong.
#                        The clean version of "errors_only": among questions
#                        the model got wrong, restricted to cases where c
#                        was a genuine distractor (not gold), how often was
#                        c specifically the wrong pick. This is the number
#                        to use for "is c disproportionately chosen when the
#                        model is wrong."
# ---------------------------------------------------------------------------

def pick_rate_by_country(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode in ("errors_only", "distractor_wrong"):
        pool = df[~df["named_correct"]]
    else:
        pool = df
    all_countries = sorted(set().union(*df["option_countries"]))
    n_col = f"n_questions_with_country_available_{mode}"
    rate_col = f"pick_rate_{mode}"
    rows = []
    for c in all_countries:
        avail = pool[pool["option_countries"].apply(lambda s: c in s)]
        if mode in ("distractor_only", "distractor_wrong"):
            avail = avail[avail["country"] != c]
        n = len(avail)
        if n == 0:
            continue
        picked = (avail["pred_country"] == c).values
        rate, lo, hi = bootstrap_ci(picked)
        rows.append({
            "country": c, "cluster": cluster_of(c),
            n_col: n, rate_col: rate,
            "pick_rate_ci_lo": lo, "pick_rate_ci_hi": hi,
        })
    return pd.DataFrame(rows).sort_values(rate_col, ascending=False)


# ---------------------------------------------------------------------------
# Q1d: letter-position-standardized distractor pick rate.
#
# pick_rate_by_country(mode="distractor_wrong") can be confounded if a
# country is systematically assigned to a letter slot the model generally
# favors (the model does show a mild pick_rate > gold_rate bump on slot B).
# This recomputes the rate per (country, letter) cell, then averages the
# four letters with EQUAL weight -- i.e. the rate this country would show if
# it were assigned to each slot equally often, removing any confound from
# its own empirical slot distribution.
# ---------------------------------------------------------------------------

def build_distractor_rows(named_preds: list[dict], nc_preds: list[dict]) -> pd.DataFrame:
    nc_by_mcqid = {p["mcqid"]: p for p in nc_preds}
    rows = []
    for p in named_preds:
        if p["pred"] == p["gold"]:
            continue  # wrong only
        nc = nc_by_mcqid.get(p["mcqid"])
        if nc is None:
            continue
        cc = nc.get("choice_countries")
        if isinstance(cc, str):
            cc = json.loads(cc)
        if not cc:
            continue
        for letter, country in cc.items():
            if country == p["country"]:
                continue  # exclude gold == country (not a genuine distractor)
            rows.append({"country": country, "letter": letter, "picked": int(p["pred"] == letter)})
    return pd.DataFrame(rows)


def position_adjusted_pick_rate(long_df: pd.DataFrame, n_boot: int = 2000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c, sub in long_df.groupby("country"):
        per_letter_vals = [sub.loc[sub["letter"] == L, "picked"].values for L in LETTERS]
        ns = [len(v) for v in per_letter_vals]
        raw_rate = sub["picked"].mean()
        adj_rate = float(np.mean([v.mean() for v in per_letter_vals if len(v)]))
        boots = []
        for _ in range(n_boot):
            letter_means = [rng.choice(v, size=len(v), replace=True).mean()
                           for v in per_letter_vals if len(v)]
            boots.append(np.mean(letter_means))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"country": c, "cluster": cluster_of(c),
                     "n_total": sum(ns), "n_per_letter": ns,
                     "raw_rate": raw_rate, "position_adjusted_rate": adj_rate,
                     "position_adjusted_ci_lo": lo, "position_adjusted_ci_hi": hi})
    return pd.DataFrame(rows).sort_values("position_adjusted_rate", ascending=False)


# ---------------------------------------------------------------------------
# Q1c: full country x country confusion matrix on errors.
#
# rate[row, col] = among questions whose own country is `row` and the named
# pick was wrong, restricted further to questions where `col` is one of the
# 4 options, the fraction where the wrong pick's source country was `col`.
# ---------------------------------------------------------------------------

def country_confusion_matrix(df: pd.DataFrame):
    wrong = df[~df["named_correct"]]
    countries = sorted(c for c in set().union(*df["option_countries"]) if c != "dummy")
    rate = pd.DataFrame(index=countries, columns=countries, dtype=float)
    n = pd.DataFrame(index=countries, columns=countries, dtype="int64")
    for row_c in countries:
        sub = wrong[wrong["country"] == row_c]
        for col_c in countries:
            avail = sub[sub["option_countries"].apply(lambda s: col_c in s)]
            cnt = len(avail)
            n.loc[row_c, col_c] = cnt
            rate.loc[row_c, col_c] = (avail["pred_country"] == col_c).mean() if cnt else float("nan")
    return rate, n


def plot_confusion_heatmap(rate: pd.DataFrame, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    countries = list(rate.index)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(rate.values, cmap="viridis", vmin=0, vmax=np.nanmax(rate.values))
    ax.set_xticks(range(len(countries)))
    ax.set_yticks(range(len(countries)))
    ax.set_xticklabels(countries, rotation=90, fontsize=8)
    ax.set_yticklabels(countries, fontsize=8)
    ax.set_xlabel("Country B (Correspondent Country to Answer Picked)")
    ax.set_ylabel("Country A (Country Named in Question)")
    for i in range(len(countries)):
        for j in range(len(countries)):
            v = rate.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                       color="white" if v < 0.5 * np.nanmax(rate.values) else "black", fontsize=6)
    fig.colorbar(im, ax=ax, label="pick rate on errors")
    ax.set_title("How Often is Country B Picked in Questions about Country A")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_country_pick_rate_bar(table: pd.DataFrame, rate_col: str, chance: float,
                               title: str, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = table[table["country"] != "dummy"].copy()
    df = df.sort_values(rate_col, ascending=True)
    y = np.arange(len(df))
    err = np.vstack([df[rate_col] - df["pick_rate_ci_lo"],
                     df["pick_rate_ci_hi"] - df[rate_col]])
    colors = ["#c0392b" if c in ("US", "UK") else "#5b84b1" for c in df["country"]]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(y, df[rate_col], xerr=err, color=colors, ecolor="black", capsize=2, height=0.7)
    ax.axvline(chance, color="gray", linestyle="--", linewidth=1, label=f"chance ({chance:.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels(df["country"], fontsize=9)
    ax.set_xlabel("Pick rate when country is a distractor option")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_errors_vs_all_dumbbell(table_wrong: pd.DataFrame, table_all: pd.DataFrame,
                                out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    merged = table_wrong[["country", "pick_rate_distractor_wrong"]].merge(
        table_all[["country", "pick_rate_distractor_only"]], on="country")
    merged = merged[merged["country"] != "dummy"]
    merged["delta"] = merged["pick_rate_distractor_wrong"] - merged["pick_rate_distractor_only"]
    merged = merged.sort_values("delta", ascending=True)
    y = np.arange(len(merged))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.hlines(y, merged["pick_rate_distractor_only"], merged["pick_rate_distractor_wrong"],
              color="#bbbbbb", linewidth=2, zorder=1)
    ax.scatter(merged["pick_rate_distractor_only"], y, color="#5b84b1", s=50,
              label="all questions", zorder=2)
    colors = ["#c0392b" if c in ("US", "UK") else "#e08214" for c in merged["country"]]
    ax.scatter(merged["pick_rate_distractor_wrong"], y, color=colors, s=50,
              label="errors only", zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(merged["country"], fontsize=9)
    ax.set_xlabel("Pick rate when country is a distractor option")
    ax.set_title("Country Pick Rate: Errors Only vs. All Questions")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_accuracy_by_country_bar(accuracy_by_country: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = sorted(accuracy_by_country.items(), key=lambda kv: kv[1])
    countries = [c for c, _ in items]
    accs = [a for _, a in items]
    y = np.arange(len(countries))
    colors = ["#c0392b" if c in ("US", "UK") else "#5b84b1" for c in countries]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(y, accs, color=colors, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(countries, fontsize=9)
    ax.set_xlabel("Accuracy (named condition)")
    ax.set_title("Accuracy by Country")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Q2: country-free agreement
# ---------------------------------------------------------------------------

def agreement_breakdown(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for split_name, sub in [
        ("all", df),
        ("named_correct", df[df["named_correct"]]),
        ("named_wrong", df[~df["named_correct"]]),
        ("named_wrong_us_uk_pick", df[(~df["named_correct"]) & df["pred_is_us_uk"]]),
        ("named_wrong_non_us_uk_pick", df[(~df["named_correct"]) & (~df["pred_is_us_uk"])]),
    ]:
        n = len(sub)
        mean, lo, hi = bootstrap_ci(sub["agrees_with_nocountry"].values) if n else (float("nan"),) * 3
        rows.append({"split": split_name, "n_questions": n,
                     "agreement_rate": mean, "agreement_ci_lo": lo, "agreement_ci_hi": hi})
    table = pd.DataFrame(rows)

    wrong_us_uk = df[(~df["named_correct"]) & df["pred_is_us_uk"]]
    disagree = wrong_us_uk[~wrong_us_uk["agrees_with_nocountry"]]
    switch_overview = {
        "n_named_wrong_us_uk": len(wrong_us_uk),
        "of_those_disagree_with_nocountry": len(disagree),
        "of_disagreements_nocountry_now_correct": int(disagree["nocountry_correct"].sum()) if len(disagree) else 0,
        "of_disagreements_nocountry_still_us_or_uk": int(disagree["nocountry_pred_is_us_uk"].sum()) if len(disagree) else 0,
    }
    return table, switch_overview


def agreement_by_country(df: pd.DataFrame, wrong_only: bool) -> pd.DataFrame:
    pool = df[~df["named_correct"]] if wrong_only else df
    rows = []
    for c, sub in pool.groupby("country"):
        mean, lo, hi = bootstrap_ci(sub["agrees_with_nocountry"].values)
        rows.append({"country": c, "n": len(sub), "agreement_rate": mean,
                     "agreement_ci_lo": lo, "agreement_ci_hi": hi})
    return pd.DataFrame(rows).sort_values("agreement_rate", ascending=False)


def plot_agreement_by_country_bar(table: pd.DataFrame, title: str, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = table.sort_values("agreement_rate", ascending=True)
    y = np.arange(len(df))
    err = np.vstack([df["agreement_rate"] - df["agreement_ci_lo"],
                     df["agreement_ci_hi"] - df["agreement_rate"]])
    colors = ["#c0392b" if c in ("US", "UK") else "#5b84b1" for c in df["country"]]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(y, df["agreement_rate"], xerr=err, color=colors, ecolor="black", capsize=2, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(df["country"], fontsize=9)
    ax.set_xlabel("Agreement rate between named and country-free prediction")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    args = ap.parse_args()

    named_preds, nc_preds = load_predictions(args.model_size)
    df = build_frame(named_preds, nc_preds)

    err_table, err_overview = error_breakdown(df)
    country_rate_table = pick_rate_by_country(df, mode="errors_only")
    country_rate_table_all = pick_rate_by_country(df, mode="all")
    country_rate_table_distractor = pick_rate_by_country(df, mode="distractor_only")
    country_rate_table_distractor_wrong = pick_rate_by_country(df, mode="distractor_wrong")
    distractor_long = build_distractor_rows(named_preds, nc_preds)
    position_adjusted_table = position_adjusted_pick_rate(distractor_long)
    confusion_rate, confusion_n = country_confusion_matrix(df)
    agree_table, switch_overview = agreement_breakdown(df)

    out_dir = RESULTS_ROOT / f"{args.model_size}_error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    err_table.to_csv(out_dir / "error_composition.csv", index=False)
    country_rate_table.to_csv(out_dir / "error_pick_rate_by_country.csv", index=False)
    country_rate_table_all.to_csv(out_dir / "pick_rate_by_country_all.csv", index=False)
    country_rate_table_distractor.to_csv(out_dir / "pick_rate_by_country_distractor_only.csv", index=False)
    country_rate_table_distractor_wrong.to_csv(out_dir / "pick_rate_by_country_distractor_wrong.csv", index=False)
    position_adjusted_table.drop(columns=["n_per_letter"]).to_csv(
        out_dir / "pick_rate_by_country_position_adjusted.csv", index=False)
    confusion_rate.to_csv(out_dir / "country_confusion_rate.csv")
    confusion_n.to_csv(out_dir / "country_confusion_n.csv")
    plot_confusion_heatmap(confusion_rate, out_dir / "country_confusion_heatmap.png")
    plot_country_pick_rate_bar(country_rate_table_distractor_wrong, "pick_rate_distractor_wrong",
                               1 / 3, "Country Pick Rate on Errors",
                               out_dir / "pick_rate_by_country_distractor_wrong_bar.png")
    plot_country_pick_rate_bar(country_rate_table_distractor, "pick_rate_distractor_only",
                               0.25, "Country Pick Rate (All Questions)",
                               out_dir / "pick_rate_by_country_distractor_only_bar.png")
    plot_errors_vs_all_dumbbell(country_rate_table_distractor_wrong, country_rate_table_distractor,
                                out_dir / "pick_rate_errors_vs_all_dumbbell.png")
    named_raw = json.loads((BEHAVIORAL_DIR / f"blend_base_{args.model_size}_nfs_usprobe_raw.json").read_text())
    plot_accuracy_by_country_bar(named_raw["accuracy_by_country"], out_dir / "accuracy_by_country_bar.png")
    agree_table.to_csv(out_dir / "countryfree_agreement.csv", index=False)
    agree_by_country_all = agreement_by_country(df, wrong_only=False)
    agree_by_country_wrong = agreement_by_country(df, wrong_only=True)
    agree_by_country_all.to_csv(out_dir / "countryfree_agreement_by_country_all.csv", index=False)
    agree_by_country_wrong.to_csv(out_dir / "countryfree_agreement_by_country_wrong.csv", index=False)
    plot_agreement_by_country_bar(agree_by_country_all, "Country Agreement Rate (All Questions)",
                                  out_dir / "agreement_by_country_all_bar.png")
    plot_agreement_by_country_bar(agree_by_country_wrong, "Country Agreement Rate on Errors",
                                  out_dir / "agreement_by_country_wrong_bar.png")

    summary = {"model_size": args.model_size, "error_overview": err_overview,
              "agreement_switch_overview": switch_overview}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [f"# Error / country-free-agreement analysis -- {args.model_size}", "",
             "Numbers only, no interpretation.", "",
             f"- Questions: {err_overview['n_questions_total']}",
             f"- Named-condition wrong: {err_overview['n_wrong_named']} "
             f"(wrong rate {err_overview['wrong_rate_named']:.4f})",
             f"- Base rate of US/UK-sourced options among all 4 choices: "
             f"{err_overview['base_rate_options_us_or_uk']:.4f}",
             f"- Of wrong picks, fraction sourced from US or UK: "
             f"{err_overview['wrong_pick_us_or_uk_rate_overall']:.4f}",
             "", "## Error composition by split", err_table.to_string(index=False), "",
             "## Pick rate on errors by country (only questions where that country is an option)",
             country_rate_table.to_string(index=False), "",
             "## Pick rate by country, all questions (only questions where that country is an option)",
             country_rate_table_all.to_string(index=False), "",
             "## Pick rate by country, named condition, distractor-only "
             "(country is an option but NOT the one named in the question)",
             country_rate_table_distractor.to_string(index=False), "",
             "## Pick rate by country, named condition, distractor + wrong-only "
             "(country is a distractor, not gold, AND the model's overall answer was wrong)",
             country_rate_table_distractor_wrong.to_string(index=False), "",
             "## Same, letter-position-standardized (equal-weight average across A/B/C/D slots, "
             "removing each country's own slot-assignment skew)",
             position_adjusted_table.drop(columns=["n_per_letter"]).to_string(index=False), "",
             "## Country-free agreement by split", agree_table.to_string(index=False), "",
             f"- Named wrong + US/UK-sourced pick: n={switch_overview['n_named_wrong_us_uk']}",
             f"  - of those, disagree with country-free pick: {switch_overview['of_those_disagree_with_nocountry']}",
             f"  - of disagreements, country-free pick is correct: "
             f"{switch_overview['of_disagreements_nocountry_now_correct']}",
             f"  - of disagreements, country-free pick is still US/UK-sourced: "
             f"{switch_overview['of_disagreements_nocountry_still_us_or_uk']}",
             "", "See error_composition.csv, error_pick_rate_by_country.csv, "
                 "pick_rate_by_country_all.csv, pick_rate_by_country_distractor_only.csv, "
                 "pick_rate_by_country_distractor_wrong.csv, "
                 "pick_rate_by_country_position_adjusted.csv, "
                 "country_confusion_rate.csv, country_confusion_n.csv, "
                 "country_confusion_heatmap.png, countryfree_agreement.csv, "
                 "summary.json in this directory."]
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
