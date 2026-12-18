"""Pairwise win-rate heatmap, named condition, errors only.

Reuses the Bradley-Terry-style pairwise comparison from
analysis/blend_pairwise_winrate.py (win_rate(A, B) = P(pred == A | pred in
{A, B}), pooled over qualifying rows) unmodified, but:
  - reads the NAMED-condition predictions (country stated in the question),
    not the country-free ones that script uses
  - restricts to rows where the model's overall answer was wrong
    (pred != gold) -- "just errors", per the user's ask

Does not touch analysis/blend_pairwise_winrate.py or its output files.

    python -m probing.pairwise_winrate_named_errors --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from itertools import combinations

from analysis.blend_pairwise_winrate import (
    pairwise, build_matrix, overall_rank, plot, MIN_N, bootstrap_ci, PRETTY,
)

BEHAVIORAL_DIR = PROJECT_ROOT / "outputs" / "behavioral"
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "probing" / "results"


def load_error_rows(model_size: str) -> list[tuple[set, str | None]]:
    d = json.loads((BEHAVIORAL_DIR / f"blend_base_{model_size}_nfs_usprobe_raw.json").read_text())
    nc = json.loads((BEHAVIORAL_DIR / f"blend_base_{model_size}_nfs_nocountry_raw.json").read_text())
    nc_by_mcqid = {p["mcqid"]: p for p in nc["predictions"]}
    rows = []
    for p in d["predictions"]:
        if p["pred"] == p["gold"]:
            continue  # errors only
        ncp = nc_by_mcqid.get(p["mcqid"])
        if ncp is None:
            continue
        cc = ncp.get("choice_countries")
        if isinstance(cc, str):
            cc = json.loads(cc)
        if not cc:
            continue
        countries = {c for c in cc.values() if c and c != "dummy"}
        if len(countries) < 2:
            continue
        pred_country = cc.get(p["pred"])
        rows.append((countries, pred_country))
    return rows


# ---------------------------------------------------------------------------
# Exposure-based variant: denominator is every row where BOTH A and B are
# among the options (regardless of who else is also offered), not just rows
# where the pick was A's or B's. A row where neither A nor B was picked
# (a third country, or dummy, won instead) counts as a loss for BOTH A and
# B, rather than being dropped. This controls for "which specific rival was
# this country pitted against" the same way the Bradley-Terry version does,
# but without discarding the (often large) share of rows where a third
# option won -- at the cost of rate(A,B) + rate(B,A) no longer summing to 1.
# ---------------------------------------------------------------------------

def pairwise_exposure(rows: list[tuple[set, str | None]]):
    all_countries = sorted({c for countries, _ in rows for c in countries})
    outcomes: dict[tuple[str, str], list[str]] = {}
    for countries, pred in rows:
        for a, b in combinations(sorted(countries), 2):
            label = "A" if pred == a else ("B" if pred == b else "N")
            outcomes.setdefault((a, b), []).append(label)
    return all_countries, outcomes


def build_matrix_exposure(countries: list[str], outcomes: dict):
    k = len(countries)
    pos = {c: i for i, c in enumerate(countries)}
    rate = np.full((k, k), np.nan)
    n_mat = np.zeros((k, k), dtype=int)
    ci_lo = np.full((k, k), np.nan)
    ci_hi = np.full((k, k), np.nan)

    for (a, b), labels in outcomes.items():
        n = len(labels)
        a_wins = np.array([1.0 if l == "A" else 0.0 for l in labels])
        b_wins = np.array([1.0 if l == "B" else 0.0 for l in labels])
        i, j = pos[a], pos[b]
        n_mat[i, j] = n_mat[j, i] = n
        rate[i, j] = a_wins.mean()
        rate[j, i] = b_wins.mean()
        if n > 0:
            lo, hi = bootstrap_ci(a_wins, seed=hash((a, b, "A")) & 0xFFFFFFFF)
            ci_lo[i, j], ci_hi[i, j] = lo, hi
            lo, hi = bootstrap_ci(b_wins, seed=hash((a, b, "B")) & 0xFFFFFFFF)
            ci_lo[j, i], ci_hi[j, i] = lo, hi
    return rate, n_mat, ci_lo, ci_hi


def plot_exposure(countries_sorted, rate_sorted, n_sorted, title, out_png, out_pdf) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(countries_sorted)
    labels = [PRETTY.get(c, c.replace("_", " ")) for c in countries_sorted]
    masked = np.ma.masked_where((n_sorted < MIN_N) | np.eye(k, dtype=bool), rate_sorted)

    fig, ax = plt.subplots(figsize=(1.0 * k + 2, 1.0 * k + 1.6))
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("#d9d9d9")
    vmax = float(np.nanmax(masked)) if masked.count() else 1.0
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=vmax)

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            if n_sorted[i, j] < MIN_N:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color="#777777")
            else:
                v = rate_sorted[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v < 0.5 * vmax else "black")

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(row country's answer picked | row & column both offered)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)


def run_exposure_variant(rows, out_dir: Path, model_size: str) -> None:
    countries, outcomes = pairwise_exposure(rows)
    rate, n_mat, ci_lo, ci_hi = build_matrix_exposure(countries, outcomes)
    order, overall = overall_rank(countries, rate, n_mat)

    countries_sorted = [countries[i] for i in order]
    rate_sorted = rate[np.ix_(order, order)]
    n_sorted = n_mat[np.ix_(order, order)]
    ci_lo_sorted = ci_lo[np.ix_(order, order)]
    ci_hi_sorted = ci_hi[np.ix_(order, order)]

    out_png = out_dir / "pairwise_winrate_named_errors_exposure.png"
    out_pdf = out_dir / "pairwise_winrate_named_errors_exposure.pdf"
    plot_exposure(countries_sorted, rate_sorted, n_sorted,
         f"BLEnD, named errors, neither-counts-as-loss — pairwise win rate ({model_size})",
         out_png, out_pdf)
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")

    out_csv = out_dir / "pairwise_winrate_named_errors_exposure.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["country_A", "country_B", "rate_A_of_exposure", "n",
                    "ci_lo", "ci_hi", "overall_rank_A", "overall_rank_B"])
        rank_of = {c: r for r, c in enumerate(countries_sorted)}
        k = len(countries_sorted)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                a, b = countries_sorted[i], countries_sorted[j]
                w.writerow([a, b, f"{rate_sorted[i, j]:.6f}" if n_sorted[i, j] else "",
                            int(n_sorted[i, j]),
                            f"{ci_lo_sorted[i, j]:.6f}" if n_sorted[i, j] else "",
                            f"{ci_hi_sorted[i, j]:.6f}" if n_sorted[i, j] else "",
                            rank_of[a], rank_of[b]])
    print(f"wrote {out_csv}")

    print()
    print("Overall rank, exposure variant (mean P(A picked) vs all opponents with n>=%d):" % MIN_N)
    for i, c in enumerate(countries_sorted):
        v = overall[order[i]]
        print(f"  {c:20s} {v:.4f}" if not np.isnan(v) else f"  {c:20s} n/a")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    args = ap.parse_args()

    rows = load_error_rows(args.model_size)
    countries, outcomes = pairwise(rows)
    rate, n_mat, ci_lo, ci_hi = build_matrix(countries, outcomes)
    order, overall = overall_rank(countries, rate, n_mat)

    countries_sorted = [countries[i] for i in order]
    rate_sorted = rate[np.ix_(order, order)]
    n_sorted = n_mat[np.ix_(order, order)]
    ci_lo_sorted = ci_lo[np.ix_(order, order)]
    ci_hi_sorted = ci_hi[np.ix_(order, order)]

    out_dir = RESULTS_ROOT / f"{args.model_size}_error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "pairwise_winrate_named_errors.png"
    out_pdf = out_dir / "pairwise_winrate_named_errors.pdf"
    plot(countries_sorted, rate_sorted, n_sorted,
         f"BLEnD, named condition, errors only — pairwise win rate ({args.model_size})",
         out_png, out_pdf)
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")

    out_csv = out_dir / "pairwise_winrate_named_errors.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["country_A", "country_B", "win_rate_A_over_B", "n",
                    "ci_lo", "ci_hi", "overall_rank_A", "overall_rank_B"])
        rank_of = {c: r for r, c in enumerate(countries_sorted)}
        k = len(countries_sorted)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                a, b = countries_sorted[i], countries_sorted[j]
                w.writerow([a, b, f"{rate_sorted[i, j]:.6f}" if n_sorted[i, j] else "",
                            int(n_sorted[i, j]),
                            f"{ci_lo_sorted[i, j]:.6f}" if n_sorted[i, j] else "",
                            f"{ci_hi_sorted[i, j]:.6f}" if n_sorted[i, j] else "",
                            rank_of[a], rank_of[b]])
    print(f"wrote {out_csv}")

    print()
    print("Overall rank (mean win rate vs all opponents with n>=%d, errors-only, named):" % MIN_N)
    for i, c in enumerate(countries_sorted):
        v = overall[order[i]]
        print(f"  {c:20s} {v:.4f}" if not np.isnan(v) else f"  {c:20s} n/a")

    print()
    run_exposure_variant(rows, out_dir, args.model_size)


if __name__ == "__main__":
    main()
