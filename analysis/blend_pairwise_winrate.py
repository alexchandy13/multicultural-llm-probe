"""BLEnD, no country named: pairwise win rate between countries' answers.

For every question, the four options are each some country's actual answer
(choice_countries). For every pair of countries (A, B) that both appear among
a question's options, a row "counts" toward that pair only if the model's
pick was A's or B's option -- anything else (a third country's option, or the
fabricated "dummy" option) is not a vote for either side of this particular
comparison. Aggregated over all qualifying rows:

    win_rate(A, B) = P(pred == A | pred in {A, B})

This is a Bradley-Terry-style pairwise comparison, aggregated by pooling raw
counts across questions (not by averaging a per-question rate), so a country
that appears in more questions contributes proportionally more evidence.

NOTE on "option-order permutations": the _0, _1, _2... suffixes on BLEnD's
MCQIDs are NOT shuffles of a fixed 4-option set -- they are different
*distractor samples* (a different subset of countries' answers each time; see
Al-en-01_0..255 for an example where every suffix offers a different trio of
distractor countries alongside the row's own country). There is no shared
"position" to average over, so this script does not do a separate
permutation-averaging pass; each row is simply one independent observation in
the aggregate, which is what "aggregate over questions" means literally. A
richly-sampled (ID, country) question contributes one observation per
distinct variant it has, each offering a different set of pairs.

    python analysis/blend_pairwise_winrate.py
"""
from __future__ import annotations

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

BEHAVIORAL = PROJECT_ROOT / "outputs" / "behavioral"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "blend_defaults"
TABLES = PROJECT_ROOT / "outputs" / "tables"

MODELS = [
    ("blend_base_8b_instruct_nfs_nocountry_raw.json",     "llama31_8b_instruct",  "Llama-3.1-8B-Instruct"),
    ("blend_base_gemma4_instruct_nfs_nocountry_raw.json", "gemma4_12b_instruct",  "Gemma-4-12B-it"),
    ("blend_offshelf_olmo3_instruct_nfs_nocountry_raw.json",  "olmo3_7b_instruct",  "OLMo-3-7B-Instruct"),
    ("blend_offshelf_qwen35_instruct_nfs_nocountry_raw.json", "qwen35_9b_instruct", "Qwen3.5-9B"),
]

MIN_N = 30
N_BOOT = 2000
PRETTY = {"US": "US", "UK": "UK", "South_Korea": "South Korea",
          "North_Korea": "North Korea", "West_Java": "West Java",
          "Northern_Nigeria": "N. Nigeria"}


def load_rows(fname: str) -> list[dict]:
    d = json.loads((BEHAVIORAL / fname).read_text())
    rows = []
    for p in d["predictions"]:
        if p.get("nocountry_applied") is False:
            continue
        cc = p.get("choice_countries") or {}
        if isinstance(cc, str):
            cc = json.loads(cc)
        countries = {c for c in cc.values() if c and c != "dummy"}
        if len(countries) < 2:
            continue
        rows.append((countries, p.get("pred_country")))
    return rows


def pairwise(rows: list[dict]):
    """pair -> list of 1 (A won) / 0 (B won), under a canonical (A, B) order."""
    all_countries = sorted({c for countries, _ in rows for c in countries})
    outcomes: dict[tuple[str, str], list[int]] = {}
    for countries, pred in rows:
        for a, b in combinations(sorted(countries), 2):
            if pred == a:
                outcomes.setdefault((a, b), []).append(1)
            elif pred == b:
                outcomes.setdefault((a, b), []).append(0)
    return all_countries, outcomes


def bootstrap_ci(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_rates = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_rates, [2.5, 97.5])
    return float(lo), float(hi)


def build_matrix(countries: list[str], outcomes: dict):
    k = len(countries)
    pos = {c: i for i, c in enumerate(countries)}
    rate = np.full((k, k), np.nan)
    n_mat = np.zeros((k, k), dtype=int)
    ci_lo = np.full((k, k), np.nan)
    ci_hi = np.full((k, k), np.nan)

    for (a, b), vals in outcomes.items():
        arr = np.array(vals, dtype=float)
        n = len(arr)
        r = arr.mean()
        i, j = pos[a], pos[b]
        n_mat[i, j] = n_mat[j, i] = n
        rate[i, j] = r
        rate[j, i] = 1 - r
        if n > 0:
            lo, hi = bootstrap_ci(arr, seed=hash((a, b)) & 0xFFFFFFFF)
            ci_lo[i, j], ci_hi[i, j] = lo, hi
            ci_lo[j, i], ci_hi[j, i] = 1 - hi, 1 - lo
    return rate, n_mat, ci_lo, ci_hi


def overall_rank(countries: list[str], rate: np.ndarray, n_mat: np.ndarray):
    masked = np.where(n_mat >= MIN_N, rate, np.nan)
    np.fill_diagonal(masked, np.nan)
    overall = np.nanmean(masked, axis=1)
    order = np.argsort(-np.nan_to_num(overall, nan=-1))
    return order, overall


def plot(countries_sorted, rate_sorted, n_sorted, title, out_png, out_pdf):
    k = len(countries_sorted)
    labels = [PRETTY.get(c, c.replace("_", " ")) for c in countries_sorted]
    masked = np.ma.masked_where((n_sorted < MIN_N) | np.eye(k, dtype=bool), rate_sorted)

    fig, ax = plt.subplots(figsize=(1.0 * k + 2, 1.0 * k + 1.6))
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#d9d9d9")
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
    im = ax.imshow(masked, cmap=cmap, norm=norm)

    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            if n_sorted[i, j] < MIN_N:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color="#777777")
            else:
                ax.text(j, i, f"{rate_sorted[i, j]:.2f}", ha="center", va="center",
                         fontsize=6.5, color="black")

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(row country's answer picked | row or column picked)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    for fname, slug, title in MODELS:
        path = BEHAVIORAL / fname
        if not path.exists():
            print(f"  skipped {title}: {fname} not found")
            continue
        rows = load_rows(fname)
        countries, outcomes = pairwise(rows)
        rate, n_mat, ci_lo, ci_hi = build_matrix(countries, outcomes)
        order, overall = overall_rank(countries, rate, n_mat)

        countries_sorted = [countries[i] for i in order]
        rate_sorted = rate[np.ix_(order, order)]
        n_sorted = n_mat[np.ix_(order, order)]
        ci_lo_sorted = ci_lo[np.ix_(order, order)]
        ci_hi_sorted = ci_hi[np.ix_(order, order)]

        out_png = FIGURES / f"blend_pairwise_winrate_{slug}.png"
        out_pdf = FIGURES / f"blend_pairwise_winrate_{slug}.pdf"
        plot(countries_sorted, rate_sorted, n_sorted,
             f"BLEnD, no country named — pairwise win rate ({title})",
             out_png, out_pdf)
        print(f"wrote {out_png}")
        print(f"wrote {out_pdf}")

        out_csv = TABLES / f"blend_pairwise_winrate_{slug}.csv"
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


if __name__ == "__main__":
    main()
