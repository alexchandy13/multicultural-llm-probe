"""BLEnD, no country named: does post-training shift answer-entropy, country
by country?

Reuses blend_entropy_dumbbell.per_country_entropy's "entire subset" number
(mean entropy over every row where a country is among the four options,
regardless of what the model picked), but compares it between a vendor's
pretrained checkpoint and its instruct release instead of chosen vs.
not-chosen. One panel per model family, a dumbbell per country.

    python analysis/blend_entropy_basevsinstruct_dumbbell.py
    python analysis/blend_entropy_basevsinstruct_dumbbell.py --combined
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.cluster_accuracy_pipeline import CLUSTER_COLORS
from analysis.blend_entropy_dumbbell import per_country_entropy

FIGURES = PROJECT_ROOT / "outputs" / "figures" / "blend_defaults"

# (instruct file, base/pretrained file, title)
MODELS = [
    ("blend_base_8b_instruct_nfs_nocountry_raw.json",         "blend_base_8b_nfs_nocountry.json",         "Llama-3.1-8B"),
    ("blend_base_gemma4_instruct_nfs_nocountry_raw.json",     "blend_base_gemma4_nfs_nocountry.json",     "Gemma-4-12B"),
    ("blend_offshelf_olmo3_instruct_nfs_nocountry_raw.json",  "blend_offshelf_olmo3_nfs_nocountry.json",  "OLMo-3-7B"),
    ("blend_offshelf_qwen35_instruct_nfs_nocountry_raw.json", "blend_offshelf_qwen35_nfs_nocountry.json", "Qwen3.5-9B"),
]

US_COLOR = CLUSTER_COLORS["EnglishSpeaking"]
INSTRUCT_COLOR = "#333333"
BASE_COLOR = "#9a9a9a"
PRETTY = {"US": "US", "UK": "UK", "South_Korea": "South Korea",
          "North_Korea": "North Korea", "West_Java": "West Java",
          "Northern_Nigeria": "N. Nigeria"}


def entropies(instruct_fname: str, base_fname: str, field: str = "entire") -> dict | None:
    """{country: [instruct_entropy, base_entropy]} for the given
    per_country_entropy field ("entire", "chosen", or "notchosen"), either
    half may be None if that run is missing or the country has no rows in it."""
    inst = per_country_entropy(instruct_fname)
    base = per_country_entropy(base_fname)
    if not inst and not base:
        return None
    countries = set(inst or {}) | set(base or {})
    out = {}
    for c in countries:
        i = (inst or {}).get(c)
        b = (base or {}).get(c)
        out[c] = [i[field] if i else None, b[field] if b else None]
    return out


def draw(ax, data: dict, title: str, ylabel: str) -> None:
    order = sorted(data, key=lambda c: next(v for v in data[c] if v is not None))
    idx = range(len(order))

    for i, c in enumerate(order):
        inst, base = data[c]
        if inst is not None and base is not None:
            ax.plot([i, i], [base, inst], color="#cccccc", lw=1.6,
                    zorder=1, solid_capstyle="round")
        if base is not None:
            ax.plot([i], [base], "o", ms=5.5, color=BASE_COLOR, zorder=2,
                    markeredgecolor="white", markeredgewidth=0.8)
        if inst is not None:
            hi = US_COLOR if c == "US" else INSTRUCT_COLOR
            ax.plot([i], [inst], "o", ms=7.5, color=hi, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)

    names = [PRETTY.get(c, c.replace("_", " ")) for c in order]
    ax.set_xticks(list(idx))
    ax.set_xticklabels(names, fontsize=8.5, rotation=45, ha="right")
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", color="#e8e8e8", lw=0.6)
    for t, c in zip(ax.get_xticklabels(), order):
        if c == "US":
            t.set_color(US_COLOR)
            t.set_fontweight("bold")
    ax.set_title(title, fontsize=10)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


FIELD_LABELS = {
    "entire": "Mean entropy of the no-country answer (0-1, normalized)\n"
              "over every row where the country is one of the 4 options",
    "chosen": "Mean entropy of the no-country answer (0-1, normalized)\n"
              "over rows where the model picked that country's option",
    "notchosen": "Mean entropy of the no-country answer (0-1, normalized)\n"
                 "over rows where the model picked a different option",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", action="store_true",
                    help="All four models in one file.")
    ap.add_argument("--field", default="entire",
                    choices=["entire", "chosen", "notchosen"],
                    help="Which per-country subset to compare base vs. "
                         "instruct on: the entire country subset (default), "
                         "only rows where the model picked that country's "
                         "answer, or only rows where it didn't.")
    args = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    ylabel = FIELD_LABELS[args.field]
    sfx = "" if args.field == "entire" else f"_{args.field}"

    found = []
    for inst_fname, base_fname, title in MODELS:
        d = entropies(inst_fname, base_fname, args.field)
        if d is None:
            print(f"  skipped {title}: neither no-country run found")
            continue
        found.append((title, d))
    if not found:
        print("no BLEnD no-country runs found")
        return

    legend = [
        plt.Line2D([], [], marker="o", ls="", ms=7.5, color=INSTRUCT_COLOR,
                   label="Instruct (post-trained)"),
        plt.Line2D([], [], marker="o", ls="", ms=5.5, color=BASE_COLOR,
                   label="Base (pretrained)"),
    ]

    if args.combined:
        n = len(found)
        ncol = 2 if n == 4 else min(3, n)
        nrow = -(-n // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 5.6 * nrow),
                                 squeeze=False, sharey=True)
        flat = [a for row in axes for a in row]
        for ax, (title, d) in zip(flat, found):
            draw(ax, d, title, ylabel)
        for ax in flat[n:]:
            ax.set_visible(False)
        for row in axes:
            for ax in row[1:]:
                ax.set_ylabel("")
        fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
                   fontsize=9)
        fig.suptitle("BLEnD, no country named: mean answer-entropy, "
                     "pretrained vs. instruct", fontsize=11)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        out = FIGURES / f"blend_entropy_dumbbell_combined_basevsinstruct{sfx}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")
        return

    for title, d in found:
        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        draw(ax, d, f"BLEnD — {title}", ylabel)
        ax.legend(handles=legend, loc="upper right", frameon=False, fontsize=8.5)
        fig.tight_layout()
        slug = title.lower().replace(" ", "_").replace(".", "").replace("-", "_")
        out = FIGURES / f"blend_entropy_dumbbell_{slug}_basevsinstruct{sfx}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
