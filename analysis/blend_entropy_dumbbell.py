"""BLEnD, no country named: entropy on a country's answer, chosen vs. not.

For each BLEnD country c and each row where c is one of the four options
(choice_countries), three numbers: mean entropy over every such row, over the
subset where the model actually picked c's answer, and over the subset where
it picked something else. One panel per model (instruct no-country runs),
countries on the x axis, entropy on the y axis -- a dumbbell per country with
a third "entire subset" dot drawn between the two ends.

    python analysis/blend_entropy_dumbbell.py
    python analysis/blend_entropy_dumbbell.py --combined
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.cluster_accuracy_pipeline import CLUSTER_COLORS

BEHAVIORAL = PROJECT_ROOT / "outputs" / "behavioral"
FIGURES = PROJECT_ROOT / "outputs" / "figures" / "blend_defaults"

MODELS = [
    ("blend_base_8b_instruct_nfs_nocountry_raw.json",     "Llama-3.1-8B-Instruct"),
    ("blend_base_gemma4_instruct_nfs_nocountry_raw.json", "Gemma-4-12B-it"),
    ("blend_offshelf_olmo3_instruct_nfs_nocountry_raw.json",  "OLMo-3-7B-Instruct"),
    ("blend_offshelf_qwen35_instruct_nfs_nocountry_raw.json", "Qwen3.5-9B"),
]

US_COLOR = CLUSTER_COLORS["EnglishSpeaking"]
CHOSEN_COLOR = "#333333"
NOTCHOSEN_COLOR = "#9a9a9a"
ENTIRE_COLOR = "#d98c3f"
PRETTY = {"US": "US", "UK": "UK", "South_Korea": "South Korea",
          "North_Korea": "North Korea", "West_Java": "West Java",
          "Northern_Nigeria": "N. Nigeria"}


def softmax4(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    z = sum(exps)
    return [e / z for e in exps]


def entropy01(probs: list[float]) -> float:
    h = -sum(p * math.log(p) for p in probs if p > 0)
    return h / math.log(4)


def per_country_entropy(fname: str) -> dict | None:
    path = BEHAVIORAL / fname
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    rows = []
    countries = set()
    for p in d["predictions"]:
        if p.get("nocountry_applied") is False:
            continue
        cc = p.get("choice_countries") or {}
        if isinstance(cc, str):
            cc = json.loads(cc)
        if not cc:
            continue
        ent = entropy01(softmax4(p["scores"]))
        rows.append((cc, ent, p.get("pred_country")))
        countries.update(cc.values())
    countries.discard("dummy")

    out = {}
    for c in countries:
        entire = [ent for cc, ent, pc in rows if c in cc.values()]
        chosen = [ent for cc, ent, pc in rows if c in cc.values() and pc == c]
        notchosen = [ent for cc, ent, pc in rows if c in cc.values() and pc != c]
        if not (entire and chosen and notchosen):
            continue
        out[c] = {
            "n": len(entire),
            "entire": sum(entire) / len(entire),
            "chosen": sum(chosen) / len(chosen),
            "notchosen": sum(notchosen) / len(notchosen),
        }
    return out


def draw(ax, data: dict, title: str) -> None:
    order = sorted(data, key=lambda c: data[c]["entire"])
    idx = range(len(order))

    for i, c in enumerate(order):
        r = data[c]
        ax.plot([i, i], [r["chosen"], r["notchosen"]], color="#cccccc",
                lw=1.6, zorder=1, solid_capstyle="round")
        ax.plot([i], [r["notchosen"]], "o", ms=5.5, color=NOTCHOSEN_COLOR,
                zorder=2, markeredgecolor="white", markeredgewidth=0.8)
        ax.plot([i], [r["entire"]], "D", ms=5.0, color=ENTIRE_COLOR,
                zorder=3, markeredgecolor="white", markeredgewidth=0.7)
        hi = US_COLOR if c == "US" else CHOSEN_COLOR
        ax.plot([i], [r["chosen"]], "o", ms=7.5, color=hi, zorder=4,
                markeredgecolor="white", markeredgewidth=0.8)

    names = [PRETTY.get(c, c.replace("_", " ")) for c in order]
    ax.set_xticks(list(idx))
    ax.set_xticklabels(names, fontsize=8.5, rotation=45, ha="right")
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Entropy of the no-country answer (0-1, normalized)", fontsize=9)
    ax.grid(axis="y", color="#e8e8e8", lw=0.6)
    for t, c in zip(ax.get_xticklabels(), order):
        if c == "US":
            t.set_color(US_COLOR)
            t.set_fontweight("bold")
    ax.set_title(title, fontsize=10)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", action="store_true",
                    help="All four models in one file.")
    args = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)

    found = []
    for fname, title in MODELS:
        d = per_country_entropy(fname)
        if d is None:
            print(f"  skipped {title}: {fname} not found")
            continue
        found.append((title, d))
    if not found:
        print("no BLEnD no-country runs found")
        return

    legend = [
        plt.Line2D([], [], marker="o", ls="", ms=7.5, color=CHOSEN_COLOR,
                   label="Chosen (model picked this country's answer)"),
        plt.Line2D([], [], marker="D", ls="", ms=5.0, color=ENTIRE_COLOR,
                   label="Entire subset (this country among the 4 options)"),
        plt.Line2D([], [], marker="o", ls="", ms=5.5, color=NOTCHOSEN_COLOR,
                   label="Not chosen"),
    ]

    if args.combined:
        n = len(found)
        ncol = 2 if n == 4 else min(3, n)
        nrow = -(-n // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 5.6 * nrow),
                                 squeeze=False, sharey=True)
        flat = [a for row in axes for a in row]
        for ax, (title, d) in zip(flat, found):
            draw(ax, d, title)
        for ax in flat[n:]:
            ax.set_visible(False)
        for row in axes:
            for ax in row[1:]:
                ax.set_ylabel("")
        fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False,
                   fontsize=9)
        fig.suptitle("BLEnD, no country named: entropy by country, "
                     "chosen vs. not chosen", fontsize=11)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        out = FIGURES / "blend_entropy_dumbbell_combined_instruct.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")
        return

    for title, d in found:
        fig, ax = plt.subplots(figsize=(8.6, 5.0))
        draw(ax, d, f"BLEnD — {title}")
        ax.legend(handles=legend, loc="upper right", frameon=False, fontsize=8.5)
        fig.tight_layout()
        slug = title.lower().replace(" ", "_").replace(".", "").replace("-", "_")
        out = FIGURES / f"blend_entropy_dumbbell_{slug}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
