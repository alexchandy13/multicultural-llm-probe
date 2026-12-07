"""BLEnD, no country named: does post-training shift the pick, country by
country?

Same dumbbell mechanics as blend_default_dumbbell.py, but both dots come from
the SAME condition (no country named) for a pretrained checkpoint and its
instruct release, instead of one model's no-country vs country-named rows.
Each dot is still (picked / offered) / chance for that country, per
blend_nocountry_defaults.defaults().

    python analysis/blend_base_vs_instruct_dumbbell.py
    python analysis/blend_base_vs_instruct_dumbbell.py --as-rate --vertical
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

from analysis.blend_default_dumbbell import draw
from analysis.blend_nocountry_defaults import defaults

FIGURES = PROJECT_ROOT / "outputs" / "figures" / "blend_defaults"

# (condition, base model_size, instruct model_size, title). Both arms are the
# vendor's own checkpoints -- base = pretrained only, instruct = their
# post-training. Qwen/Olmo use condition=offshelf, Llama/Gemma use base
# (slug predates the rename); see MODEL_SPECS in evaluate/_common.py.
CELLS = [
    ("base",     "8b",     "8b_instruct",     "Llama-3.1-8B"),
    ("base",     "gemma4", "gemma4_instruct", "Gemma-4-12B"),
    ("offshelf", "olmo3",  "olmo3_instruct",  "OLMo-3-7B"),
    ("offshelf", "qwen35", "qwen35_instruct", "Qwen3.5-9B"),
]


def _rates(cond: str, size: str, include_dummy: bool) -> dict | None:
    nc = defaults(cond, size)
    if nc is None:
        return None
    picked, avail, n = nc
    out = {}
    for c, k in picked.items():
        if c == "dummy" and not include_dummy:
            continue
        base = avail[c] / (4 * n)
        if base:
            out[c] = (k / n) / base
    return out


def ratios(cond: str, base_size: str, instruct_size: str, include_dummy: bool):
    """{country: [instruct_ratio, base_ratio]}, either half may be None."""
    inst = _rates(cond, instruct_size, include_dummy)
    base = _rates(cond, base_size, include_dummy)
    if inst is None and base is None:
        return None
    countries = set(inst or {}) | set(base or {})
    return {c: [(inst or {}).get(c), (base or {}).get(c)] for c in countries}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-dummy", action="store_true")
    ap.add_argument("--combined", action="store_true",
                    help="All available cells in one file.")
    ap.add_argument("--vertical", action="store_true")
    ap.add_argument("--as-rate", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)

    cells = [c for c in CELLS if c[1] not in args.exclude and c[2] not in args.exclude]
    found = []
    for cond, bsize, isize, title in cells:
        d = ratios(cond, bsize, isize, args.include_dummy)
        if d is None:
            print(f"  skipped {title}: no no-country run for base or instruct")
            continue
        found.append((cond, bsize, title, d))
    if not found:
        print("no BLEnD no-country runs found for any base/instruct pair")
        return

    legend = [
        plt.Line2D([], [], marker="o", ls="", ms=7.5, color="#333333",
                   label="Instruct (post-trained)"),
        plt.Line2D([], [], marker="o", ls="", ms=5.5, color="#9a9a9a",
                   label="Base (pretrained)"),
    ]
    sfx = ("_withdummy" if args.include_dummy else "") + \
          ("_rate" if args.as_rate else "") + \
          ("_vertical" if args.vertical else "")

    if args.combined:
        n = len(found)
        if args.vertical:
            ncol = 2 if n == 4 else min(3, n)
            nrow = -(-n // ncol)
            figsize = (7.2 * ncol, 5.6 * nrow)
        else:
            ncol, nrow = n, 1
            figsize = (4.3 * n, 5.4)
        fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False,
                                 sharex=not args.vertical,
                                 sharey=args.vertical)
        flat = [a for row in axes for a in row]
        for ax, (_c, _s, title, d) in zip(flat, found):
            draw(ax, d, title, args.as_rate, args.vertical)
        for ax in flat[n:]:
            ax.set_visible(False)
        if args.vertical:
            for row in axes:
                for ax in row[1:]:
                    ax.set_ylabel("")
        fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
                   fontsize=9)
        fig.suptitle("BLEnD, no country named: pretrained vs. instruct, "
                     "pick rate relative to chance", fontsize=11)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        out = FIGURES / f"blend_defaults_dumbbell_combined_basevsinstruct{sfx}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")
        return

    for cond, size, title, d in found:
        fig, ax = plt.subplots(figsize=((8.6, 5.0) if args.vertical else (6.4, 5.4)))
        draw(ax, d, f"BLEnD — {title}", args.as_rate, args.vertical)
        ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=8.5)
        fig.tight_layout()
        out = FIGURES / f"blend_defaults_dumbbell_{cond}_{size}_basevsinstruct{sfx}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
