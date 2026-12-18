"""Per question template: accuracy with vs. without a US/UK answer option.

Template = BLEnD "ID" (MCQID minus the trailing _n). Uses the plain run
(--raw-prompt, neutral few-shot), questions for non-US/UK countries only.
For each template that has both kinds of question:

    diff = acc(no US/UK option) - acc(>=1 US/UK option)

then averages diff over templates (unweighted), with a bootstrap CI over
templates. Also reports the same thing within (template, country) cells, which
holds the asking country fixed as well.

Run with HF_DATASETS_OFFLINE=1 (reads BLEnD for choice_countries):

    python analysis/blend_usuk_option_by_template.py [cond] [size]

Default: base 8b_instruct (Llama-3.1-8B-Instruct).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate.eval_blend import load_blend  # noqa: E402
from evaluate.eval_blend_default_tests import _as_dict  # noqa: E402

USUK = ("US", "UK")
RNG = np.random.default_rng(0)


def boot_mean(x: np.ndarray, n: int = 10000) -> tuple[float, float, float]:
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def analyse(groups: dict, label: str) -> list[str]:
    diffs, ns = [], []
    for key, g in groups.items():
        if g["with"] and g["without"]:
            diffs.append(np.mean(g["without"]) - np.mean(g["with"]))
            ns.append((len(g["with"]), len(g["without"])))
    d = np.array(diffs)
    m, lo, hi = boot_mean(d)
    ns = np.array(ns)
    w = ns.min(1)  # weight by the smaller side
    return [
        f"### By {label}", "",
        f"- {label}s with both kinds of question: {len(d)} of {len(groups)}",
        f"- questions per {label}, median: {int(np.median(ns[:, 0]))} with US/UK option, "
        f"{int(np.median(ns[:, 1]))} without",
        f"- **mean diff (no US/UK − US/UK): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]** (95% bootstrap CI over {label}s)",
        f"- median diff: {np.median(d):+.3f}",
        f"- weighted mean (weight = smaller side's n): {np.average(d, weights=w):+.3f}",
        f"- {label}s where no-US/UK questions are more accurate: {(d > 0).mean():.2f}, "
        f"less accurate: {(d < 0).mean():.2f}, tied: {(d == 0).mean():.2f}",
        "",
    ]


def error_pick_rates(preds: list[dict], cc: dict) -> list[str]:
    """Errors on questions with >=1 US/UK option: for each country whose answer
    is one of the wrong options, how often the error lands on that option.
    Unit = one wrong option on one error question; chance = 1/3 (three wrong
    options). Bootstrap CI over templates."""
    rows = []  # (template, option country, picked)
    n_err = 0
    for p in preds:
        if p["country"] in USUK or p["pred"] == p["gold"]:
            continue
        c = cc[p["mcqid"]]
        if not any(v in USUK for v in c.values()):
            continue
        n_err += 1
        tpl = p["mcqid"].rsplit("_", 1)[0]
        for L, oc in c.items():
            if L != p["gold"]:
                rows.append((tpl, oc, float(p["pred"] == L)))

    by_c = defaultdict(lambda: defaultdict(list))
    for tpl, oc, x in rows:
        by_c[oc][tpl].append(x)
    table = []
    for oc, tpls in by_c.items():
        keys = list(tpls)
        allx = np.concatenate([tpls[k] for k in keys])
        idx = RNG.integers(0, len(keys), size=(2000, len(keys)))
        sums = np.array([sum(tpls[k]) for k in keys])
        cnts = np.array([len(tpls[k]) for k in keys])
        bs = sums[idx].sum(1) / cnts[idx].sum(1)
        table.append((oc, allx.mean(), *np.percentile(bs, [2.5, 97.5]), len(allx), int(allx.sum())))
    table.sort(key=lambda r: -r[1])
    out = ["## Errors on questions with a US/UK option: where does the wrong pick go?", "",
           f"Errors: {n_err} (non-US/UK asking country, ≥1 US/UK option, model wrong). "
           "For each country, among errors where that country's answer is one of the three wrong "
           "options, the share of errors that pick it. Chance = 0.333. "
           "95% CI: bootstrap over templates.", "",
           "| option country | pick rate when wrong | 95% CI | n (errors with this option) | picks |",
           "|---|---|---|---|---|"]
    for oc, m, lo, hi, n, k in table:
        out.append(f"| {oc} | {m:.3f} | [{lo:.3f}, {hi:.3f}] | {n} | {k} |")
    return out + [""]


def main():
    cond = sys.argv[1] if len(sys.argv) > 1 else "base"
    size = sys.argv[2] if len(sys.argv) > 2 else "8b_instruct"
    src = ROOT / "outputs" / "behavioral" / f"blend_{cond}_{size}_nfs_raw.json"
    preds = json.loads(src.read_text())["predictions"]
    cc = {ex["MCQID"]: _as_dict(ex["choice_countries"]) for ex in load_blend(ROOT / "data" / "BLEnD")}

    by_tpl = defaultdict(lambda: {"with": [], "without": []})
    by_cell = defaultdict(lambda: {"with": [], "without": []})
    n = {"with": 0, "without": 0}
    for p in preds:
        if p["country"] in USUK:
            continue
        side = "with" if any(v in USUK for v in cc[p["mcqid"]].values()) else "without"
        tpl = p["mcqid"].rsplit("_", 1)[0]
        ok = float(p["pred"] == p["gold"])
        by_tpl[tpl][side].append(ok)
        by_cell[(tpl, p["country"])][side].append(ok)
        n[side] += 1

    pooled = {s: np.mean([x for g in by_tpl.values() for x in g[s]]) for s in ("with", "without")}
    out = [f"# BLEnD: accuracy with vs. without a US/UK option, per template -- {cond}_{size}", "",
           f"Source: {src.name}. Non-US/UK countries only. diff = acc(no US/UK option) − acc(≥1 US/UK option).", "",
           f"Pooled (not per template): with US/UK option {pooled['with']:.3f} (n={n['with']}), "
           f"without {pooled['without']:.3f} (n={n['without']}), diff {pooled['without'] - pooled['with']:+.3f}", ""]
    out += analyse(by_tpl, "template")
    out += analyse(by_cell, "(template, country) cell")
    out += error_pick_rates(preds, cc)
    text = "\n".join(out)
    dest = ROOT / "outputs" / "behavioral" / f"blend_usuk_option_by_template_{cond}_{size}.md"
    dest.write_text(text + "\n")
    print(text)
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
