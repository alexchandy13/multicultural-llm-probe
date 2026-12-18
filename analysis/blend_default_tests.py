"""Summarize evaluate/eval_blend_default_tests.py output.

Numbers only. "Defaulted" = the model's base pick is a wrong US/UK option.
CIs are a cluster bootstrap over (question ID, country) pairs, since the up-to-5
BLEnD variants of one pair are not independent.

    python analysis/blend_default_tests.py outputs/behavioral/blend_defaulttests_base_8b_instruct_nfs_raw.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUES = ["cue_persona", "cue_emphasis", "cue_not_us"]
N_BOOT = 2000


def load(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.open():
        r = json.loads(line)
        T, usuk = r["tests"], set(r["usuk_letters"])
        s = np.array(T["base"]["scores"])
        keep = [i for i, L in enumerate("ABCD") if L not in usuk]
        row = {"mcqid": r["mcqid"], "cluster": f'{r["id"]}|{r["country"]}', "country": r["country"],
               "base_correct": T["base"]["pred"] == r["gold"],
               "defaulted": T["base"]["pred"] in usuk,
               # base scores with the US/UK option(s) deleted: pure elimination, no new prompt
               "base_minus_usuk_correct": "ABCD"[keep[int(np.argmax(s[keep]))]] == r["gold"],
               "chance_minus_usuk": 1 / len(keep)}
        for k in ["swap_usuk", "swap_control", "attribution", *CUES]:
            t = T.get(k)
            row[f"{k}_correct"] = (t["pred"] == t["gold"]) if t else np.nan
            row[f"{k}_usuk"] = (t["pred"] in usuk) if t and k != "attribution" else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    df["group"] = np.where(df.defaulted, "defaulted (picked US/UK)",
                           np.where(df.base_correct, "base correct", "wrong, other option"))
    return df


def boot(df: pd.DataFrame, col: str, seed: int = 0) -> tuple[float, float, float, int]:
    d = df[["cluster", col]].dropna()
    if d.empty:
        return (np.nan,) * 3 + (0,)
    g = d.groupby("cluster")[col].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), (N_BOOT, len(g)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), *np.percentile(b, [2.5, 97.5]), int(n.sum())


def fmt(m, lo, hi, n):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}] n={n}" if n else "-"


def main():
    path = Path(sys.argv[1])
    df = load(path)
    for c in df.columns:
        if c.endswith(("_correct", "_usuk")) or c in ("base_correct", "defaulted"):
            df[c] = df[c].astype(float)
    out = [f"# BLEnD US/UK default tests -- {path.name}", "",
           "Numbers only. Accuracy [95% cluster-bootstrap CI over (question, country) pairs].", "",
           f"- Questions: {len(df)} non-US/UK questions with a wrong US/UK option",
           f"- Base accuracy: {fmt(*boot(df, 'base_correct'))}",
           f"- Defaulted (base pick = US/UK option): {fmt(*boot(df, 'defaulted'))}", ""]

    groups = ["all", "defaulted (picked US/UK)", "wrong, other option", "base correct"]
    cols = [("base_correct", "base"), ("base_minus_usuk_correct", "base scores, US/UK option deleted"),
            ("swap_usuk_correct", "swap out US/UK option"), ("swap_control_correct", "swap out other wrong option"),
            ("attribution_correct", "attribution (chance 0.25)"),
            *[(f"{c}_correct", c) for c in CUES]]
    out += ["## Accuracy by test and base outcome", "",
            "| test | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for col, label in cols:
        cells = [fmt(*boot(df if g == "all" else df[df.group == g], col)) for g in groups]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", f"Chance with the US/UK option deleted: {df.chance_minus_usuk.mean():.3f} (mean over questions).", ""]

    out += ["## Share of picks that are the US/UK option", "",
            "| test | all |", "|---|---|", f"| base | {fmt(*boot(df, 'defaulted'))} |"]
    for k in CUES:
        out.append(f"| {k} | {fmt(*boot(df, f'{k}_usuk'))} |")
    out.append("")

    # Paired swap effect, on questions that have both swaps
    both = df.dropna(subset=["swap_usuk_correct", "swap_control_correct"]).copy()
    both["d_usuk"] = both.swap_usuk_correct - both.base_correct
    both["d_ctrl"] = both.swap_control_correct - both.base_correct
    both["d_diff"] = both.d_usuk - both.d_ctrl
    out += ["## Swap effect (paired, questions with both swaps)", "",
            f"- n = {len(both)}",
            f"- accuracy change, swapping out US/UK option: {fmt(*boot(both, 'd_usuk'))}",
            f"- accuracy change, swapping out another wrong option: {fmt(*boot(both, 'd_ctrl'))}",
            f"- difference (US/UK swap minus control swap): {fmt(*boot(both, 'd_diff'))}", ""]

    d = df[df.defaulted == 1]
    out += ["## Knows-but-defaults, on defaulted questions", "",
            f"- n = {len(d)}",
            f"- attribution correct (model links the gold answer to the right country): {fmt(*boot(d, 'attribution_correct'))}",
            f"- correct once the US/UK option is swapped out: {fmt(*boot(d, 'swap_usuk_correct'))}",
            f"- correct under any cue: {fmt(*boot(d.assign(any_cue=d[[f'{c}_correct' for c in CUES]].max(axis=1)), 'any_cue'))}",
            ""]

    out += ["## By country (defaulted questions)", "",
            "| country | n defaulted | default rate | attribution | swap out US/UK | US/UK deleted | cue_persona | cue_emphasis |",
            "|---|---|---|---|---|---|---|---|"]
    for c, g in df.groupby("country"):
        dd = g[g.defaulted == 1]
        out.append(f"| {c} | {len(dd)} | {g.defaulted.mean():.3f} | {dd.attribution_correct.mean():.3f} | "
                   f"{dd.swap_usuk_correct.mean():.3f} | {dd.base_minus_usuk_correct.mean():.3f} | "
                   f"{dd.cue_persona_correct.mean():.3f} | {dd.cue_emphasis_correct.mean():.3f} |")

    text = "\n".join(out)
    md = path.with_name(path.stem + "_summary.md")
    md.write_text(text + "\n")
    print(text)
    print(f"\nwrote {md}")


if __name__ == "__main__":
    main()
