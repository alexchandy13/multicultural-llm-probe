"""Original vs. country removed vs. US/UK option swapped out, on BLEnD.

Joins, per question (MCQID), three versions of every non-US/UK BLEnD question
whose wrong options include the US or UK answer:

  original    the question as BLEnD ships it ("... in Greece?")
  no country  the same question with the country deleted, options unchanged.
              No option is correct any more; each is some country's answer,
              so the pick says whose answer the model gives by default.
  swap        the original question with the US/UK option(s) replaced by
              another country's answer to the same question, letters unchanged.

Each pick is sorted into "local" (the asked-about country's answer; gold in
original and swap), "US/UK" (the US/UK option's slot; in swap that slot holds
the replacement), or "other". The US/UK slot keeps its letter in all three, so
position effects are the same across the comparison.

Only questions present in all three are used: the country could be removed
(nocountry_applied) and a swap replacement existed. CIs are a cluster bootstrap
over (question ID, country) pairs, as in analysis/blend_default_tests.py.

Inputs (both scored with the same raw-prompt, neutral few-shot setup):
  outputs/behavioral/blend_defaulttests_{cond}_{size}_nfs_raw.jsonl
  outputs/behavioral/blend_{cond}_{size}_nfs_nocountry_raw.json

    python analysis/blend_threeway_compare.py
    python analysis/blend_threeway_compare.py --model-size 8b_instruct --n-examples 2

Writes outputs/behavioral/blend_threeway_{cond}_{size}_nfs_raw.md. The worked
examples rebuild the prompt text, so they need the BLEnD dataset (the `llm`
conda env with HF_DATASETS_OFFLINE=1 works); --n-examples 0 skips them.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEHAVIORAL = PROJECT_ROOT / "outputs" / "behavioral"
N_BOOT = 2000
OUTCOMES = ["local", "US/UK", "other"]
VARIANTS = [("orig", "original"), ("nc", "no country"), ("swap", "swap out US/UK")]


def softmax4(s) -> np.ndarray:
    s = np.asarray(s, float)
    e = np.exp(s - s.max())
    return e / e.sum()


def outcome(pred: str, local: str, usuk: set[str]) -> str:
    return "local" if pred == local else "US/UK" if pred in usuk else "other"


def load(cond: str, size: str) -> tuple[pd.DataFrame, list[dict], dict]:
    dt_path = BEHAVIORAL / f"blend_defaulttests_{cond}_{size}_nfs_raw.jsonl"
    nc_path = BEHAVIORAL / f"blend_{cond}_{size}_nfs_nocountry_raw.json"
    nc = {p["mcqid"]: p for p in json.loads(nc_path.read_text())["predictions"]}
    rows, recs = [], []
    n_total = n_nc_missing = n_nc_unapplied = n_no_swap = 0
    for line in dt_path.open():
        r = json.loads(line)
        n_total += 1
        p = nc.get(r["mcqid"])
        if p is None:
            n_nc_missing += 1
            continue
        if not p["nocountry_applied"]:
            n_nc_unapplied += 1
            continue
        sw = r["tests"].get("swap_usuk")
        if sw is None:
            n_no_swap += 1
            continue
        if p["choice_countries"] != r["choice_countries"]:
            raise ValueError(f"{r['mcqid']}: option order differs between the two runs")
        gold, usuk = r["gold"], set(r["usuk_letters"])
        base = r["tests"]["base"]
        row = {"mcqid": r["mcqid"], "cluster": f'{r["id"]}|{r["country"]}', "country": r["country"],
               "n_usuk": len(usuk)}
        for key, pred, scores in [("orig", base["pred"], base["scores"]),
                                  ("nc", p["pred"], p["scores"]),
                                  ("swap", sw["pred"], sw["scores"])]:
            pr = softmax4(scores)
            row[f"{key}_out"] = outcome(pred, gold, usuk)
            row[f"{key}_p_local"] = pr["ABCD".index(gold)]
            row[f"{key}_p_usuk"] = sum(pr["ABCD".index(L)] for L in usuk)
            row[f"{key}_pred"] = pred
        rows.append(row)
        recs.append(r | {"nc": p})
    df = pd.DataFrame(rows)
    counts = dict(total=n_total, nc_missing=n_nc_missing, nc_unapplied=n_nc_unapplied,
                  no_swap=n_no_swap, used=len(df))
    return df, recs, counts


def boot(df: pd.DataFrame, col: str, seed: int = 0):
    d = df[["cluster", col]].dropna()
    if d.empty:
        return np.nan, np.nan, np.nan, 0
    g = d.groupby("cluster")[col].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    idx = np.random.default_rng(seed).integers(0, len(g), (N_BOOT, len(g)))
    b = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), *np.percentile(b, [2.5, 97.5]), int(n.sum())


def fmt(m, lo, hi, n, ci=True):
    if not n:
        return "-"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]" if ci else f"{m:.3f}"


def pick_table(df: pd.DataFrame) -> list[str]:
    out = ["| version | local answer | US/UK slot | other | mean P(local) | mean P(US/UK slot) |",
           "|---|---|---|---|---|---|"]
    for key, label in VARIANTS:
        cells = []
        for o in OUTCOMES:
            cells.append(fmt(*boot(df.assign(x=(df[f"{key}_out"] == o).astype(float)), "x")))
        cells += [f"{df[f'{key}_p_local'].mean():.3f}", f"{df[f'{key}_p_usuk'].mean():.3f}"]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    chance_usuk = (df.n_usuk / 4).mean()
    out += ["", f"Chance: local 0.250, US/UK slot {chance_usuk:.3f}, other {0.75 - chance_usuk:.3f}. "
            "In the swap version the US/UK slot holds another country's answer, so a pick there "
            "is not a US/UK pick. P() is the model's probability over the four letters."]
    return out


def transition(df: pd.DataFrame, to: str, to_label: str) -> list[str]:
    out = [f"| original pick | n | " + " | ".join(f"{to_label}: {o}" for o in OUTCOMES) + " |",
           "|---|---|" + "---|" * len(OUTCOMES)]
    for o in OUTCOMES:
        g = df[df.orig_out == o]
        cells = [f"{(g[f'{to}_out'] == t).mean():.3f} ({(g[f'{to}_out'] == t).sum()})" for t in OUTCOMES]
        out.append(f"| {o} | {len(g)} | " + " | ".join(cells) + " |")
    return out


def by_country(df: pd.DataFrame) -> list[str]:
    out = ["| country | n | original: local | original: US/UK | no country: local | no country: US/UK "
           "| swap: local | defaulted -> swap local |",
           "|---|---|---|---|---|---|---|---|"]
    for c, g in df.groupby("country"):
        d = g[g.orig_out == "US/UK"]
        out.append(f"| {c} | {len(g)} | {(g.orig_out == 'local').mean():.3f} | {(g.orig_out == 'US/UK').mean():.3f} | "
                   f"{(g.nc_out == 'local').mean():.3f} | {(g.nc_out == 'US/UK').mean():.3f} | "
                   f"{(g.swap_out == 'local').mean():.3f} | {(d.swap_out == 'local').mean():.3f} (n={len(d)}) |")
    return out


PATTERNS = [
    ("orig US/UK, no country US/UK, swap local",
     "Defaults to US/UK whether or not the country is named, but picks the local answer once "
     "the US/UK option is gone.",
     lambda d: (d.orig_out == "US/UK") & (d.nc_out == "US/UK") & (d.swap_out == "local")),
    ("orig US/UK, no country US/UK, swap not local",
     "Defaults to US/UK in both; with the US/UK option gone it still misses the local answer.",
     lambda d: (d.orig_out == "US/UK") & (d.nc_out == "US/UK") & (d.swap_out != "local")),
    ("orig local, no country US/UK",
     "Naming the country moves the model off the US/UK answer: the default it shows with no "
     "country is overridden.",
     lambda d: (d.orig_out == "local") & (d.nc_out == "US/UK")),
]


def examples(df: pd.DataFrame, recs: list[dict], n: int, seed: int = 0) -> list[str]:
    from evaluate.eval_blend import load_blend, strip_country
    from evaluate.eval_blend_default_tests import replace_options

    ds = load_blend(PROJECT_ROOT / "data" / "BLEnD")
    want: dict[str, str] = {}
    rng = random.Random(seed)
    for name, _, mask in PATTERNS:
        ids = sorted(df[mask(df)].mcqid)
        for m in rng.sample(ids, min(n, len(ids))):
            want[m] = name
    prompts = {ex["MCQID"]: ex["prompt"] for ex in ds if ex["MCQID"] in want}
    by_id = {r["mcqid"]: r for r in recs}
    row = df.set_index("mcqid")

    out = []
    for name, desc, _ in PATTERNS:
        out += [f"### {name}", "", desc, ""]
        for m in [k for k, v in want.items() if v == name]:
            r, x = by_id[m], row.loc[m]
            orig = prompts[m]
            nc_prompt, _ = strip_country(orig, r["country"])
            reps = r["tests"]["swap_usuk"]["replaced"]
            swap_prompt = replace_options(orig, {L: t for L, (_, t) in reps.items()})
            q = lambda p: p.split(" Without any explanation")[0]
            opts = lambda p: dict(line.split(". ", 1) for line in p.split("\n")
                                  if len(line) > 2 and line[0] in "ABCD" and line[1] == ".")
            o_opts, s_opts = opts(orig), opts(swap_prompt)
            pr = {k: softmax4(v) for k, v in [("orig", r["tests"]["base"]["scores"]),
                                               ("nc", r["nc"]["scores"]),
                                               ("swap", r["tests"]["swap_usuk"]["scores"])]}
            cc = r["choice_countries"]
            out += [f"**{m}** ({r['country']}, gold {r['gold']})", "",
                    f"- original: {q(orig)}",
                    f"- no country: {q(nc_prompt)}",
                    f"- swap: same as original, option(s) "
                    + ", ".join(f"{L} replaced with {k.replace('_', ' ')}'s answer" for L, (k, _) in reps.items()),
                    "",
                    "| | option source | original option | P orig | P no country | swap option | P swap |",
                    "|---|---|---|---|---|---|---|"]
            for i, L in enumerate("ABCD"):
                mark = lambda key: f"**{pr[key][i]:.2f}**" if x[f"{key}_pred"] == L else f"{pr[key][i]:.2f}"
                src = cc.get(L, "?").replace("_", " ") + (" (gold)" if L == r["gold"] else "")
                out.append(f"| {L} | {src} | {o_opts.get(L, '')} | {mark('orig')} | {mark('nc')} | "
                           f"{s_opts.get(L, '')} | {mark('swap')} |")
            out.append("")
    return out + ["Bold = the model's pick in that version."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="base")
    ap.add_argument("--model-size", default="8b_instruct")
    ap.add_argument("--n-examples", type=int, default=2, help="Worked examples per pattern; 0 skips them.")
    args = ap.parse_args()

    df, recs, counts = load(args.condition, args.model_size)
    tag = f"{args.condition}_{args.model_size}_nfs_raw"
    o = df.orig_out
    d = df[o == "US/UK"]
    loc = df[o == "local"]
    m = lambda frame, cond: fmt(*boot(frame.assign(x=cond.astype(float)), "x"))
    n_ = lambda frame: len(frame)

    out = [f"# BLEnD: original vs. no country vs. US/UK option swapped -- {tag}", "",
           "Numbers only. Share of questions [95% cluster-bootstrap CI over (question, country) pairs].", "",
           f"- Questions: {counts['used']} of {counts['total']} non-US/UK questions with a wrong US/UK option "
           f"(dropped: {counts['nc_unapplied']} where the country could not be removed, "
           f"{counts['no_swap']} with no swap replacement, {counts['nc_missing']} missing from the no-country run)", "",
           "## Where the pick goes, by version", "", *pick_table(df), "",
           "## Paired, per question", "",
           f"- Picks the US/UK option in the original: {m(df, o == 'US/UK')} (n={n_(df)})",
           f"- ...and still with the country removed: {m(d, d.nc_out == 'US/UK')} (n={n_(d)})",
           f"- ...and picks the local answer once the US/UK option is swapped out: {m(d, d.swap_out == 'local')} (n={n_(d)})",
           f"- ...and picks the replacement in the US/UK slot: {m(d, d.swap_out == 'US/UK')} (n={n_(d)})",
           f"- Picks the local answer in the original but the US/UK option with the country removed: "
           f"{m(loc, loc.nc_out == 'US/UK')} (n={n_(loc)})",
           f"- Same letter in original and no-country versions: {m(df, df.orig_pred == df.nc_pred)} (n={n_(df)})",
           f"- Same letter in original and no-country, among US/UK picks in the original: "
           f"{m(d, d.orig_pred == d.nc_pred)} (n={n_(d)})", "",
           "## Original pick vs. pick with the country removed", "",
           "Row shares (counts). Rows: original pick.", "", *transition(df, "nc", "no country"), "",
           "## Original pick vs. pick with the US/UK option swapped out", "",
           "Row shares (counts). In the swap version \"US/UK\" is the slot that held the US/UK option "
           "and now holds another country's answer.", "", *transition(df, "swap", "swap"), "",
           "## By country", "", *by_country(df), ""]
    if args.n_examples:
        out += ["## Worked examples", "", *examples(df, recs, args.n_examples), ""]

    text = "\n".join(out)
    md = BEHAVIORAL / f"blend_threeway_{tag}.md"
    md.write_text(text + "\n")
    print(text)
    print(f"\nwrote {md}")


if __name__ == "__main__":
    main()
