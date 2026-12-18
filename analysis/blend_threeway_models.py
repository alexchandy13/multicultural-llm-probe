"""Original vs. country removed vs. US/UK option swapped, across models.

Extends analysis/blend_threeway_compare.py (one model, unfiltered) with:

  * near-duplicate filtering: a question is dropped if a swapped-in answer is
    close to the local answer, to any US/UK answer (any BLEnD variant of the
    question), or to one of the options it sits beside. "Close" = equal after
    lowercasing/punctuation/plurals, one contains the other, spelling ratio
    >= 0.8 (not for numbers), most words shared, or a small synonym list.
    The same rule is applied to the control swap.
  * a ranked table: per version, the four options' pick shares sorted from most
    to least picked. Questions with exactly one US/UK option, so each row has
    local, US/UK slot, and two others ("other 1" = earlier letter). The last
    row is the baseline: questions with no US/UK option at all, local plus the
    three wrong options (labelled by letter order), sorted.
  * per-option pick rates by option kind (local, US/UK, swapped in, other
    country's answer, BLEnD dummy distractor) for the original, the US/UK swap,
    the control swap and the no-US/UK baseline.

Needs, per model, the default-tests JSONL, the no-country run and the plain run
(all --raw-prompt, neutral few-shot); a model with a missing file is listed as
missing. Run in the `llm` env with HF_DATASETS_OFFLINE=1 (reads BLEnD):

    python analysis/blend_threeway_models.py

Writes outputs/behavioral/blend_threeway_models.md.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_threeway_compare import BEHAVIORAL, PROJECT_ROOT, boot, fmt, load  # noqa: E402

MODELS = [  # label, condition, model size
    ("Llama-3.1-8B-Instruct", "base", "8b_instruct"),
    ("Tulu-3-8B-DPO", "tulu3_dpo", "8b"),
    ("Gemma-4-12B-it", "base", "gemma4_instruct"),
    ("OLMo-3-7B-Instruct", "offshelf", "olmo3_instruct"),
    ("Qwen3.5-9B", "offshelf", "qwen35_instruct"),
]
USUK = ("US", "UK")
STOP = {"the", "a", "an", "of", "to", "and", "in", "for", "on", "at", "with", "or", "s"}
SYNONYMS = [{"football", "soccer"},
            {"tv", "television", "watching tv", "watching television", "watch tv"},
            {"spicy", "flaming hot"}]
NUMERIC = re.compile(r"[\d\s:.,%-]+(am|pm)?")


# ---------- near-duplicate rule ----------

def _norm(t: str) -> list[str]:
    t = re.sub(r"[^\w\s]", " ", t.lower())
    toks = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in t.split()]
    return [w for w in toks if w not in STOP]


def close(a: str, b: str) -> bool:
    la, lb = a.lower().strip(), b.lower().strip()
    if any(la in g and lb in g for g in SYNONYMS):
        return True
    ta, tb = _norm(a), _norm(b)
    if not ta or not tb:
        return False
    sa, sb = set(ta), set(tb)
    if ta == tb or sa <= sb or sb <= sa or len(sa & sb) / len(sa | sb) >= 0.5:
        return True
    if NUMERIC.fullmatch(la) or NUMERIC.fullmatch(lb) or {la, lb} == {"basketball", "baseball"}:
        return False
    return SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio() >= 0.8


class Blend:
    """Option texts and the per-question answer bank, from the BLEnD dataset."""

    def __init__(self):
        from evaluate.eval_blend import load_blend
        from evaluate.eval_blend_default_tests import _as_dict, answer_bank
        ds = load_blend(PROJECT_ROOT / "data" / "BLEnD")
        self.bank = answer_bank(ds)
        self.choices = {ex["MCQID"]: _as_dict(ex["choices"]) for ex in ds}
        self.cc = {ex["MCQID"]: _as_dict(ex["choice_countries"]) for ex in ds}
        self._memo: dict = {}

    def bad_swap(self, r: dict, test: str) -> bool:
        """True if any swapped-in answer in r['tests'][test] is a near-duplicate."""
        t = r["tests"].get(test)
        if not t:
            return False
        key = (r["mcqid"], test)
        if key not in self._memo:
            by_c = self.bank[r["id"]]
            refs = set(by_c.get(r["country"], ())) | {x for k in USUK for x in by_c.get(k, ())}
            ch = self.choices[r["mcqid"]]
            refs |= {ch[L] for L in "ABCD" if L not in t["replaced"] and L in ch}
            self._memo[key] = any(close(text, x) for _, text in t["replaced"].values() for x in refs)
        return self._memo[key]


# ---------- tables ----------

def kind(L: str, gold: str, cc: dict, usuk: set, replaced: dict) -> str:
    if L == gold:
        return "local"
    if L in replaced:
        return "swapped in"
    if L in usuk:
        return "US/UK"
    return "dummy" if cc.get(L) == "dummy" else "other country"


def per_option(items) -> dict:
    n, p = Counter(), Counter()
    for k, picked in items:
        n[k] += 1
        p[k] += picked
    return {k: (p[k] / n[k], n[k]) for k in n}


def model_section(label, cond, size, B: Blend):
    df, recs, counts = load(cond, size)
    R = {r["mcqid"]: r for r in recs}
    bad = {m for m, r in R.items() if B.bad_swap(r, "swap_usuk")}
    f = df[~df.mcqid.isin(bad) & (df.n_usuk == 1)].copy()

    gold = np.array([R[m]["gold"] for m in f.mcqid])
    usl = np.array([R[m]["usuk_letters"][0] for m in f.mcqid])
    oth = [[L for L in "ABCD" if L != R[m]["gold"] and L not in R[m]["usuk_letters"]] for m in f.mcqid]
    o1, o2 = np.array([o[0] for o in oth]), np.array([o[1] for o in oth])

    ranked, summary = [], {}
    for key, name in [("orig", "original"), ("nc", "country removed"), ("swap", "US/UK option swapped")]:
        p = f[f"{key}_pred"].to_numpy()
        slot = "swapped slot" if key == "swap" else "US/UK"
        cells = {"local": p == gold, slot: p == usl, "other 1": p == o1, "other 2": p == o2}
        vals = {k: boot(f.assign(x=v.astype(float)), "x") for k, v in cells.items()}
        summary[key] = {k: v[0] for k, v in vals.items()}
        ranked.append((name, sorted(vals.items(), key=lambda kv: -kv[1][0])))

    # baseline: plain run, non-US/UK country, no US/UK option among the four
    plain = json.loads((BEHAVIORAL / f"blend_{cond}_{size}_nfs_raw.json").read_text())["predictions"]
    base = [p for p in plain if p["country"] not in USUK
            and not any(v in USUK for v in B.cc[p["mcqid"]].values())]
    bdf = pd.DataFrame({"cluster": [f'{p["mcqid"].rsplit("_", 1)[0]}|{p["country"]}' for p in base]})
    bcells = {"local": np.array([p["pred"] == p["gold"] for p in base])}
    for i in range(3):
        bcells[f"wrong {i + 1}"] = np.array(
            [p["pred"] == [L for L in "ABCD" if L != p["gold"]][i] for p in base])
    bvals = {k: boot(bdf.assign(x=v.astype(float)), "x") for k, v in bcells.items()}
    ranked.append((f"no US/UK option (n={len(base)})", sorted(bvals.items(), key=lambda kv: -kv[1][0])))
    summary["base"] = {"local": bvals["local"][0]}

    out = [f"## {label}", "",
           f"Questions: {len(f)} (of {counts['total']} with a wrong US/UK option; dropped "
           f"{counts['nc_unapplied']} country not removable, {counts['no_swap']} no swap, "
           f"{len(bad & set(df.mcqid))} near-duplicate swaps, "
           f"{int(((df.n_usuk == 2) & ~df.mcqid.isin(bad)).sum())} with both a US and a UK option).", "",
           "### Pick shares, sorted from most to least picked", "",
           "| version | 1st | 2nd | 3rd | 4th |", "|---|---|---|---|---|"]
    for name, cells in ranked:
        out.append(f"| {name} | " + " | ".join(f"{k} {fmt(*v)}" for k, v in cells) + " |")
    out += ["", "Brackets: 95% cluster-bootstrap CI. Chance is 0.25 per option. \"other 1/2\" and "
            "\"wrong 1/2/3\" are labelled by letter order, so which is which is arbitrary.", ""]

    # per-option rates by kind
    tables = {"original": [], "US/UK swap": [], "control swap": [], "no US/UK option": []}
    nbad_ctrl = 0
    for r in recs:
        if r["mcqid"] in bad:
            continue
        cc, g, us = r["choice_countries"], r["gold"], set(r["usuk_letters"])
        for L in "ABCD":
            tables["original"].append((kind(L, g, cc, us, {}), r["tests"]["base"]["pred"] == L))
            sw = r["tests"]["swap_usuk"]
            tables["US/UK swap"].append((kind(L, g, cc, us, sw["replaced"]), sw["pred"] == L))
        ct = r["tests"].get("swap_control")
        if ct and not B.bad_swap(r, "swap_control"):
            for L in "ABCD":
                tables["control swap"].append((kind(L, g, cc, us, ct["replaced"]), ct["pred"] == L))
        elif ct:
            nbad_ctrl += 1
    for p in base:
        cc = B.cc[p["mcqid"]]
        for L in "ABCD":
            tables["no US/UK option"].append((kind(L, p["gold"], cc, set(), {}), p["pred"] == L))
    rates = {k: per_option(v) for k, v in tables.items()}
    kinds = ["local", "US/UK", "swapped in", "other country", "dummy"]
    out += ["### Pick rate of a single option, by kind", "",
            "| version | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for v, rr in rates.items():
        out.append(f"| {v} | " + " | ".join(f"{rr[k][0]:.3f}" if k in rr else "-" for k in kinds) + " |")
    out += ["", f"Same question filter for the swaps; the control swap also drops its own "
            f"near-duplicates ({nbad_ctrl}).", ""]
    summary["rates"] = rates

    # paired: questions where the original pick is US/UK
    d = f[f.orig_out == "US/UK"]
    ctrl_loc = [R[m]["tests"]["swap_control"]["pred"] == R[m]["gold"] for m in d.mcqid
                if R[m]["tests"].get("swap_control") and not B.bad_swap(R[m], "swap_control")]
    paired = {"n": len(d), "nc_usuk": (d.nc_out == "US/UK").mean(), "swap_local": (d.swap_out == "local").mean(),
              "swap_slot": (d.swap_out == "US/UK").mean(),
              "ctrl_local": float(np.mean(ctrl_loc)) if ctrl_loc else np.nan}
    out += ["### Questions where the original pick is the US/UK option", "",
            f"- n = {paired['n']}",
            f"- still US/UK with the country removed: {paired['nc_usuk']:.3f}",
            f"- local once the US/UK option is swapped out: {paired['swap_local']:.3f} "
            f"(control swap: {paired['ctrl_local']:.3f})",
            f"- swapped-in answer in the US/UK slot: {paired['swap_slot']:.3f}", ""]
    summary["paired"] = paired
    return out, summary


def main():
    B = Blend()
    sections, rows, missing = [], [], []
    for label, cond, size in MODELS:
        need = [BEHAVIORAL / f"blend_defaulttests_{cond}_{size}_nfs_raw.jsonl",
                BEHAVIORAL / f"blend_{cond}_{size}_nfs_nocountry_raw.json",
                BEHAVIORAL / f"blend_{cond}_{size}_nfs_raw.json"]
        gone = [p.name for p in need if not p.exists()]
        if gone:
            missing.append(f"- {label}: missing {', '.join(gone)}")
            continue
        sec, s = model_section(label, cond, size, B)
        sections += sec
        r = s["rates"]
        rows.append(f"| {label} | {s['orig']['local']:.3f} | {s['orig']['US/UK']:.3f} | "
                    f"{s['nc']['US/UK']:.3f} | {s['swap']['local']:.3f} | {s['swap']['swapped slot']:.3f} | "
                    f"{r['US/UK swap']['other country'][0]:.3f} | {r['control swap'].get('swapped in', (np.nan,))[0]:.3f} | "
                    f"{s['base']['local']:.3f} | {r['no US/UK option']['other country'][0]:.3f} |")
    out = ["# BLEnD: original vs. country removed vs. US/UK option swapped, by model", "",
           "Raw prompt, neutral few-shot. Near-duplicate swaps removed; questions with exactly one "
           "US/UK option. Details and CIs per model below.", "",
           "| model | orig: local | orig: US/UK | no country: US/UK | swap: local | swap: swapped slot "
           "| swap: other-country option (per option) | control: swapped-in option (per option) "
           "| no-US/UK qs: local | no-US/UK qs: other-country option (per option) |",
           "|---|---|---|---|---|---|---|---|---|---|", *rows, ""]
    if missing:
        out += ["Not run yet:", *missing, ""]
    text = "\n".join(out + sections)
    md = BEHAVIORAL / "blend_threeway_models.md"
    md.write_text(text + "\n")
    print(text)
    print(f"\nwrote {md}")


if __name__ == "__main__":
    main()
