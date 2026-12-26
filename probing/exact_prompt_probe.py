"""Country probe on the exact prompts the behavioural BLEnD run scored.

Fixes two problems with train_country_probe.py / assumed_country_probe.py.

1. Prompt mismatch. Those scripts read hidden states from a zero-shot prompt
   ending in "Answer:". The correct/wrong labels came from eval_blend's
   --neutral-fewshot --raw-prompt run, which puts 4 culture-free example
   questions first and scores the letter after '{"answer_choice":"'. Here every
   prompt is that exact string, the state is read at that scoring position, and
   the model's pick is recomputed from the same forward pass. The strata
   (correct / wrong / wrong with a US-UK pick) therefore describe the very
   state being probed. Picks are checked against the saved behavioural files.

2. The no-country "assumed US" readout could come from the options shown, or
   from where the probe puts any state with no country in it. The named-trained
   probe is applied to four held-out conditions, all in the same format:
       nocountry_mcq    question with the country removed, with options
       nocountry_qonly  question with the country removed, no options
       options_only     options only, no question
       mmlu             culture-free MMLU questions (baseline)
   "US excess" is the US share in a condition minus the US share on MMLU.
   A probe-free check compares each held-out question's no-country state with
   the same question naming each of the 16 countries (no options), so the text
   is identical except for the country: which country's version is nearest?

Only a subset of layers is stored (scratch space). Extraction resumes.

    python -m probing.exact_prompt_probe --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.eval_blend import (_BLEND_INST, CHOICES, SCORING_SUFFIX, build_neutral_fewshot_prefix,
                                 load_blend, strip_country)
from probing.assumed_country_probe import cluster_ci
from probing.extract import DEFAULT_DATA_PATH
from probing.train_country_probe import HIDDEN_ROOT, RESULTS_ROOT, SEED, fit_layer
from probing.train_probe import BEHAVIORAL_DIR, group_split

LAYERS = [0, 1, 2, 4, 8, 12, 16, 17, 20, 24, 25, 28, 32]
SCRATCH_HIDDEN = Path("/fs/nexus-scratch") / os.environ.get("USER", "achandy") / \
    "multicultural-llm-probe/outputs/probing/hidden_states"
READOUT_CONDS = ["nocountry_mcq", "nocountry_qonly", "options_only", "mmlu"]


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def _cc(ex) -> dict:
    cc = ex["choice_countries"]
    return json.loads(cc) if isinstance(cc, str) else dict(cc)


def build_items(seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    prefix = build_neutral_fewshot_prefix()
    wrap = lambda body: prefix + body + SCORING_SUFFIX  # noqa: E731  exact eval_blend string
    ds = load_blend(DEFAULT_DATA_PATH)
    named = []
    for ex in ds:
        named.append({"cond": "named", "mcqid": ex["MCQID"], "country": ex["country"],
                      "gold": ex["answer_idx"], "cc": json.dumps(_cc(ex)), "raw": ex["prompt"]})
    named = pd.DataFrame(named)
    named["question_id"] = named["mcqid"].str.rsplit("_", n=1).str[0]
    train, dev, test = group_split(named, seed, group_col="question_id")
    held = named.iloc[np.concatenate([dev, test])]

    rows = [{**r, "applied": True, "prompt": wrap(r["raw"])} for r in named.to_dict("records")]
    qonly_nc: dict[str, list[str]] = {}
    qonly_named: dict[tuple, str] = {}
    for r in held.to_dict("records"):
        head, rest = r["raw"].split("\n\nA.", 1)
        stripped, applied = strip_country(r["raw"], r["country"])
        rows.append({**r, "cond": "nocountry_mcq", "applied": applied, "prompt": wrap(stripped)})
        rows.append({**r, "cond": "options_only", "applied": True,
                     "prompt": wrap(f"{_BLEND_INST.strip()}\n\nA.{rest}")})
        h_nc, ok = strip_country(head, r["country"])
        if ok:
            qonly_nc.setdefault(r["question_id"], []).append(h_nc)
        qonly_named.setdefault((r["question_id"], r["country"]), head)
    for qid, heads in qonly_nc.items():
        h = Counter(heads).most_common(1)[0][0]
        rows.append({"cond": "nocountry_qonly", "mcqid": "", "question_id": qid, "country": "",
                     "gold": "", "cc": "{}", "applied": True, "prompt": wrap(f"{h}\n\nAnswer:")})
        for (q, c), head in qonly_named.items():
            if q == qid:
                rows.append({"cond": "named_qonly", "mcqid": "", "question_id": qid, "country": c,
                             "gold": "", "cc": "{}", "applied": True, "prompt": wrap(f"{head}\n\nAnswer:")})

    from probing.assumed_country_control import build_prompts
    for r in build_prompts().to_dict("records"):
        rows.append({"cond": "mmlu", "mcqid": r["id"], "question_id": r["id"], "country": "",
                     "gold": "", "cc": "{}", "applied": True, "prompt": wrap(r["prompt"])})
    items = pd.DataFrame(rows).drop(columns=["raw"])
    return items, train, dev, test


# ---------------------------------------------------------------------------
# Extraction (hidden states at the scoring position + A-D log-probs)
# ---------------------------------------------------------------------------

def extract(model_size: str, prompts: list[str], hs_dir: Path, batch_size: int) -> None:
    import torch
    from evaluate._common import load_model_for_eval, resolve_condition
    tokenizer, model = load_model_for_eval(resolve_condition("base", model_size=model_size),
                                           precision="matched_bf16")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    letter_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in CHOICES]
    device = next(model.parameters()).device
    with torch.no_grad():
        H = model(**tokenizer(["x"], return_tensors="pt").to(device), output_hidden_states=True).hidden_states[0].shape[-1]
    N = len(prompts)

    mode = "r+" if (hs_dir / "progress.json").exists() else "w+"
    mm = {L: np.memmap(hs_dir / f"layer_{L:02d}.dat", dtype=np.float16, mode=mode, shape=(N, H))
          for L in LAYERS}
    lp = np.memmap(hs_dir / "letter_logprobs.dat", dtype=np.float32, mode=mode, shape=(N, 4))
    (hs_dir / "config.json").write_text(json.dumps({"n": N, "hidden_size": H, "layers": LAYERS}))
    order = np.argsort([len(p) for p in prompts], kind="stable")
    batches = [order[i:i + batch_size] for i in range(0, N, batch_size)]
    done = json.loads((hs_dir / "progress.json").read_text())["batches_done"] if mode == "r+" else 0
    t0 = time.time()
    with torch.no_grad():
        for bi in range(done, len(batches)):
            idx = batches[bi]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            out = model(**enc, output_hidden_states=True)
            last = enc["attention_mask"].sum(1) - 1
            b = torch.arange(len(idx), device=device)
            logits = out.logits[b, last].float().log_softmax(-1)
            lp[idx] = logits[:, letter_ids].cpu().numpy()
            for L in LAYERS:
                mm[L][idx] = out.hidden_states[L][b, last].to(torch.float16).cpu().numpy()
            if (bi + 1) % 200 == 0 or bi + 1 == len(batches):
                for m in mm.values():
                    m.flush()
                lp.flush()
                tmp = hs_dir / "progress.tmp"
                tmp.write_text(json.dumps({"batches_done": bi + 1, "n_batches": len(batches)}))
                os.replace(tmp, hs_dir / "progress.json")
                print(f"  batch {bi + 1}/{len(batches)}  {time.time() - t0:.0f}s", flush=True)
    (hs_dir / "done").touch()


def load_states(hs_dir: Path):
    cfg = json.loads((hs_dir / "config.json").read_text())
    N, H = cfg["n"], cfg["hidden_size"]
    states = {L: np.memmap(hs_dir / f"layer_{L:02d}.dat", dtype=np.float16, mode="r", shape=(N, H))
              for L in cfg["layers"]}
    lp = np.array(np.memmap(hs_dir / "letter_logprobs.dat", dtype=np.float32, mode="r", shape=(N, 4)))
    return states, lp


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def behaviour_check(items: pd.DataFrame, picks: np.ndarray, model_size: str, cond_slug: str) -> dict:
    out = {}
    for cond, fname in [("named", f"blend_{cond_slug}_{model_size}_nfs_raw.json"),
                        ("nocountry_mcq", f"blend_{cond_slug}_{model_size}_nfs_nocountry_raw.json")]:
        path = BEHAVIORAL_DIR / fname
        if not path.exists():
            out[cond] = f"missing {fname}"
            continue
        saved = {p["mcqid"]: p["pred"] for p in json.loads(path.read_text())["predictions"]}
        m = (items.cond == cond).values
        same = [saved.get(q) == p for q, p in zip(items.mcqid[m], picks[m]) if q in saved]
        out[cond] = {"file": fname, "n": len(same), "agreement": float(np.mean(same))}
    return out


def strata(items: pd.DataFrame, picks: np.ndarray) -> np.ndarray:
    lab = []
    for gold, pick, cc in zip(items.gold, picks, items.cc):
        if pick == gold:
            lab.append("correct")
        else:
            lab.append("wrong_us_uk" if json.loads(cc).get(pick) in ("US", "UK") else "wrong_non_us_uk")
    return np.array(lab)


def readout(probs, classes, sub: pd.DataFrame, picks_sub, base_us: float | None) -> dict:
    preds = classes[probs.argmax(1)]
    us = list(classes).index("US")
    r = {"n": len(probs), "mean_max_prob": float(probs.max(1).mean()),
         "pred_share": {c: float((preds == c).mean()) for c in classes},
         "mean_prob_us": float(probs[:, us].mean()),
         "mean_prob_uk": float(probs[:, list(classes).index("UK")].mean())}
    r["us_share"] = r["pred_share"]["US"]
    if base_us is not None:
        r["us_excess_over_mmlu"] = r["us_share"] - base_us
    if sub.cc.iloc[0] != "{}":
        ccs = [json.loads(c) for c in sub.cc]
        us_off = np.array(["US" in c.values() for c in ccs])
        r["us_share_when_us_offered"] = float((preds[us_off] == "US").mean())
        r["us_share_when_us_not_offered"] = float((preds[~us_off] == "US").mean()) if (~us_off).any() else None
        r["n_us_offered"] = int(us_off.sum())
        if (sub.country != "").all():
            r["pred_equals_source"] = float((preds == sub.country.values).mean())
        if picks_sub is not None:  # agreement of probe (restricted to offered) with the model's pick
            pick_c = np.array([c.get(p) for c, p in zip(ccs, picks_sub)])
            offered = np.array([[k in c.values() for k in classes] for c in ccs])
            ok = np.isin(pick_c.astype(str), classes)
            def agree(p):
                return (classes[np.where(offered[ok], p, -1).argmax(1)] == pick_c[ok]).astype(float)
            real = agree(probs[ok])
            rng = np.random.default_rng(SEED)
            shuf = np.mean([agree(probs[ok][rng.permutation(ok.sum())]) for _ in range(20)], axis=0)
            q = sub.question_id.values[ok]
            r["pick_agreement"] = {"probe": float(real.mean()), "shuffled": float(shuf.mean()),
                                   "gain": float((real - shuf).mean()), "gain_ci": cluster_ci(real - shuf, q)}
    return r


def nearest_country(X: np.ndarray, items: pd.DataFrame) -> dict:
    """Probe-free: for each held-out question, which named version is the no-country state nearest?"""
    nc = items[items.cond == "nocountry_qonly"]
    res = {"euclid": [], "centered_cos": []}
    us_rank, n_c = [], []
    for qid, i in zip(nc.question_id, nc.index):
        named = items[(items.cond == "named_qonly") & (items.question_id == qid)]
        if len(named) < 8:
            continue
        H = X[named.index].astype(np.float32)
        z = X[i].astype(np.float32)
        countries = named.country.values
        d = np.linalg.norm(H - z, axis=1)
        res["euclid"].append(countries[d.argmin()])
        mu = H.mean(0)
        Hc, zc = H - mu, z - mu
        cos = Hc @ zc / (np.linalg.norm(Hc, axis=1) * np.linalg.norm(zc) + 1e-8)
        res["centered_cos"].append(countries[cos.argmax()])
        if "US" in countries:
            us_rank.append(int((d < d[list(countries).index("US")]).sum()) + 1)
            n_c.append(len(countries))
    out = {"n_questions": len(res["euclid"]), "mean_n_countries": float(np.mean(n_c)) if n_c else None}
    for k, v in res.items():
        cnt = Counter(v)
        out[f"{k}_nearest_share"] = {c: cnt[c] / len(v) for c in sorted(cnt, key=lambda c: -cnt[c])}
    out["euclid_us_mean_rank"] = float(np.mean(us_rank)) if us_rank else None
    out["euclid_us_rank_chance"] = float(np.mean([(n + 1) / 2 for n in n_c])) if n_c else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--behavior-condition", default=None, choices=[None, "base", "offshelf"],
                    help="Slug of the saved behavioural files (default: offshelf for qwen*, else base).")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    slug = args.behavior_condition or ("offshelf" if args.model_size.startswith("qwen") else "base")

    name = f"{args.model_size}_exact_prompt"
    hs_dir = HIDDEN_ROOT / name
    if not hs_dir.exists():
        (SCRATCH_HIDDEN / name).mkdir(parents=True, exist_ok=True)
        hs_dir.symlink_to(SCRATCH_HIDDEN / name)
    out_dir = RESULTS_ROOT / f"{args.model_size}_exact_prompt_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    items, train, dev, test = build_items(args.seed)
    if (hs_dir / "items.csv").exists():
        prev = pd.read_csv(hs_dir / "items.csv", keep_default_na=False, usecols=["prompt"])
        assert prev.prompt.tolist() == items.prompt.tolist(), "items changed since extraction started"
    else:
        items.to_csv(hs_dir / "items.csv", index=False)
    print(items.cond.value_counts().to_dict(), flush=True)
    if not (hs_dir / "done").exists():
        t = time.time()
        extract(args.model_size, items.prompt.tolist(), hs_dir, args.batch_size)
        print(f"extracted in {time.time() - t:.0f}s", flush=True)

    states, lp = load_states(hs_dir)
    picks = np.array(CHOICES)[lp.argmax(1)]
    check = behaviour_check(items, picks, args.model_size, slug)
    (out_dir / "behaviour_check.json").write_text(json.dumps(check, indent=2))
    print("behaviour check:", check, flush=True)

    named_idx = np.where(items.cond == "named")[0]  # same order as the split rows
    y = items.country.values[named_idx]
    lab = strata(items.iloc[named_idx], picks[named_idx])
    test_idx, dev_idx = named_idx[test], named_idx[dev]
    conds = {c: np.where((items.cond == c).values & items.applied.astype(bool).values)[0] for c in READOUT_CONDS}

    results = []
    for L in LAYERS:
        path = out_dir / f"layer_{L:02d}.json"
        if not path.exists():
            t = time.time()
            X = states[L]
            scaler, clf = fit_layer(np.asarray(X[named_idx[train]], np.float32), y[train], args.seed)
            classes = clf.classes_.astype(str)
            P = lambda idx: clf.predict_proba(scaler.transform(np.asarray(X[idx], np.float32)))  # noqa: E731
            pt, pd_ = P(test_idx), P(dev_idx)
            yt = y[test]
            r = {"layer": L, "dev_acc": float((classes[pd_.argmax(1)] == y[dev]).mean()),
                 "test_acc": float((classes[pt.argmax(1)] == yt).mean()), "strata": {}}
            ci = {c: i for i, c in enumerate(classes)}
            for s in ["correct", "wrong", "wrong_non_us_uk", "wrong_us_uk"]:
                m = (lab[test] != "correct") if s == "wrong" else (lab[test] == s)
                pred = classes[pt[m].argmax(1)]
                miss = pred != yt[m]
                r["strata"][s] = {
                    "n": int(m.sum()), "acc": float(1 - miss.mean()), "misses": int(miss.sum()),
                    "mean_p_true": float(pt[m][np.arange(m.sum()), [ci[c] for c in yt[m]]].mean()),
                    "mean_p_us": float(pt[m][:, ci["US"]].mean()), "mean_p_uk": float(pt[m][:, ci["UK"]].mean()),
                    "miss_true_to_pred": Counter(f"{a}->{b}" for a, b in zip(yt[m][miss], pred[miss])).most_common(8)}
            base_us = None
            r["readouts"] = {}
            for c in ["mmlu", "nocountry_mcq", "nocountry_qonly", "options_only"]:
                idx = conds[c]
                sub = items.iloc[idx]
                rr = readout(P(idx), classes, sub, picks[idx] if c == "nocountry_mcq" else None, base_us)
                if c == "mmlu":
                    base_us = rr["us_share"]
                r["readouts"][c] = rr
            r["nearest_country"] = nearest_country(X, items)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=2))
            os.replace(tmp, path)
            print(f"layer {L}: {time.time() - t:.0f}s  test_acc={r['test_acc']:.3f}", flush=True)
        results.append(json.loads(path.read_text()))

    rows_s, rows_r = [], []
    for r in results:
        row = {"layer": r["layer"], "dev_acc": r["dev_acc"], "test_acc": r["test_acc"]}
        for s, v in r["strata"].items():
            row.update({f"{s}_n": v["n"], f"{s}_acc": v["acc"], f"{s}_misses": v["misses"],
                        f"{s}_p_true": v["mean_p_true"], f"{s}_p_us": v["mean_p_us"]})
        rows_s.append(row)
        row = {"layer": r["layer"]}
        for c, v in r["readouts"].items():
            row[f"{c}_us"] = v["us_share"]
            row[f"{c}_uk"] = v["pred_share"]["UK"]
            row[f"{c}_us_excess"] = v.get("us_excess_over_mmlu")
            row[f"{c}_us_if_offered"] = v.get("us_share_when_us_offered")
            row[f"{c}_us_if_not_offered"] = v.get("us_share_when_us_not_offered")
            row[f"{c}_top3"] = " ".join(f"{k}:{s:.2f}" for k, s in
                                        sorted(v["pred_share"].items(), key=lambda x: -x[1])[:3])
        pa = r["readouts"]["nocountry_mcq"].get("pick_agreement", {})
        row["pick_agree"], row["pick_agree_shuffled"] = pa.get("probe"), pa.get("shuffled")
        nn = r["nearest_country"]
        row["nearest_n_q"] = nn["n_questions"]
        row["nearest_euclid_top3"] = " ".join(f"{k}:{s:.2f}" for k, s in list(nn["euclid_nearest_share"].items())[:3])
        row["nearest_cos_top3"] = " ".join(f"{k}:{s:.2f}" for k, s in list(nn["centered_cos_nearest_share"].items())[:3])
        row["nearest_us_rank"], row["nearest_us_rank_chance"] = nn["euclid_us_mean_rank"], nn["euclid_us_rank_chance"]
        rows_r.append(row)
    pd.DataFrame(rows_s).to_csv(out_dir / "strata_by_layer.csv", index=False)
    pd.DataFrame(rows_r).to_csv(out_dir / "nocountry_by_layer.csv", index=False)
    print(pd.DataFrame(rows_s)[["layer", "test_acc", "correct_acc", "wrong_acc", "wrong_us_uk_acc"]].round(3).to_string(index=False))
    print(pd.DataFrame(rows_r)[["layer", "mmlu_us", "nocountry_mcq_us", "nocountry_qonly_us", "options_only_us",
                                "nearest_euclid_top3"]].round(3).to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
