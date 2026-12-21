"""Does the question's language tell the model which country it is about?

Uses BLEnD's short-answer questions, which exist in each country's own
language with the same IDs as the English MCQ questions. Four versions of
each held-out question, all as "{question}\\n\\nAnswer:":

    en_named        English translation, country named
    local_named     local language, country named
    en_nocountry    English, country removed
    local_nocountry local language, country removed (probing/local_strip.py)

The country probe is refit exactly as in assumed_country_probe.py (English
named MCQ states, question-ID split, same seed) and applied to all four.

- en_named vs local_named: does the English-trained country direction carry
  over to other languages? en_named also shows the cost of the format change
  (no options, no instruction) on its own.
- en_nocountry vs local_nocountry: with no country named, does the language
  alone move the probe to the source country (and away from the US)?

Only question IDs outside the probe's training split are used. The nocountry
comparison uses only (question, country) pairs stripped in both languages.
Spanish (Spain, Mexico) and Korean (North, South Korea) are each shared by two
countries, so "same language" is also reported. US and UK questions are
English in both versions; they are listed per country but left out of the
language summaries. "Answer:" is English in every version.

Hidden states are cached on first run; each layer's results are saved when
done and skipped on rerun.

    python -m probing.local_language_probe --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from probing.assumed_country_probe import cluster_ci
from probing.local_strip import strip_english, strip_local
from probing.train_country_probe import (HIDDEN_ROOT, RESULTS_ROOT, SEED, cache_dir,
                                         fit_layer, load_cache)
from probing.train_probe import group_split

COUNTRIES = ["Algeria", "Assam", "Azerbaijan", "China", "Ethiopia", "Greece", "Indonesia",
             "Iran", "Mexico", "North_Korea", "Northern_Nigeria", "South_Korea", "Spain",
             "UK", "US", "West_Java"]
CONDITIONS = ["en_named", "local_named", "en_nocountry", "local_nocountry"]
LANGUAGE = {"Algeria": "Arabic", "Assam": "Assamese", "Azerbaijan": "Azerbaijani",
            "China": "Chinese", "Ethiopia": "Amharic", "Greece": "Greek",
            "Indonesia": "Indonesian", "Iran": "Persian", "Mexico": "Spanish",
            "North_Korea": "Korean", "Northern_Nigeria": "Hausa", "South_Korea": "Korean",
            "Spain": "Spanish", "UK": "English", "US": "English", "West_Java": "Sundanese"}
SAME_LANGUAGE = {c: {d for d in COUNTRIES if LANGUAGE[d] == LANGUAGE[c]} for c in COUNTRIES}


def build_items(heldout: set[str]) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    rows = []
    for c in COUNTRIES:
        df = pd.read_csv(hf_hub_download("nayeon212/BLEnD", f"data/questions/{c}_questions.csv",
                                         repo_type="dataset"))
        for qid, local, en in zip(df["ID"], df["Question"], df["Translation"]):
            if qid not in heldout or not isinstance(local, str) or not local.strip():
                continue
            local, en = local.strip(), en.strip()
            en_nc, en_ok = strip_english(en, c)
            loc_nc, loc_ok = strip_local(local, c)
            for cond, text in zip(CONDITIONS, [en, local, en_nc, loc_nc]):
                rows.append({"question_id": qid, "country": c, "condition": cond,
                             "stripped_both": en_ok and loc_ok, "question": text,
                             "prompt": f"{text}\n\nAnswer:"})
    return pd.DataFrame(rows)


def extract(model_size: str, prompts: list[str], out: Path, batch_size: int = 16) -> None:
    from evaluate._common import load_model_for_eval, resolve_condition
    from probing.extract import hidden_states_for_batch
    tokenizer, model = load_model_for_eval(resolve_condition("base", model_size=model_size),
                                           precision="matched_bf16")
    tokenizer.padding_side = "right"
    chunks = []
    for i in range(0, len(prompts), batch_size):
        chunks.append(hidden_states_for_batch(model, tokenizer, prompts[i:i + batch_size]))
        if i // batch_size % 100 == 0:
            print(f"  {i}/{len(prompts)}", flush=True)
    for L in range(len(chunks[0])):
        np.save(out / f"layer_{L:02d}.npy", np.concatenate([c[L] for c in chunks]))
    (out / "done").write_text(str(len(prompts)))


def rate(mask: np.ndarray, qids: np.ndarray) -> dict:
    v = mask.astype(float)
    return {"rate": float(v.mean()), "ci": cluster_ci(v, qids), "n": int(len(v))}


def analyse(items: pd.DataFrame, probs: dict, classes: np.ndarray) -> dict:
    out = {}
    for cond in CONDITIONS:
        it, p = items[items.condition == cond], probs[cond]
        keep = it["stripped_both"].values if "nocountry" in cond else np.ones(len(it), bool)
        it, p = it[keep], p[keep]
        pred = classes[p.argmax(1)]
        src, qids = it["country"].values, it["question_id"].values
        same_lang = np.array([pr in SAME_LANGUAGE[s] for pr, s in zip(pred, src)])
        non_en = ~np.isin(src, ["US", "UK"])
        out[cond] = {
            "non_english": {
                "source": rate(pred[non_en] == src[non_en], qids[non_en]),
                "same_language": rate(same_lang[non_en], qids[non_en]),
                "us": rate(pred[non_en] == "US", qids[non_en]),
                "uk": rate(pred[non_en] == "UK", qids[non_en]),
                "pred_share": {c: float((pred[non_en] == c).mean()) for c in classes},
            },
            "by_country": {c: {"n": int((src == c).sum()),
                               "source": float((pred[src == c] == c).mean()),
                               "same_language": float(same_lang[src == c].mean()),
                               "us": float((pred[src == c] == "US").mean()),
                               "top": pd.Series(pred[src == c]).value_counts(normalize=True)
                                        .head(3).round(3).to_dict()}
                           for c in COUNTRIES},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    meta, named, _ = load_cache(cache_dir(args.model_size, None, "named"))
    meta["question_id"] = meta["mcqid"].str.rsplit("_", n=1).str[0]
    train, _, _ = group_split(meta, args.seed, group_col="question_id")
    train_ids = set(meta["question_id"].iloc[train])
    y = meta["country"]

    out_dir = RESULTS_ROOT / f"{args.model_size}_local_language_probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    hs_dir = HIDDEN_ROOT / f"{args.model_size}_local_language"
    hs_dir.mkdir(parents=True, exist_ok=True)

    if (hs_dir / "items.csv").exists():
        items = pd.read_csv(hs_dir / "items.csv", keep_default_na=False)
        items["stripped_both"] = items["stripped_both"].astype(str).eq("True")
    else:
        from huggingface_hub import hf_hub_download
        all_ids = set(pd.read_csv(hf_hub_download("nayeon212/BLEnD", "data/questions/US_questions.csv",
                                                  repo_type="dataset"))["ID"])
        items = build_items(all_ids - train_ids)
        items.to_csv(hs_dir / "items.csv", index=False)
    items.to_csv(out_dir / "items.csv", index=False)
    print(f"{len(items)} prompts; {items.question_id.nunique()} held-out question IDs; "
          f"stripped in both languages: "
          f"{items[items.condition == 'local_nocountry'].groupby('country').stripped_both.sum().to_dict()}",
          flush=True)
    if not (hs_dir / "done").exists():
        t = time.time()
        extract(args.model_size, items["prompt"].tolist(), hs_dir)
        print(f"extracted in {time.time() - t:.0f}s", flush=True)

    idx = {c: np.where(items.condition.values == c)[0] for c in CONDITIONS}
    results = []
    for L in range(len(named)):
        path = out_dir / f"layer_{L:02d}.json"
        if not path.exists():
            t = time.time()
            X = np.asarray(named[L], dtype=np.float32)
            scaler, clf = fit_layer(X[train], y.iloc[train], args.seed)
            H = np.load(hs_dir / f"layer_{L:02d}.npy").astype(np.float32)
            probs = {c: clf.predict_proba(scaler.transform(H[i])) for c, i in idx.items()}
            classes = clf.classes_.astype(str)
            np.savez_compressed(out_dir / f"layer_{L:02d}_probs.npz", classes=classes,
                                **{c: p.astype(np.float32) for c, p in probs.items()})
            r = {"layer": L, **analyse(items, probs, classes)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=2, ensure_ascii=False))
            os.replace(tmp, path)
            print(f"layer {L}: {time.time() - t:.0f}s", flush=True)
        results.append(json.loads(path.read_text()))

    rows, crow = [], []
    for r in results:
        row = {"layer": r["layer"]}
        for c in CONDITIONS:
            ne = r[c]["non_english"]
            row[f"{c}_source"] = ne["source"]["rate"]
            row[f"{c}_samelang"] = ne["same_language"]["rate"]
            row[f"{c}_us"] = ne["us"]["rate"]
            row[f"{c}_uk"] = ne["uk"]["rate"]
        lo, hi = r["local_nocountry"]["non_english"]["source"]["ci"]
        row["local_nocountry_source_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(row)
        for c in CONDITIONS:
            for k, v in r[c]["by_country"].items():
                crow.append({"layer": r["layer"], "condition": c, "country": k, "n": v["n"],
                             "source": v["source"], "same_language": v["same_language"],
                             "us": v["us"], "top3": " ".join(f"{a}:{b:.2f}" for a, b in v["top"].items())})
    pd.DataFrame(rows).to_csv(out_dir / "by_layer.csv", index=False)
    pd.DataFrame(crow).to_csv(out_dir / "by_country.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
