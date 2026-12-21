"""Control for probing/assumed_country_probe.py: apply the same named-trained
country probe to prompts with no cultural content (MMLU math/science, in the
same BLEnD MCQ format). If the probe still predicts "US" about as often as on
nocountry BLEnD prompts, that lean reflects where the probe puts states with
no country signal, not a cultural assumption.

The probe is refit exactly as in assumed_country_probe.py (same named cache,
same question-ID split, same seed), so the two are directly comparable.
Questions naming a country or nationality are dropped. Each layer is saved
when done; rerunning skips saved layers (extraction is redone if any are
missing).

    python -m probing.assumed_country_control --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.eval_blend import _BLEND_INST
from probing.train_country_probe import RESULTS_ROOT, SEED, cache_dir, fit_layer, load_cache
from probing.train_probe import group_split

SUBJECTS = ["elementary_mathematics", "high_school_mathematics", "high_school_physics",
            "high_school_chemistry", "high_school_biology", "conceptual_physics",
            "college_physics", "college_chemistry", "college_biology", "astronomy",
            "computer_security", "machine_learning"]
# Drop anything that names a place or nationality, so "no cultural content" holds.
PLACE_RX = re.compile(
    r"\b(america\w*|u\.?s\.?a?|united states|british|britain|england|english|uk|"
    r"china|chinese|korea\w*|japan\w*|india\w*|assam\w*|indonesia\w*|java\w*|spain|"
    r"spanish|mexic\w*|greece|greek|iran\w*|algeria\w*|ethiopia\w*|nigeria\w*|"
    r"azerbaijan\w*|france|french|german\w*|europe\w*|africa\w*|asia\w*|canad\w*|"
    r"russia\w*|ital\w*|countr\w*|nation\w*|cultur\w*|state of)\b", re.I)


def build_prompts() -> pd.DataFrame:
    from datasets import load_dataset
    rows = []
    for s in SUBJECTS:
        for i, ex in enumerate(load_dataset("cais/mmlu", s, split="test")):
            text = ex["question"] + " " + " ".join(ex["choices"])
            if PLACE_RX.search(text):
                continue
            block = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", ex["choices"]))
            rows.append({"id": f"{s}_{i}", "subject": s,
                         "prompt": f"{ex['question'].strip()}{_BLEND_INST}\n\n{block}\n\nAnswer:"})
    return pd.DataFrame(rows)


def extract(model_size: str, prompts: list[str], batch_size: int = 8) -> list[np.ndarray]:
    from evaluate._common import load_model_for_eval, resolve_condition
    from probing.extract import hidden_states_for_batch
    tokenizer, model = load_model_for_eval(resolve_condition("base", model_size=model_size),
                                           precision="matched_bf16")
    tokenizer.padding_side = "right"
    chunks = [hidden_states_for_batch(model, tokenizer, prompts[i:i + batch_size])
              for i in range(0, len(prompts), batch_size)]
    return [np.concatenate([c[L] for c in chunks]) for L in range(len(chunks[0]))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out_dir = RESULTS_ROOT / f"{args.model_size}_assumed_country_control_mmlu"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, named, _ = load_cache(cache_dir(args.model_size, None, "named"))
    meta["question_id"] = meta["mcqid"].str.rsplit("_", n=1).str[0]
    train, _, _ = group_split(meta, args.seed, group_col="question_id")
    y = meta["country"]

    paths = [out_dir / f"layer_{L:02d}.json" for L in range(len(named))]
    if not all(p.exists() for p in paths):
        df = build_prompts()
        df[["id", "subject"]].to_csv(out_dir / "questions.csv", index=False)
        print(f"{len(df)} MMLU questions after dropping place/nationality mentions", flush=True)
        ctrl = extract(args.model_size, df["prompt"].tolist())
        print("extracted", flush=True)

    for L, path in enumerate(paths):
        if path.exists():
            continue
        t = time.time()
        X = np.asarray(named[L], dtype=np.float32)
        scaler, clf = fit_layer(X[train], y.iloc[train], args.seed)
        probs = clf.predict_proba(scaler.transform(ctrl[L].astype(np.float32)))
        classes = clf.classes_.astype(str)
        preds = classes[probs.argmax(1)]
        r = {"layer": L, "n": len(probs), "mean_max_prob": float(probs.max(1).mean()),
             "pred_share": {c: float((preds == c).mean()) for c in classes},
             "mean_prob": dict(zip(classes, map(float, probs.mean(0))))}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, indent=2))
        os.replace(tmp, path)
        print(f"layer {L}: {time.time() - t:.0f}s", flush=True)

    # side by side with the nocountry BLEnD result from assumed_country_probe.py
    nc_dir = RESULTS_ROOT / f"{args.model_size}_assumed_country_probe"
    rows = []
    for L, path in enumerate(paths):
        c = json.loads(path.read_text())
        ncp = nc_dir / f"layer_{L:02d}.json"
        nc = json.loads(ncp.read_text()) if ncp.exists() else None
        top = sorted(c["pred_share"].items(), key=lambda x: -x[1])[:3]
        rows.append({"layer": L, "mmlu_us": c["pred_share"]["US"], "mmlu_uk": c["pred_share"]["UK"],
                     "mmlu_top3": " ".join(f"{k}:{v:.2f}" for k, v in top),
                     "mmlu_mean_max_prob": c["mean_max_prob"],
                     "nocountry_us": nc and nc["pred_share"]["US"], "nocountry_uk": nc and nc["pred_share"]["UK"],
                     "nocountry_mean_max_prob": nc and nc["mean_max_prob"]})
    pd.DataFrame(rows).to_csv(out_dir / "by_layer.csv", index=False)
    print((out_dir / "by_layer.csv").read_text())
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
