"""Cache last-token hidden states, at every layer, for BLEnD NAMED-condition
*base* prompts (question + options, up to "Answer:" -- no candidate option
appended), one row per question, labeled by the question's own named
country.

Distinct from probing/extract.py: that script appends each candidate option
and labels rows by correctness-for-country (4 rows/question). This script
caches ONE hidden state per question, labeled by country identity, to test
whether the named country stays linearly decodable from the hidden state at
decision-time even when the model's named-condition answer is wrong and the
wrong pick is US/UK-sourced ("override") -- versus decodability dropping
specifically there ("representation loss").

--prompt-condition nocountry caches the same base prompts with the country
stripped from the question (probing.prompts nocountry condition), as a
control: how much country identity is decodable without the name itself.

Resumable, same memmap/progress.json scheme as extract.py.

    python -m probing.extract_country_probe --model-size 8b_instruct --subset 500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate._common import culture_group, load_model_for_eval, resolve_condition
from evaluate.eval_blend import load_blend
from probing.extract import _atomic_write_json, hidden_states_for_batch
from probing.prompts import build_base_prompt

DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs" / "probing" / "hidden_states"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "BLEnD"


def build_rows(ds, condition: str = "named") -> list[dict]:
    """One row per BLEnD question, base prompt only, in the given condition."""
    rows = []
    for ex in ds:
        prompt, applied = build_base_prompt(ex, condition)
        rows.append({
            "mcqid": ex["MCQID"],
            "country": ex["country"],
            "group": culture_group(ex["country"]),
            "gold": ex["answer_idx"],
            "nocountry_applied": applied,
            "prompt": prompt,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--subset", type=int, default=None, metavar="N",
                    help="First N BLEnD rows (sorted by MCQID) instead of all of them.")
    ap.add_argument("--prompt-condition", default="named", choices=["named", "nocountry"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--precision", default="matched_bf16", choices=["matched_bf16", "qlora_4bit"])
    ap.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    args = ap.parse_args()

    ds = load_blend(Path(args.data_path)).sort("MCQID")
    if args.subset:
        ds = ds.select(range(min(args.subset, len(ds))))

    rows = build_rows(ds, args.prompt_condition)
    n_total = len(rows)

    sub_sfx = f"_n{args.subset}" if args.subset else ""
    out_dir = Path(args.out_root) / f"{args.model_size}_{args.prompt_condition}_country_identity{sub_sfx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "meta.csv"
    config_path = out_dir / "config.json"
    progress_path = out_dir / "progress.json"

    import pandas as pd
    if meta_path.exists():
        existing = pd.read_csv(meta_path, dtype={"mcqid": str})
        if len(existing) != n_total or list(existing["mcqid"]) != [r["mcqid"] for r in rows]:
            sys.exit(f"{meta_path} exists and does not match this run's rows. "
                      f"Use a different --out-root or delete the stale cache by hand.")
    else:
        pd.DataFrame(rows)[["mcqid", "country", "group", "gold", "nocountry_applied"]].to_csv(
            meta_path, index=False)

    cond = resolve_condition("base", model_size=args.model_size)
    tokenizer, model = load_model_for_eval(cond, precision=args.precision)
    tokenizer.padding_side = "right"

    probe_hs = hidden_states_for_batch(model, tokenizer, [rows[0]["prompt"]])
    n_layers, hidden_size = len(probe_hs), probe_hs[0].shape[-1]

    run_config = {
        "model_size": args.model_size, "prompt_condition": f"{args.prompt_condition}_country_identity",
        "subset": args.subset, "batch_size": args.batch_size, "precision": args.precision,
        "n_total": n_total, "n_layers": n_layers, "hidden_size": hidden_size,
        "dtype": "float16",
    }
    if config_path.exists():
        prior = json.loads(config_path.read_text())
        if prior != run_config:
            sys.exit(f"{config_path} exists with a different config than this run "
                      f"produced:\nexisting={prior}\nthis run ={run_config}\n"
                      f"Use a different --out-root.")
    else:
        _atomic_write_json(config_path, run_config)

    layer_paths = [out_dir / f"layer_{l:02d}.dat" for l in range(n_layers)]
    mode = "r+" if layer_paths[0].exists() else "w+"
    layers = [np.memmap(p, dtype=np.float16, mode=mode, shape=(n_total, hidden_size))
              for p in layer_paths]

    n_done = json.loads(progress_path.read_text())["n_done"] if progress_path.exists() else 0
    print(f"{out_dir}: resuming at {n_done}/{n_total}" if n_done else
          f"{out_dir}: starting, {n_total} rows, {n_layers} layers x {hidden_size}d")

    prompts = [r["prompt"] for r in rows]
    bs = args.batch_size
    for start in range(n_done, n_total, bs):
        batch = prompts[start:start + bs]
        vecs = hidden_states_for_batch(model, tokenizer, batch)
        for layer, v in zip(layers, vecs):
            layer[start:start + len(batch)] = v
        for layer in layers:
            layer.flush()
        n_done = start + len(batch)
        _atomic_write_json(progress_path, {"n_done": n_done})
        print(f"  {n_done}/{n_total}", end="\r")
    print(f"\nwrote {out_dir} ({n_done}/{n_total})")


if __name__ == "__main__":
    main()
