"""Cache last-token hidden states, at every layer, for BLEnD (question,
candidate-option) probe prompts -- one condition and one model per run.

Model-agnostic: --model-size takes any key from evaluate._common.MODEL_REGISTRY
with an instruct/base split (start with 8b_instruct per the pilot plan).

Resumable: writes one float16 memmap per layer plus a meta.csv (written once,
up front) and a progress.json {"n_done": k}. A rerun with the same --out-dir
and config picks up at n_done; a config mismatch refuses rather than silently
overwriting (append-only extraction, never clobbers an existing cache).

    python -m probing.extract --model-size 8b_instruct --prompt-condition named --subset 500
    python -m probing.extract --model-size 8b_instruct --prompt-condition nocountry --subset 500
    python -m probing.extract --model-size 8b_instruct --prompt-condition options_only --subset 500
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate._common import culture_group, load_model_for_eval, resolve_condition
from evaluate.eval_blend import load_blend
from probing.prompts import LETTERS, NUMBER_LABELS, PROMPT_CONDITIONS, candidate_items, seeded_order

DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs" / "probing" / "hidden_states"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "BLEnD"


def _atomic_write_json(path: Path, obj: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent))
    with open(fd, "w") as f:
        json.dump(obj, f, indent=2)
    Path(tmp).replace(path)


def build_rows(ds, prompt_condition: str, order_seed_tag: str | None,
              label_scheme: str) -> list[dict]:
    """One row per (BLEnD question, candidate letter), in deterministic order."""
    labels = NUMBER_LABELS if label_scheme == "numbers" else LETTERS
    rows = []
    for ex in ds:
        order = seeded_order(ex["MCQID"], order_seed_tag) if order_seed_tag else None
        items, applied = candidate_items(ex, prompt_condition, order=order, labels=labels)
        for item in items:
            rows.append({
                "mcqid": ex["MCQID"],
                "country": ex["country"],
                "group": culture_group(ex["country"]),
                "gold": ex["answer_idx"],
                "letter": item["letter"],
                "option_text": item["option_text"],
                "label": item["label"],
                "nocountry_applied": applied,
                "prompt": item["prompt"],
            })
    return rows


def variant_suffix(order_seed_tag: str | None, label_scheme: str) -> str:
    sfx = f"_order_{order_seed_tag}" if order_seed_tag else ""
    sfx += "_num" if label_scheme == "numbers" else ""
    return sfx


@torch.no_grad()
def hidden_states_for_batch(model, tokenizer, prompts: list[str]) -> list[np.ndarray]:
    """[layer][batch, hidden] fp16 arrays, last real token per example."""
    device = next(model.parameters()).device
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    out = model(**enc, output_hidden_states=True)
    seq_lens = enc["attention_mask"].sum(dim=1)
    last_idx = seq_lens - 1
    b = torch.arange(last_idx.shape[0], device=device)
    return [hs[b, last_idx, :].to(torch.float16).cpu().numpy() for hs in out.hidden_states]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--prompt-condition", required=True, choices=PROMPT_CONDITIONS)
    ap.add_argument("--order-seed-tag", default=None, choices=[None, "order1", "order2"],
                    help="Shuffle displayed option order, seeded by (mcqid, tag). "
                         "Omit for the dataset's own order.")
    ap.add_argument("--label-scheme", default="letters", choices=["letters", "numbers"],
                    help="How displayed options are labeled (A-D vs 1-4). Does not "
                         "affect which candidate text follows 'Answer:'.")
    ap.add_argument("--subset", type=int, default=None, metavar="N",
                    help="First N BLEnD rows (sorted by MCQID) instead of all of them.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--precision", default="matched_bf16", choices=["matched_bf16", "qlora_4bit"])
    ap.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    args = ap.parse_args()

    ds = load_blend(Path(args.data_path)).sort("MCQID")
    if args.subset:
        ds = ds.select(range(min(args.subset, len(ds))))

    rows = build_rows(ds, args.prompt_condition, args.order_seed_tag, args.label_scheme)
    n_total = len(rows)

    sfx = variant_suffix(args.order_seed_tag, args.label_scheme)
    sub_sfx = f"_n{args.subset}" if args.subset else ""
    out_dir = Path(args.out_root) / f"{args.model_size}_{args.prompt_condition}{sfx}{sub_sfx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "meta.csv"
    config_path = out_dir / "config.json"
    progress_path = out_dir / "progress.json"

    if meta_path.exists():
        import pandas as pd
        existing = pd.read_csv(meta_path)
        if len(existing) != n_total or list(existing["mcqid"] + existing["letter"]) != \
                [r["mcqid"] + r["letter"] for r in rows]:
            sys.exit(f"{meta_path} exists and does not match this run's rows. "
                      f"Use a different --out-root or delete the stale cache by hand.")
    else:
        import pandas as pd
        pd.DataFrame(rows)[["mcqid", "country", "group", "gold", "letter",
                            "option_text", "label", "nocountry_applied"]].to_csv(
            meta_path, index=False)

    cond = resolve_condition("base", model_size=args.model_size)
    tokenizer, model = load_model_for_eval(cond, precision=args.precision)
    tokenizer.padding_side = "right"

    probe_hs = hidden_states_for_batch(model, tokenizer, [rows[0]["prompt"]])
    n_layers, hidden_size = len(probe_hs), probe_hs[0].shape[-1]

    run_config = {
        "model_size": args.model_size, "prompt_condition": args.prompt_condition,
        "order_seed_tag": args.order_seed_tag, "label_scheme": args.label_scheme,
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
