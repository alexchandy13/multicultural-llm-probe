"""Does the hidden state still favour the right option when the model picks a wrong one?

Candidate-level probe on the exact behavioural BLEnD prompt (neutral few-shot
prefix, '{"answer_choice":"' suffix; see exact_prompt_probe.py). Each question
becomes 4 prompts, each ending in one answer letter, i.e. the model's own
output token for that choice. The hidden state at that letter is probed for
"this option is the right answer for the named country". The model's own
pick is read from the same forward pass (the logits just before the letter
are exactly the behavioural scores).

Key measure, on held-out questions the model gets WRONG: how often does the
probe rank the correct option first ("recovery"), and above the model's pick?
Split into wrong picks that are US/UK-sourced vs other wrong picks.

Baselines, all on the same items:
  model_second_choice  the model's own second-ranked letter is the right one
  options_only         same probe trained on prompts with the question removed
                       (option popularity/plausibility, no country)
  shuffled             probe trained on a random "correct" letter per prompt

Training uses one MCQ variant per (question ID, country) from the training
question IDs; evaluation uses every held-out variant. Split by question ID,
as everywhere else. Writes only to new directories ({model}_candidate_exact*)
and refuses to reuse a cache built from different prompts.

    python -m probing.candidate_exact_probe --model-size 8b_instruct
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

from evaluate.eval_blend import (_BLEND_INST, CHOICES, SCORING_SUFFIX, build_neutral_fewshot_prefix,
                                 load_blend)
from probing.assumed_country_probe import cluster_ci
from probing.extract import DEFAULT_DATA_PATH
from probing.train_country_probe import HIDDEN_ROOT, RESULTS_ROOT, SEED
from probing.train_probe import group_split

LAYERS = [8, 16, 20, 24, 32]
SCRATCH_HIDDEN = Path("/fs/nexus-scratch") / os.environ.get("USER", "achandy") / \
    "multicultural-llm-probe/outputs/probing/hidden_states"


def build_items(seed: int) -> pd.DataFrame:
    prefix = build_neutral_fewshot_prefix()
    ds = load_blend(DEFAULT_DATA_PATH)
    rows = []
    for ex in ds:
        cc = ex["choice_countries"]
        rows.append({"mcqid": ex["MCQID"], "country": ex["country"], "gold": ex["answer_idx"],
                     "cc": cc if isinstance(cc, str) else json.dumps(dict(cc)), "raw": ex["prompt"]})
    q = pd.DataFrame(rows)
    q["question_id"] = q["mcqid"].str.rsplit("_", n=1).str[0]
    train, dev, test = group_split(q, seed, group_col="question_id")
    q["split"] = ""
    q.loc[q.index[train], "split"] = "train"
    q.loc[q.index[dev], "split"] = "dev"
    q.loc[q.index[test], "split"] = "test"
    # training: one variant per (question ID, country), to keep the cache small
    tr = q[q.split == "train"].groupby(["question_id", "country"], sort=False).head(1)
    q = pd.concat([tr, q[q.split != "train"]])

    items = []
    for r in q.to_dict("records"):
        _, rest = r["raw"].split("\n\nA.", 1)
        bodies = {"named": r["raw"], "options_only": f"{_BLEND_INST.strip()}\n\nA.{rest}"}
        for cond, body in bodies.items():
            for letter in CHOICES:
                items.append({**{k: r[k] for k in ["mcqid", "question_id", "country", "gold", "cc", "split"]},
                              "cond": cond, "letter": letter, "label": int(letter == r["gold"]),
                              "prompt": prefix + body + SCORING_SUFFIX + letter})
    return pd.DataFrame(items)


def extract(model_size: str, prompts: list[str], hs_dir: Path, batch_size: int) -> None:
    """Hidden state at the appended letter, plus A-D log-probs one position earlier."""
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
        H = model(**tokenizer(["x"], return_tensors="pt").to(device),
                  output_hidden_states=True).hidden_states[0].shape[-1]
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
            # sanity: the last token must be the appended letter on its own
            assert (enc["input_ids"][b, last].cpu().numpy()[:, None] == np.array(letter_ids)[None]).any(1).all(), \
                "appended letter did not tokenize as a single letter token"
            lp[idx] = out.logits[b, last - 1].float().log_softmax(-1)[:, letter_ids].cpu().numpy()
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


def fit(X, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000, C=0.1, random_state=seed).fit(sc.transform(X), y)
    return lambda Z: clf.decision_function(sc.transform(Z))


def per_question(items: pd.DataFrame, idx: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Rows of `items` come in blocks of 4 letters; reshape to one row per question."""
    sub = items.iloc[idx]
    assert (sub.letter.values.reshape(-1, 4) == np.array(CHOICES)).all()
    return pd.DataFrame({"mcqid": sub.mcqid.values[::4], "question_id": sub.question_id.values[::4],
                         "gold": sub.gold.values[::4], "cc": sub.cc.values[::4]}), score.reshape(-1, 4)


def summarise(q: pd.DataFrame, scores: dict[str, np.ndarray], model_lp: np.ndarray) -> dict:
    letters = np.array(CHOICES)
    gi = np.array([CHOICES.index(g) for g in q.gold])
    pick = model_lp.argmax(1)
    second = np.argsort(-model_lp, 1)[:, 1]
    pick_country = np.array([json.loads(c).get(letters[p]) for c, p in zip(q.cc, pick)])
    groups = {"all": np.ones(len(q), bool), "model_correct": pick == gi, "model_wrong": pick != gi,
              "wrong_us_uk": (pick != gi) & np.isin(pick_country, ["US", "UK"]),
              "wrong_non_us_uk": (pick != gi) & ~np.isin(pick_country, ["US", "UK"])}
    out = {"model_accuracy": float((pick == gi).mean())}
    for g, m in groups.items():
        r = {"n": int(m.sum())}
        if not m.any():
            out[g] = r
            continue
        r["model_second_choice_is_gold"] = float((second[m] == gi[m]).mean())
        for name, s in scores.items():
            top = s.argmax(1)
            hit = (top[m] == gi[m]).astype(float)
            above = (s[m, gi[m]] > s[m, pick[m]]).astype(float)
            r[name] = {"top_is_gold": float(hit.mean()), "top_is_gold_ci": cluster_ci(hit, q.question_id.values[m]),
                       "gold_above_model_pick": float(above.mean()),
                       "top_is_model_pick": float((top[m] == pick[m]).mean())}
        out[g] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    name = f"{args.model_size}_candidate_exact"
    hs_dir = HIDDEN_ROOT / name
    if not hs_dir.exists():
        (SCRATCH_HIDDEN / name).mkdir(parents=True, exist_ok=True)
        hs_dir.symlink_to(SCRATCH_HIDDEN / name)
    out_dir = RESULTS_ROOT / f"{args.model_size}_candidate_exact_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = build_items(args.seed)
    if (hs_dir / "items.csv").exists():
        prev = pd.read_csv(hs_dir / "items.csv", keep_default_na=False, usecols=["prompt"])
        assert prev.prompt.tolist() == items.prompt.tolist(), "items changed since extraction started"
    else:
        items.to_csv(hs_dir / "items.csv", index=False)
    print(items.groupby(["cond", "split"]).size().to_dict(), flush=True)
    if not (hs_dir / "done").exists():
        t = time.time()
        extract(args.model_size, items.prompt.tolist(), hs_dir, args.batch_size)
        print(f"extracted in {time.time() - t:.0f}s", flush=True)

    cfg = json.loads((hs_dir / "config.json").read_text())
    N, H = cfg["n"], cfg["hidden_size"]
    lp = np.array(np.memmap(hs_dir / "letter_logprobs.dat", dtype=np.float32, mode="r", shape=(N, 4)))
    ix = {(c, s): np.where((items.cond == c).values & (items.split == s).values)[0]
          for c in ["named", "options_only"] for s in ["train", "dev", "test"]}
    held = {c: np.concatenate([ix[(c, "dev")], ix[(c, "test")]]) for c in ["named", "options_only"]}
    q, _ = per_question(items, held["named"], np.zeros(len(held["named"])))
    model_lp = lp[held["named"]][::4]  # same 4 logits on each of the 4 rows of a question
    rng = np.random.default_rng(args.seed)
    y_tr = items.label.values[ix[("named", "train")]]
    y_shuf = (np.repeat(rng.integers(0, 4, len(y_tr) // 4), 4) == np.tile(np.arange(4), len(y_tr) // 4)).astype(int)

    results = []
    for L in LAYERS:
        path = out_dir / f"layer_{L:02d}.json"
        if not path.exists():
            t = time.time()
            X = np.memmap(hs_dir / f"layer_{L:02d}.dat", dtype=np.float16, mode="r", shape=(N, H))
            get = lambda i: np.asarray(X[i], np.float32)  # noqa: E731
            scores = {}
            for name_, cond, y in [("probe", "named", y_tr), ("shuffled", "named", y_shuf),
                                   ("options_only", "options_only", items.label.values[ix[("options_only", "train")]])]:
                f = fit(get(ix[(cond, "train")]), y, args.seed)
                scores[name_] = f(get(held[cond])).reshape(-1, 4)
            r = {"layer": L, **summarise(q, scores, model_lp)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=2))
            os.replace(tmp, path)
            print(f"layer {L}: {time.time() - t:.0f}s", flush=True)
        results.append(json.loads(path.read_text()))

    rows = []
    for r in results:
        for g in ["all", "model_correct", "model_wrong", "wrong_us_uk", "wrong_non_us_uk"]:
            v = r[g]
            row = {"layer": r["layer"], "group": g, "n": v["n"], "model_second_is_gold": v.get("model_second_choice_is_gold")}
            for s in ["probe", "options_only", "shuffled"]:
                if s in v:
                    row[f"{s}_top_is_gold"] = v[s]["top_is_gold"]
                    row[f"{s}_gold_above_pick"] = v[s]["gold_above_model_pick"]
            row["probe_ci"] = v.get("probe", {}).get("top_is_gold_ci")
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "by_layer.csv", index=False)
    print(f"model accuracy on held-out: {results[0]['model_accuracy']:.3f}")
    print(df.round(3).to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
