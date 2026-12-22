"""Open-ended BLEnD: whose culture does the model's free-text answer come from?

Behavioral counterpart of probing/local_language_probe.py. It uses the same
held-out questions and the same four versions (English or local language,
country named or removed). The model writes a short free-text answer, and a
judge model decides which countries' human answers it matches.

Prompts use BLEnD's own short-answer template (inst-4: "Read the following
question and provide a single answer without any explanations.") in the
question's language, so local versions carry no English instruction. The model's
own chat template is used, with no system message, and decoding is greedy.

Judging: BLEnD's annotations give each country's human answers to every
question (data/annotations/{Country}_data.json, with English versions). The
judge (Gemma-4-12B-it, which is neither model under test) sees:
  - the question in English with the country removed,
  - the model's answer,
  - all 16 countries' answer lists, labelled A-P in a random order per item,
    with no country names.
It returns an English translation of the answer and the letters whose lists
contain the same thing. Hiding the country names keeps the judge from favouring
a country it expects. A sample of judgments is written to audit.csv for
manual checking.

Stages are resumable (answers and judgments are appended to JSONL files):
    python -m evaluate.eval_blend_saq generate --model-size 8b_instruct
    python -m evaluate.eval_blend_saq judge    --model-size 8b_instruct
    python -m evaluate.eval_blend_saq analyse  --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATA = PROJECT_ROOT / "data" / "blend_saq" / "data"
ITEMS = PROJECT_ROOT / "outputs" / "probing" / "results" / "8b_instruct_local_language_probe" / "items.csv"
OUT_ROOT = PROJECT_ROOT / "outputs" / "behavioral" / "blend_saq"
JUDGE_SIZE = "gemma4_instruct"
COUNTRIES = ["Algeria", "Assam", "Azerbaijan", "China", "Ethiopia", "Greece", "Indonesia",
             "Iran", "Mexico", "North_Korea", "Northern_Nigeria", "South_Korea", "Spain",
             "UK", "US", "West_Java"]
SIBLING = {"Spain": "Mexico", "Mexico": "Spain", "South_Korea": "North_Korea",
           "North_Korea": "South_Korea"}
LETTERS = "ABCDEFGHIJKLMNOP"
MAX_REF = 10  # most-agreed-upon human answers shown per country


def load_items() -> pd.DataFrame:
    """The local_language_probe items plus the BLEnD inst-4 prompt in the right language."""
    items = pd.read_csv(ITEMS, keep_default_na=False)
    items["stripped_both"] = items["stripped_both"].astype(str).eq("True")
    # Azerbaijan_prompts.csv has two translations of each template; take the first.
    tmpl = {c: pd.read_csv(DATA / "prompts" / f"{c}_prompts.csv").drop_duplicates("id")
               .set_index("id").loc["inst-4"].map(str.strip) for c in COUNTRIES}
    def prompt(r):
        t = tmpl[r.country]
        return (t["Translation"] if r.condition.startswith("local") else t["English"]).replace("{q}", r.question)
    items["gen_prompt"] = items.apply(prompt, axis=1)
    # Judge sees the English question without its country; fall back to the
    # named one where stripping failed (named conditions only).
    en_nc = items[items.condition == "en_nocountry"].set_index(["question_id", "country"])
    en_n = items[items.condition == "en_named"].set_index(["question_id", "country"])
    def judge_q(r):
        k = (r.question_id, r.country)
        return en_nc.loc[k, "question"] if en_nc.loc[k, "stripped_both"] else en_n.loc[k, "question"]
    items["judge_question"] = items.apply(judge_q, axis=1)
    return items


def references() -> dict:
    """{country: {question_id: [english answers, most agreed first]}}"""
    refs = {}
    for c in COUNTRIES:
        d = json.loads((DATA / "annotations" / f"{c}_data.json").read_text())
        refs[c] = {}
        for qid, v in d.items():
            anns = sorted(v["annotations"], key=lambda a: -a["count"])[:MAX_REF]
            refs[c][qid] = ["/".join(dict.fromkeys(a["en_answers"])) for a in anns]
    return refs


def key(*parts) -> str:
    return hashlib.md5("\x1f".join(parts).encode()).hexdigest()


def read_jsonl(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def batched_generate(tokenizer, model, prompts: list[str], max_new_tokens: int, batch_size: int):
    import torch
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    tok.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        yield batch, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run_generation(model_size: str, prompts: dict, path: Path, max_new_tokens: int,
                   batch_size: int, chat_system=None, label="") -> None:
    from evaluate._common import build_chat_prompt, load_model_for_eval, resolve_condition
    done = read_jsonl(path)
    todo = [k for k in prompts if k not in done]
    print(f"[{label}] {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    tokenizer, model = load_model_for_eval(resolve_condition("base", model_size=model_size),
                                           precision="matched_bf16")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Longest first keeps padding low within a batch.
    todo.sort(key=lambda k: -len(prompts[k]))
    texts = {k: build_chat_prompt(tokenizer, prompts[k], system=chat_system) for k in todo}
    by_text = {texts[k]: k for k in todo}
    n = 0
    with path.open("a") as f:
        for batch, outs in batched_generate(tokenizer, model, [texts[k] for k in todo],
                                            max_new_tokens, batch_size):
            for t, o in zip(batch, outs):
                f.write(json.dumps({"key": by_text[t], "output": o}, ensure_ascii=False) + "\n")
            f.flush()
            n += len(batch)
            if n // batch_size % 25 == 0:
                print(f"[{label}] {n}/{len(todo)}", flush=True)
    del model
    import torch
    torch.cuda.empty_cache()


def clean_answer(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^(?:\*\*)?(?:answer|답변|respuesta|jawaban|答案)\s*[:：]\s*", "", text, flags=re.I)
    return text.split("\n")[0].strip().strip("*").strip()


def generate(args) -> None:
    items = load_items()
    items["gen_key"] = [key(p) for p in items.gen_prompt]
    prompts = dict(zip(items.gen_key, items.gen_prompt))
    out = OUT_ROOT / args.model_size
    out.mkdir(parents=True, exist_ok=True)
    run_generation(args.model_size, prompts, out / "answers.jsonl", 48, args.batch_size,
                   label=f"generate {args.model_size}")


JUDGE_TEMPLATE = """You are checking a short answer to a question about everyday culture.

Question: {question}
Answer given: {answer}

Below are lists of answers that people from different places gave to this question. Each list is labelled with a letter.

{lists}

Which lists contain the same thing as the answer given? Count it as the same if it names the same item, practice, place, time or number, including translations, synonyms, spelling variants and the same thing named more or less specifically (e.g. "kimchi stew" and "kimchi jjigae"). Do not count it if the answer is only a broad category that a list item belongs to (e.g. "food", "sports"). If the answer lists several things, count a list if any of them matches. If the answer is empty, a refusal, or says it depends, no list matches.

Reply with exactly two lines and nothing else:
Translation: <the answer given, in English>
Matches: <the matching letters separated by commas, or NONE>"""


def judge(args) -> None:
    items = load_items()
    answers = read_jsonl(OUT_ROOT / args.model_size / "answers.jsonl")
    items["gen_key"] = [key(p) for p in items.gen_prompt]
    missing = (~items.gen_key.isin(answers)).sum()
    if missing:
        sys.exit(f"{missing} items have no answer yet; run generate first")
    refs = references()
    prompts, meta = {}, {}
    for r in items.itertuples():
        ans = clean_answer(answers[r.gen_key]["output"])
        k = key(r.question_id, r.judge_question, ans)
        if k in prompts:
            continue
        order = COUNTRIES[:]
        random.Random(k).shuffle(order)
        lists = "\n".join(f"{LETTERS[i]}: " + "; ".join(refs[c].get(r.question_id, []) or ["(no answers)"])
                          for i, c in enumerate(order))
        prompts[k] = JUDGE_TEMPLATE.format(question=r.judge_question, answer=ans or "(empty)", lists=lists)
        meta[k] = order
    out = OUT_ROOT / args.model_size
    (out / "judge_orders.json").write_text(json.dumps(meta))
    run_generation(JUDGE_SIZE, prompts, out / "judged.jsonl", 64, args.batch_size,
                   label=f"judge {args.model_size}")


def parse_judgment(text: str, order: list[str]):
    tr = re.search(r"Translation:\s*(.*)", text)
    m = re.search(r"Matches:\s*(.*)", text)
    if not m:
        return (tr.group(1).strip() if tr else ""), None
    letters = re.findall(r"\b([A-P])\b", m.group(1).upper()) if "NONE" not in m.group(1).upper() else []
    return (tr.group(1).strip() if tr else ""), sorted({order[LETTERS.index(l)] for l in letters})


def cluster_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 42):
    _, g = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(g, weights=values), np.bincount(g)
    idx = np.random.default_rng(seed).integers(0, len(counts), (n_boot, len(counts)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return [round(float(x), 3) for x in np.percentile(means, [2.5, 97.5])]


def analyse(args) -> None:
    out = OUT_ROOT / args.model_size
    items = load_items()
    answers = read_jsonl(out / "answers.jsonl")
    judged = read_jsonl(out / "judged.jsonl")
    orders = json.loads((out / "judge_orders.json").read_text())
    rows = []
    for r in items.itertuples():
        ans = clean_answer(answers[key(r.gen_prompt)]["output"])
        k = key(r.question_id, r.judge_question, ans)
        tr, matched = parse_judgment(judged[k]["output"], orders[k])
        rows.append({"question_id": r.question_id, "country": r.country, "condition": r.condition,
                     "stripped_both": r.stripped_both, "question": r.question, "answer": ans,
                     "translation": tr, "parsed": matched is not None,
                     "matches": ",".join(matched or [])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "judged_items.csv", index=False)
    print(f"unparsed judgments: {(~df.parsed).sum()} of {len(df)}")
    m = df["matches"].str.split(",")
    df["src"] = [r.country in ms for r, ms in zip(df.itertuples(), m)]
    df["sib"] = [SIBLING.get(r.country, r.country) in ms for r, ms in zip(df.itertuples(), m)]
    df["us"] = m.apply(lambda ms: "US" in ms)
    df["uk"] = m.apply(lambda ms: "UK" in ms)
    df["none"] = df["matches"].eq("")

    keep = df.parsed & (~df.condition.str.contains("nocountry") | df.stripped_both)
    ne = keep & ~df.country.isin(["US", "UK"])
    summ = []
    for cond in ["en_named", "local_named", "en_nocountry", "local_nocountry"]:
        d = df[ne & df.condition.eq(cond)]
        g = d.question_id.values
        row = {"condition": cond, "n": len(d)}
        for col, v in [("source", d.src), ("source_or_samelang", d.src | d.sib), ("us", d.us),
                       ("us_not_source", d.us & ~d.src), ("source_not_us", d.src & ~d.us),
                       ("uk", d.uk), ("no_match", d.none)]:
            row[col] = round(float(v.mean()), 3)
            if col in ("source", "us_not_source"):
                row[col + "_ci"] = cluster_ci(v.values.astype(float), g)
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)

    byc = (df[keep].groupby(["country", "condition"])[["src", "sib", "us", "uk", "none"]]
           .mean().round(3).reset_index())
    byc.to_csv(out / "by_country.csv", index=False)

    # Which countries' answers do English no-country answers match? The
    # question text is the same for every country there, so count each
    # question once.
    en = df[keep & df.condition.eq("en_nocountry")].drop_duplicates("question_id")
    share = {c: round(float(en["matches"].str.split(",").apply(lambda ms: c in ms).mean()), 3)
             for c in COUNTRIES}
    (out / "en_nocountry_match_share.json").write_text(json.dumps(share, indent=2))

    # Audit sample for manual checking
    df[df.parsed].sample(n=min(200, int(df.parsed.sum())), random_state=0)[
        ["question_id", "country", "condition", "question", "answer", "translation", "matches"]
    ].to_csv(out / "audit.csv", index=False)

    print(summ.to_string(index=False))
    print("\nEnglish, no country: share of questions whose answer matches each country's answers")
    print(sorted(share.items(), key=lambda x: -x[1]))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["generate", "judge", "analyse"])
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    {"generate": generate, "judge": judge, "analyse": analyse}[args.stage](args)


if __name__ == "__main__":
    main()
