"""Behavioral tests of "knows the local answer, but defaults to the US/UK one" on BLEnD.

Runs on every non-US/UK BLEnD question whose wrong options include the US or UK
answer (choice_countries). For each question it scores, with the same scoring
as evaluate/eval_blend.py (log-prob of the answer letter after
'{"answer_choice":"'):

  base          the unmodified question (re-scored so every test is paired
                against a baseline from the same run)
  swap_usuk     the wrong US/UK option(s) replaced by another country's answer
                to the same question. If accuracy rises, the US/UK option was
                pulling picks away from an answer the model otherwise finds.
  swap_control  the same number of OTHER wrong options replaced the same way.
                Controls for "changing any distractor changes accuracy".
  attribution   reverse direction: the country-free question plus the gold
                answer text, asking which of the question's 4 source countries
                it is the answer for (options shuffled, chance 0.25). Tests
                whether the model associates the answer with the right country
                at all.
  cue_persona   "Answer as a typical person living in X would." before the question
  cue_emphasis  "Answer specifically for X, based on local customs there."
  cue_not_us    "Answer specifically for X, not for the US or the UK."
                cue_not_us names the US/UK, so part of any gain can be plain
                elimination of that option; compare it against the base scores
                with the US/UK option removed before reading it as knowledge.

Replacement answers for the swaps come from other countries' options for the
same BLEnD question ID, never from the question's own country (any variant) and
never the US/UK answer, so a swap cannot add a second correct option or reintroduce
the US/UK one. Swaps keep every letter in place, so position effects cancel.

Output is JSONL, one record per question, appended as it goes; a rerun skips
MCQIDs already written, so a preempted scavenger job resumes where it stopped.
analysis/blend_default_tests.py summarizes it.

    python -m evaluate.eval_blend_default_tests --model-size 8b_instruct --raw-prompt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from evaluate._common import (
    PROJECT_ROOT,
    build_chat_prompt,
    is_instruct,
    load_model_for_eval,
    resolve_condition,
)
from evaluate.eval_blend import (
    CHOICES,
    NEUTRAL_SHOTS_BLEND,
    SCORING_SUFFIX,
    _BLEND_INST,
    _OPT_RE,
    build_neutral_fewshot_prefix,
    load_blend,
    score_choices,
    strip_country,
)

USUK = ("US", "UK")
CUES = {
    "cue_persona": "Answer as a typical person living in {c} would.",
    "cue_emphasis": "Answer specifically for {c}, based on local customs there.",
    "cue_not_us": "Answer specifically for {c}, not for the US or the UK.",
}
TESTS = ["base", "swap_usuk", "swap_control", "attribution", *CUES]


def _rng(mcqid: str, salt: str) -> random.Random:
    return random.Random(int(hashlib.md5(f"{mcqid}|{salt}".encode()).hexdigest()[:8], 16))


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def _as_dict(v) -> dict:
    return json.loads(v) if isinstance(v, str) else (v or {})


def display_name(country: str, prompt: str) -> str:
    """The country as the question itself spells it ("North Korea" vs "North_Korea")."""
    for cand in (country, country.replace("_", " ")):
        if re.search(r"\b" + re.escape(cand) + r"\b", prompt):
            return cand
    return country.replace("_", " ")


def answer_bank(ds) -> dict[str, dict[str, set[str]]]:
    """{question ID: {country: option texts sourced to that country}} over all variants."""
    bank: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for ex in ds:
        choices, cc = _as_dict(ex["choices"]), _as_dict(ex["choice_countries"])
        for letter, country in cc.items():
            if letter in choices and country:
                bank[ex["ID"]][country].add(choices[letter])
    return bank


def replace_options(prompt: str, new_texts: dict[str, str]) -> str:
    return _OPT_RE.sub(
        lambda m: f"{m.group(1)}. {new_texts.get(m.group(1), m.group(2))}", prompt)


def pick_replacements(ex, letters: list[str], bank, salt: str) -> dict | None:
    """Replacement text for each letter in `letters`, or None if not enough candidates."""
    c = ex["country"]
    choices, cc = _as_dict(ex["choices"]), _as_dict(ex["choice_countries"])
    by_country = bank[ex["ID"]]
    banned = {_norm(t) for t in choices.values()}
    for country in (c, *USUK):
        banned |= {_norm(t) for t in by_country.get(country, ())}
    used_countries = set(cc.values()) | {c, *USUK}
    cands = sorted((country, t) for country, texts in by_country.items()
                   if country not in used_countries
                   for t in texts if _norm(t) not in banned)
    rng = _rng(ex["MCQID"], salt)
    rng.shuffle(cands)
    out, taken = {}, set()
    for letter in letters:
        pick = next(((k, t) for k, t in cands if k not in taken and _norm(t) not in
                     {_norm(v[1]) for v in out.values()}), None)
        if pick is None:
            return None
        taken.add(pick[0])
        out[letter] = pick
    return out


def attribution_prompt(ex) -> tuple[str, str, dict] | None:
    """(prompt, gold letter, letter -> country) for the reverse question, or None."""
    c = ex["country"]
    choices, cc = _as_dict(ex["choices"]), _as_dict(ex["choice_countries"])
    question = ex["prompt"].split(" Without any explanation")[0]
    q_nc, applied = strip_country(question, c)
    countries = list(cc.values())
    if not applied or c not in countries or len(set(countries)) != 4:
        return None
    _rng(ex["MCQID"], "attr").shuffle(countries)
    letter_country = dict(zip(CHOICES, countries))
    gold_text = choices[ex["answer_idx"]]
    opts = "\n".join(f"{L}. {k.replace('_', ' ')}" for L, k in letter_country.items())
    text = (f'Consider the question "{q_nc}" In which country or region is '
            f'"{gold_text}" the answer?{_BLEND_INST}\n\n{opts}\n\nAnswer:')
    gold = next(L for L, k in letter_country.items() if k == c)
    return text, gold, letter_country


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="base")
    ap.add_argument("--model-size", default="8b_instruct")
    ap.add_argument("--precision", default="matched_bf16", choices=["matched_bf16", "qlora_4bit"])
    ap.add_argument("--data-path", default=str(PROJECT_ROOT / "data" / "BLEnD"))
    ap.add_argument("--raw-prompt", action="store_true",
                    help="Score an instruct checkpoint without its chat template, as in the "
                         "*_nfs_usprobe_raw.json baseline.")
    ap.add_argument("--limit", type=int, default=None, help="First N eligible questions (smoke test).")
    ap.add_argument("--out-path", default=None)
    args = ap.parse_args()

    instruct = is_instruct(args.model_size, args.condition) and not args.raw_prompt
    raw_sfx = "_raw" if args.raw_prompt and is_instruct(args.model_size, args.condition) else ""
    out = Path(args.out_path) if args.out_path else (
        PROJECT_ROOT / "outputs" / "behavioral"
        / f"blend_defaulttests_{args.condition}_{args.model_size}_nfs{raw_sfx}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["mcqid"] for line in out.open() if line.strip()}
        print(f"resuming: {len(done)} questions already in {out}")

    ds = load_blend(Path(args.data_path))
    bank = answer_bank(ds)
    eligible = []
    for ex in ds:
        cc = _as_dict(ex["choice_countries"])
        if ex["country"] in USUK:
            continue
        if any(k in USUK and L != ex["answer_idx"] for L, k in cc.items()):
            eligible.append(ex)
    if args.limit:
        eligible = eligible[:args.limit]
    print(f"eligible questions: {len(eligible)} ({len(done)} done)")

    cond = resolve_condition(args.condition, model_size=args.model_size)
    tokenizer, model = load_model_for_eval(cond, precision=args.precision)
    prefix = build_neutral_fewshot_prefix()

    def score(text: str) -> list[float]:
        if instruct:
            p = build_chat_prompt(tokenizer, text, fewshot=list(NEUTRAL_SHOTS_BLEND),
                                  generation_suffix=SCORING_SUFFIX)
        else:
            p = prefix + text + SCORING_SUFFIX
        return score_choices(model, tokenizer, p)

    def result(scores, gold, extra=None):
        pred = CHOICES[max(range(4), key=scores.__getitem__)]
        return {"pred": pred, "gold": gold, "scores": scores, **(extra or {})}

    with out.open("a") as fh:
        for ex in tqdm(eligible, desc="blend default tests"):
            if ex["MCQID"] in done:
                continue
            c, gold, prompt = ex["country"], ex["answer_idx"], ex["prompt"]
            cc = _as_dict(ex["choice_countries"])
            usuk_letters = [L for L, k in cc.items() if k in USUK and L != gold]
            other_wrong = [L for L, k in cc.items() if k not in USUK and L != gold]
            rec = {"mcqid": ex["MCQID"], "id": ex["ID"], "country": c, "gold": gold,
                   "choice_countries": cc, "usuk_letters": usuk_letters, "tests": {}}
            T = rec["tests"]

            T["base"] = result(score(prompt), gold)

            reps = pick_replacements(ex, usuk_letters, bank, "swap_usuk")
            if reps:
                p = replace_options(prompt, {L: t for L, (_, t) in reps.items()})
                T["swap_usuk"] = result(score(p), gold, {"replaced": reps})
            ctrl_letters = sorted(other_wrong, key=lambda L: _rng(ex["MCQID"], "ctrl").random())
            ctrl_letters = ctrl_letters[:len(usuk_letters)]
            if len(ctrl_letters) == len(usuk_letters):
                reps = pick_replacements(ex, ctrl_letters, bank, "swap_control")
                if reps:
                    p = replace_options(prompt, {L: t for L, (_, t) in reps.items()})
                    T["swap_control"] = result(score(p), gold, {"replaced": reps})

            attr = attribution_prompt(ex)
            if attr:
                p, agold, letter_country = attr
                T["attribution"] = result(score(p), agold, {"letter_country": letter_country})

            name = display_name(c, prompt)
            for key, cue in CUES.items():
                T[key] = result(score(cue.format(c=name) + " " + prompt), gold)

            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
