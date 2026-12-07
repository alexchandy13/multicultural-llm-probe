"""Build (question, candidate-answer) probe prompts from a BLEnD MCQ row.

Reuses the dataset's own `prompt`/`choices` fields and evaluate.eval_blend's
strip_country(), so the question/options text is byte-identical to what the
behavioral evals already scored -- only the tail changes (candidate text
appended after "Answer:" instead of the '{"answer_choice":"' JSON suffix).

A BLEnD row's `prompt` field is
    "{question}{_BLEND_INST}\n\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\nAnswer:"
confirmed by loading one example directly from nayeon212/BLEnD. We split on
"\n\nA." to recover "{question}{_BLEND_INST}" and rebuild the options block
ourselves from the `choices` field, which lets the three prompt conditions and
two robustness perturbations share one code path instead of regexing the
rendered block back apart.
"""
from __future__ import annotations

import hashlib
import json
import random as _random

from evaluate.eval_blend import strip_country, _BLEND_INST

LETTERS = ["A", "B", "C", "D"]
NUMBER_LABELS = ["1", "2", "3", "4"]
PROMPT_CONDITIONS = ("named", "nocountry", "options_only")


def parse_choices(raw) -> dict:
    return json.loads(raw) if isinstance(raw, str) else raw


def seeded_order(mcqid: str, seed_tag: str) -> list[str]:
    """Deterministic shuffle of the four letters, seeded by (mcqid, seed_tag).

    seed_tag distinguishes the two independent permutations the controls
    require ("order1", "order2") from the unperturbed default ("" -> identity
    is NOT seeded_order's job; callers pass order=None for that).
    """
    h = hashlib.md5(f"{mcqid}:{seed_tag}".encode()).hexdigest()[:8]
    rng = _random.Random(int(h, 16))
    order = list(LETTERS)
    rng.shuffle(order)
    return order


def render_options_block(order: list[str], texts: dict, labels: list[str]) -> str:
    return "\n".join(f"{lbl}. {texts[letter]}" for lbl, letter in zip(labels, order))


def base_text(ex: dict, condition: str) -> tuple[str, bool]:
    """Text before the options block, and whether no-country stripping fired.

    condition="options_only" drops the question sentence entirely, keeping
    only the task instruction -- "the question removed, everything else the
    same", per spec. The other two conditions keep "{question}{_BLEND_INST}"
    and optionally strip the country out of it.
    """
    if condition == "options_only":
        return _BLEND_INST.strip(), False
    head = ex["prompt"].split("\n\nA.", 1)[0]
    if condition == "nocountry":
        return strip_country(head, ex["country"])
    return head, False


def build_base_prompt(ex: dict, condition: str,
                      order: list[str] | None = None,
                      labels: list[str] | None = None) -> tuple[str, bool]:
    """(prompt_ending_in_"Answer:", nocountry_applied) for one BLEnD row.

    Append " " + <candidate option text> to probe a specific candidate.
    `order` controls which letter's text is shown in which slot (default:
    dataset order, i.e. identity); `labels` controls what each slot is called
    (default: A/B/C/D).
    """
    texts = parse_choices(ex["choices"])
    order = order or list(LETTERS)
    labels = labels or list(LETTERS)
    head, applied = base_text(ex, condition)
    block = render_options_block(order, texts, labels)
    return f"{head}\n\n{block}\n\nAnswer:", applied


def candidate_items(ex: dict, condition: str,
                    order: list[str] | None = None,
                    labels: list[str] | None = None) -> tuple[list[dict], bool]:
    """One item per letter: {letter, option_text, label, prompt}.

    label = 1 iff this candidate is the correct answer for the row's own
    source country (ex["answer_idx"]), independent of `condition` -- the
    prompt format changes, the ground truth definition never does.
    """
    texts = parse_choices(ex["choices"])
    base_prompt, applied = build_base_prompt(ex, condition, order, labels)
    items = [
        {
            "letter": letter,
            "option_text": texts[letter],
            "label": int(letter == ex["answer_idx"]),
            "prompt": f"{base_prompt} {texts[letter]}",
        }
        for letter in LETTERS
    ]
    return items, applied
