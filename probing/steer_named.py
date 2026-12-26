"""Does steering with no-country-derived vectors help the country-named MCQ?

Uses the exact-prompt caches (probing/exact_prompt_probe.py): hidden states at
the scoring position for named rows (all) and their no-country twins (dev+test,
split by question ID). Vectors are built from DEV rows only; layer/alpha are
tuned on half of the TEST questions ("tune") and reported on the other half
("eval"), so no question is used both to build/tune and to report.

A vector v is added to the residual stream at the scoring position only (the
last prompt token), at the output of decoder layer L (= hidden_states[L]), and
the A-D letter log-probs are re-read. Methods (v for a row of country c):

    country       mu_named[c] - mu_nocountry[c]      push toward "this country, not default"
    anti_default  mu_named - mu_nocountry (pooled)   generic "a country is named" push
    item_extrap   h_named_i - h_nocountry_i          this item's own named-vs-default gap
    anti_us       -(mu_named[US] - mu_nocountry[US]) push away from the US-default state
    wrong_country mu_named[c'] - mu_nocountry[c']    control: a random other country c'
    random        gaussian, norm matched to country  control

    python -m probing.steer_named --model-size 8b_instruct
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate.eval_blend import CHOICES
from probing.exact_prompt_probe import load_states
from probing.train_country_probe import HIDDEN_ROOT, RESULTS_ROOT, SEED
from probing.train_probe import group_split

METHODS = ["country", "anti_default", "item_extrap", "anti_us", "wrong_country", "random"]
TUNE_LAYERS = [8, 12, 16, 20, 24]
ALPHAS = [0.5, 1.0, 2.0, 4.0]
N_TUNE_ROWS = 500


def load_items(model_size: str):
    hs_dir = HIDDEN_ROOT / f"{model_size}_exact_prompt"
    assert (hs_dir / "done").exists(), f"run exact_prompt_probe for {model_size} first"
    items = pd.read_csv(hs_dir / "items.csv", keep_default_na=False)
    states, lp = load_states(hs_dir)
    return items, states, lp


def find_layers(model):
    import torch
    n = model.config.get_text_config().num_hidden_layers
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n and name.endswith("layers"):
            return m
    raise RuntimeError("decoder layers not found")


class Steerer:
    """Adds vec[b] at position last[b] of the output of layers[L-1]."""

    def __init__(self, layers):
        self.layers, self.handle, self.vec, self.last = layers, None, None, None

    def set(self, L, vec, last):
        self.clear()
        self.vec, self.last = vec, last
        if L is None:
            return

        import torch

        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            b = torch.arange(h.shape[0], device=h.device)
            h[b, self.last] += self.vec.to(h.dtype)
            return out
        self.handle = self.layers[L - 1].register_forward_hook(hook)

    def clear(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-size", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-suffix", default="", help="e.g. _scav, so parallel copies never share a folder")
    args = ap.parse_args()
    out_dir = RESULTS_ROOT / f"{args.model_size}_steer_named{args.out_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    items, states, lp_cached = load_items(args.model_size)
    named_idx = np.where(items.cond == "named")[0]
    named = items.iloc[named_idx].reset_index(drop=True)
    _, dev, test = group_split(named, SEED, group_col="question_id")
    nc_rows = items[items.cond == "nocountry_mcq"]
    nc_of = dict(zip(nc_rows.mcqid, nc_rows.index))
    applied = dict(zip(nc_rows.mcqid, nc_rows.applied.astype(str) == "True"))

    # dev pairs (named row, nocountry row) where the country was actually stripped
    dev_pairs = [(named_idx[i], nc_of[named.mcqid[i]]) for i in dev
                 if named.mcqid[i] in nc_of and applied[named.mcqid[i]]]
    dn, dc = map(np.array, zip(*dev_pairs))
    dev_country = items.country.values[dn]
    countries = sorted(set(items.country.values[named_idx]))

    rng = np.random.default_rng(SEED)
    test_q = np.array(sorted(set(named.question_id[test])))
    rng.shuffle(test_q)
    tune_q = set(test_q[: len(test_q) // 2])
    tune = [i for i in test if named.question_id[i] in tune_q and named.mcqid[i] in nc_of]
    evl = [i for i in test if named.question_id[i] not in tune_q and named.mcqid[i] in nc_of]
    tune = list(rng.choice(tune, size=min(N_TUNE_ROWS, len(tune)), replace=False))
    print(f"dev pairs {len(dev_pairs)}  tune rows {len(tune)}  eval rows {len(evl)}", flush=True)

    # vectors per layer
    vecs = {}
    for L in TUNE_LAYERS:
        X = states[L]
        Hn, Hc = np.asarray(X[dn], np.float32), np.asarray(X[dc], np.float32)
        diff = Hn - Hc
        cv = {c: diff[dev_country == c].mean(0) for c in countries}
        vecs[L] = {"country": cv, "pooled": diff.mean(0), "us": cv["US"],
                   "norm_country": {c: float(np.linalg.norm(v)) for c, v in cv.items()},
                   "mean_state_norm": float(np.linalg.norm(Hn, axis=1).mean())}
        print(f"L{L}: |state| {vecs[L]['mean_state_norm']:.1f}  |country vec| "
              f"{np.mean(list(vecs[L]['norm_country'].values())):.1f}  |pooled| {np.linalg.norm(diff.mean(0)):.1f}",
              flush=True)
    wrong_c = {i: rng.choice([c for c in countries if c != named.country[i]]) for i in range(len(named))}
    rand_dir = {L: rng.standard_normal(states[L].shape[1]).astype(np.float32) for L in TUNE_LAYERS}
    for L in rand_dir:
        rand_dir[L] /= np.linalg.norm(rand_dir[L])

    def vector(method, L, i):
        c = named.country[i]
        V = vecs[L]
        if method == "country":
            return V["country"][c]
        if method == "anti_default":
            return V["pooled"]
        if method == "item_extrap":
            X = states[L]
            return np.asarray(X[named_idx[i]], np.float32) - np.asarray(X[nc_of[named.mcqid[i]]], np.float32)
        if method == "anti_us":
            return -V["us"]
        if method == "wrong_country":
            return V["country"][wrong_c[i]]
        if method == "random":
            return rand_dir[L] * V["norm_country"][c]
        raise ValueError(method)

    import torch
    from evaluate._common import load_model_for_eval, resolve_condition
    tok, model = load_model_for_eval(resolve_condition("base", model_size=args.model_size), precision="matched_bf16")
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in CHOICES]
    device = next(model.parameters()).device
    steer = Steerer(find_layers(model))
    prompts = items.prompt.values

    def run(rows, method, L, alpha):
        out = np.zeros((len(rows), 4), np.float32)
        order = np.argsort([len(prompts[named_idx[i]]) for i in rows], kind="stable")
        with torch.no_grad():
            for s in range(0, len(rows), args.batch_size):
                bi = order[s:s + args.batch_size]
                rr = [rows[j] for j in bi]
                enc = tok([prompts[named_idx[i]] for i in rr], return_tensors="pt", padding=True).to(device)
                last = (enc["attention_mask"].sum(1) - 1)
                if method is None:
                    steer.set(None, None, None)
                else:
                    v = np.stack([vector(method, L, i) for i in rr]) * alpha
                    steer.set(L, torch.from_numpy(v).to(device), last)
                logits = model(**enc).logits
                b = torch.arange(len(rr), device=device)
                out[bi] = logits[b, last].float().log_softmax(-1)[:, letter_ids].cpu().numpy()
        steer.clear()
        return out

    gold = np.array([CHOICES.index(g) for g in named.gold])
    cc = [json.loads(x) for x in named.cc]
    qid = named.question_id.values

    def score(rows, lp):
        pick = lp.argmax(1)
        r = np.array(rows)
        ok = pick == gold[r]
        usuk = np.array([cc[i].get(CHOICES[p]) in ("US", "UK") for i, p in zip(r, pick)])
        return ok, usuk

    # sanity: unsteered forward matches the cached picks
    base_tune = run(tune, None, None, 0)
    agree = float((base_tune.argmax(1) == lp_cached[named_idx[tune]].argmax(1)).mean())
    zero = run(tune[:64], "country", 16, 0.0)
    agree0 = float((zero.argmax(1) == base_tune[:64].argmax(1)).mean())
    # sanity: the hooked module's output at the scoring position is the cached hidden_states[L]
    grab = {}
    h2 = steer.layers[15].register_forward_hook(lambda _m, _i, o: grab.update(h=(o[0] if isinstance(o, tuple) else o)))
    enc = tok([prompts[named_idx[tune[0]]]], return_tensors="pt").to(device)
    with torch.no_grad():
        model(**enc)
    h2.remove()
    got = grab["h"][0, -1].float().cpu().numpy()
    ref = np.asarray(states[16][named_idx[tune[0]]], np.float32)
    layer_cos = float(got @ ref / (np.linalg.norm(got) * np.linalg.norm(ref)))
    print(f"sanity: layer-16 hook vs cache cosine {layer_cos:.4f}", flush=True)
    print(f"sanity: unsteered vs cached picks {agree:.3f}; alpha=0 hook vs unsteered {agree0:.3f}", flush=True)

    # --- tune ---
    tune_path = out_dir / "tune.csv"
    done = pd.read_csv(tune_path) if tune_path.exists() else pd.DataFrame()
    rows_t = done.to_dict("records")
    have = {(r["method"], r["layer"], r["alpha"]) for r in rows_t}
    b_ok, b_usuk = score(tune, base_tune)
    t0 = time.time()
    for L in TUNE_LAYERS:
        for m in METHODS:
            for a in ALPHAS:
                if (m, L, a) in have:
                    continue
                ok, usuk = score(tune, run(tune, m, L, a))
                rows_t.append({"method": m, "layer": L, "alpha": a, "acc": ok.mean(), "base_acc": b_ok.mean(),
                               "delta": ok.mean() - b_ok.mean(), "usuk_pick": usuk.mean(),
                               "base_usuk_pick": b_usuk.mean()})
                pd.DataFrame(rows_t).to_csv(tune_path, index=False)
        print(f"tuned layer {L}  {time.time() - t0:.0f}s", flush=True)
    tdf = pd.DataFrame(rows_t)
    best = tdf.loc[tdf.groupby("method").delta.idxmax()].set_index("method")
    print(best[["layer", "alpha", "acc", "delta"]].round(3).to_string(), flush=True)

    # --- eval ---
    def ci(d, q, n=2000):
        _, g = np.unique(q, return_inverse=True)
        k = g.max() + 1
        s, c = np.bincount(g, d, k), np.bincount(g, minlength=k).astype(float)
        idx = np.random.default_rng(SEED).integers(0, k, (n, k))
        return [float(x) for x in np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])]

    base_eval = run(evl, None, None, 0)
    e_ok, e_usuk = score(evl, base_eval)
    ev = np.array(evl)
    is_wusuk = (~e_ok) & e_usuk
    nonw = ~np.isin(named.country.values[ev], ["US", "UK"])
    res = {"n_eval": len(evl), "n_tune": len(tune), "sanity": {"cached_agree": agree, "alpha0_agree": agree0, "layer16_cos": layer_cos},
           "base": {"acc": float(e_ok.mean()), "usuk_wrong_rate": float(is_wusuk.mean()),
                    "acc_non_us_uk": float(e_ok[nonw].mean())}, "methods": {}}
    rows_e = []
    for m in METHODS:
        L, a = int(best.loc[m, "layer"]), float(best.loc[m, "alpha"])
        ok, usuk = score(evl, run(evl, m, L, a))
        d = ok.astype(float) - e_ok
        w = (~ok) & usuk
        r = {"layer": L, "alpha": a, "acc": float(ok.mean()), "delta": float(d.mean()), "delta_ci": ci(d, qid[ev]),
             "delta_non_us_uk": float(d[nonw].mean()), "delta_non_us_uk_ci": ci(d[nonw], qid[ev][nonw]),
             "delta_us_uk_targets": float(d[~nonw].mean()),
             "fixed": int(((~e_ok) & ok).sum()), "broken": int((e_ok & ~ok).sum()),
             "usuk_wrong_rate": float(w.mean()),
             "usuk_wrong_delta_ci": ci(w.astype(float) - is_wusuk, qid[ev]),
             "by_country_delta": {c: float(d[named.country.values[ev] == c].mean()) for c in countries}}
        res["methods"][m] = r
        rows_e.append({"method": m, **{k: v for k, v in r.items() if k != "by_country_delta"}})
        print(f"{m:14s} L{L} a={a}: acc {r['acc']:.3f} (base {e_ok.mean():.3f})  delta {r['delta']:+.3f} "
              f"{np.round(r['delta_ci'], 3)}  usuk-wrong {r['usuk_wrong_rate']:.3f} (base {is_wusuk.mean():.3f})",
              flush=True)
    pd.DataFrame(rows_e).to_csv(out_dir / "eval.csv", index=False)
    (out_dir / "report.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
