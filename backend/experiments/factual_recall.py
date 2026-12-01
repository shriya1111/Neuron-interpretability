"""Finding 3 / Appendix D: facts recalled through several interpretable paths.

A *fact* = several phrasings (prompts containing the subject string) + the expected answer (first token of " answer")
+ a fixed wrong answer (for the gradient) + made-up subjects (same token count as the subject inside each prompt,
answer probability < 0.05 — checked here and reported).

1. baseline      top-k, first-token prob/rank (the paper's criterion) and the full-answer sequence log-prob
2. info flow     (a) copy the residual stream at the subject tokens after layer L into the made-up-subject prompt and
                     measure the answer's first-token probability (where does the subject stop carrying the answer?)
                 (b) replace the MLP outputs of a layer range, at the subject tokens or at the answer position, with
                     their outputs on made-up subjects
                 (c) J-lens rank of the answer at the answer position, by layer
3. attribution   neurons ranked by (a_real − mean a_made-up) × ∂(logit answer − logit wrong)/∂a at the chosen positions,
                 summed over positions and averaged over phrasings (the Appendix D procedure for books/packages; it is
                 the attribution-patching estimate of a resample ablation's effect). Each candidate gets its J-lens
                 readout of sign(Δa)·w and gate readout; candidates whose readout contains the answer token are flagged
                 "answer writer". Other groups are YOUR labels (annotations, not evidence).
4. removal       resample ablation (default; activations replaced by their mean over made-up subjects at the same
                 positions) or zero ablation of a neuron set; progressive removal in ranked order with matched random
                 same-layer neuron sets; "removed" = the answer's first token is no longer the top prediction.
5. restore       with the full set removed, put each group back and measure how much of the answer log-prob returns.
"""

from __future__ import annotations

import numpy as np
import torch

from evaluation import metrics
from instrumentation.activation_cache import CaptureSpec, run_forward
from instrumentation.hooks import hooks
from instrumentation.interventions import InterventionPlan, NeuronIntervention, ResidualPatch


# ------------------------------------------------------------------------------------------------ helpers
def answer_token(tok, answer: str) -> int:
    ids = tok.encode(answer if answer.startswith(" ") else " " + answer, add_special_tokens=False)
    if not ids:
        raise ValueError("empty answer")
    return ids[0]


def subject_positions(tok, prompt: str, subject: str) -> list[int]:
    i = prompt.find(subject)
    if i < 0:
        raise ValueError(f"subject {subject!r} not found in prompt {prompt!r}")
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    span = (i, i + len(subject))
    pos = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if a < span[1] and b > span[0]]
    if not pos:
        raise ValueError("subject maps to no tokens")
    return pos


def _ids(tok, prompt: str) -> torch.Tensor:
    return tok(prompt, return_tensors="pt").input_ids[0]


def made_up_prompts(handle, prompt: str, subject: str, made_up: list[str], answer_id: int, max_prob: float = 0.05) -> dict:
    """Keep made-up subjects whose prompt has the same token count and subject positions, and gives the answer p < max_prob."""
    tok = handle.tokenizer
    ids_real = _ids(tok, prompt)
    pos_real = subject_positions(tok, prompt, subject)
    kept, rejected = [], []
    for m in made_up:
        p2 = prompt.replace(subject, m)
        ids2 = _ids(tok, p2)
        try:
            pos2 = subject_positions(tok, p2, m)
        except ValueError:
            rejected.append({"subject": m, "reason": "not found"}); continue
        if ids2.numel() != ids_real.numel() or pos2 != pos_real:
            rejected.append({"subject": m, "reason": f"token count differs ({ids2.numel()} vs {ids_real.numel()})"}); continue
        pa = float(torch.softmax(run_forward(handle, ids2).logits[-1].double(), -1)[answer_id])
        if pa >= max_prob:
            rejected.append({"subject": m, "reason": f"answer p = {pa:.3f} ≥ {max_prob}"}); continue
        kept.append({"subject": m, "prompt": p2, "answer_prob": pa})
    return {"kept": kept, "rejected": rejected, "subject_positions": pos_real, "n_tokens": int(ids_real.numel())}


_VOCAB_CACHE: dict[int, dict] = {}


def _vocab_pools(tok) -> dict:
    key = id(tok)
    if key not in _VOCAB_CACHE:
        cap, low, cont = [], [], []
        for i in range(len(tok)):
            s = tok.decode([i])
            w = s[1:] if s.startswith(" ") else None
            if w and w.isascii() and w.isalpha() and 4 <= len(w) <= 9:
                (cap if w[0].isupper() and w[1:].islower() else low if w.islower() else []).append(s)
            elif not s.startswith(" ") and s.isascii() and s.isalpha() and s.islower() and 2 <= len(s) <= 4:
                cont.append(s)
        _VOCAB_CACHE[key] = {"cap": cap, "low": low, "cont": cont}
    return _VOCAB_CACHE[key]


def suggest_made_up(handle, prompt: str, subject: str, answer: str, n: int = 6, seed: int = 0, tries: int = 400,
                    max_prob: float = 0.05) -> list[str]:
    """Made-up subjects with the subject's token structure: each subject token is replaced by a random token of the same
    kind (capitalized word / lowercase word / word continuation); short lowercase function words (of, and, the) are kept.
    Only candidates that re-tokenize to the same positions and give the answer p < max_prob are returned."""
    tok = handle.tokenizer
    pools = _vocab_pools(tok)
    pos = subject_positions(tok, prompt, subject)
    pieces = [tok.decode([i]) for i in _ids(tok, prompt)[pos].tolist()]
    g = np.random.default_rng(seed)
    a = answer_token(tok, answer)
    out: list[str] = []
    for _ in range(tries):
        parts = []
        for k, pc in enumerate(pieces):
            core = pc.strip()
            lead = " " if pc.startswith(" ") else ""
            if core.islower() and len(core) <= 3 and lead:
                parts.append(pc)
            elif lead:
                pool = pools["cap"] if core[:1].isupper() else pools["low"]
                parts.append(pool[int(g.integers(len(pool)))])
            elif k == 0:  # subject starts the prompt or a word without a leading space
                w = pools["cap"][int(g.integers(len(pools["cap"])))].strip()
                parts.append(w if core[:1].isupper() else w.lower())
            else:
                parts.append(pools["cont"][int(g.integers(len(pools["cont"])))])
        cand = "".join(parts)
        # the subject string in the prompt excludes the leading space of its first token
        if pieces[0].startswith(" ") and not subject.startswith(" "):
            cand = cand[1:]
        if cand in out or cand == subject:
            continue
        r = made_up_prompts(handle, prompt, subject, [cand], a, max_prob)
        if r["kept"]:
            out.append(cand)
            if len(out) >= n:
                break
    return out


def _sequence_logprob(handle, prompt: str, continuation: str) -> float:
    tok = handle.tokenizer
    ids_p = _ids(tok, prompt)
    cont = tok.encode(continuation if continuation.startswith(" ") else " " + continuation, add_special_tokens=False)
    ids = torch.cat([ids_p, torch.tensor(cont)])
    lp = torch.log_softmax(run_forward(handle, ids).logits.double(), -1)
    return float(sum(lp[ids_p.numel() - 1 + i, c] for i, c in enumerate(cont)))


# ------------------------------------------------------------------------------------------------ 1. baseline
def baseline(handle, prompts: list[str], answer: str, alternatives: list[str] | None = None, k: int = 10) -> dict:
    tok = handle.tokenizer
    a = answer_token(tok, answer)
    rows = []
    for p in prompts:
        lg = run_forward(handle, _ids(tok, p)).logits[-1]
        st = metrics.token_stats(lg, a)
        rows.append({"prompt": p, "top_k": metrics.top_k(tok, lg, k), "answer_first_token": metrics.token_info(tok, a),
                     "answer_prob": st["prob"], "answer_rank": st["rank"], "answer_is_top1": st["rank"] == 1,
                     "full_answer_logprob": _sequence_logprob(handle, p, answer),
                     "alternatives": [{"answer": alt, "first_token": metrics.token_info(tok, answer_token(tok, alt)),
                                       "prob": metrics.token_stats(lg, answer_token(tok, alt))["prob"],
                                       "full_logprob": _sequence_logprob(handle, p, alt)} for alt in (alternatives or [])]})
    return {"answer": answer, "answer_token": metrics.token_info(tok, a), "phrasings": rows,
            "note": "the paper's criterion is the first token (rank 1 = recalled); full-answer log-probs are teacher-forced"}


# ------------------------------------------------------------------------------------------------ 2. information flow
def info_flow(handle, lens, prompt: str, subject: str, made_up: list[str], answer: str, mlp_ranges: list[list[int]] | None = None,
              progress=None) -> dict:
    ad, tok = handle.adapter, handle.tokenizer
    a = answer_token(tok, answer)
    mu = made_up_prompts(handle, prompt, subject, made_up, a)
    if not mu["kept"]:
        raise ValueError(f"no usable made-up subjects: {mu['rejected']}")
    pos = mu["subject_positions"]
    T = mu["n_tokens"]
    nL = ad.n_layers
    real = run_forward(handle, _ids(tok, prompt), CaptureSpec(points=("resid_post", "mlp_out"), final=False))
    fakes = [run_forward(handle, _ids(tok, m["prompt"]), CaptureSpec(points=("mlp_out",), final=False)) for m in mu["kept"]]
    p_real = float(torch.softmax(real.logits[-1].double(), -1)[a])
    copy_curve = []
    for L in range(nL):
        ps = []
        for m in mu["kept"]:
            vals = real.get("resid_post", L)[pos]
            r = run_forward(handle, _ids(tok, m["prompt"]), None, InterventionPlan(patches=[ResidualPatch(L, pos, vals)]))
            ps.append(float(torch.softmax(r.logits[-1].double(), -1)[a]))
        copy_curve.append({"layer": L, "answer_prob": float(np.mean(ps)), "per_made_up": ps})
        if progress:
            progress(0.5 * (L + 1) / nL, f"residual copy after layer {L}")
    if mlp_ranges is None:
        step = max(1, nL // 7)
        mlp_ranges = [[s, min(nL - 1, s + step - 1)] for s in range(0, nL, step)]
    patch_rows = []
    for ri, (l0, l1) in enumerate(mlp_ranges):
        for where, pp in (("subject", pos), ("answer", [T - 1])):
            ps = []
            for fk in fakes:
                plan = InterventionPlan(patches=[ResidualPatch(L, pp, fk.get("mlp_out", L)[pp], "mlp_out") for L in range(l0, l1 + 1)])
                r = run_forward(handle, _ids(tok, prompt), None, plan)
                lg = r.logits[-1]
                ps.append((float(torch.softmax(lg.double(), -1)[a]), int(lg.argmax()) == a))
            patch_rows.append({"layers": [l0, l1], "where": where, "answer_prob": float(np.mean([x[0] for x in ps])),
                               "answer_top1_share": float(np.mean([x[1] for x in ps]))})
        if progress:
            progress(0.5 + 0.4 * (ri + 1) / len(mlp_ranges), f"MLP patching layers {l0}–{l1}")
    jl = []
    if lens is not None:
        for L in range(nL):
            lg = lens.transport_logits(real.get("resid_post", L)[T - 1], L)
            jl.append({"layer": L, "answer_rank": metrics.token_stats(lg, a)["rank"],
                       "top3": [t["text"] for t in metrics.top_k(tok, lg, 3)]})
    return {"prompt": prompt, "answer_prob_real": p_real, "made_up": mu, "residual_copy": copy_curve, "mlp_patching": patch_rows,
            "jlens_answer_position": jl,
            "notes": {"residual_copy": "made-up prompt with the REAL subject's residual (all subject positions) after layer L",
                      "mlp_patching": "REAL prompt with MLP outputs of the layer range replaced by made-up-subject outputs"}}


# ------------------------------------------------------------------------------------------------ 3. attribution
def _acts_and_grads(handle, ids: torch.Tensor, a_id: int, w_id: int, layers: list[int]):
    """Activations [L][T, m] and d(logit_a − logit_w)/d(activation) at the last position, by autograd."""
    ad = handle.adapter
    store = {}
    with handle.lock, torch.enable_grad(), hooks() as hs:
        emb = ad.embed(ids.unsqueeze(0).to(handle.device)).detach().requires_grad_(True)
        for L in layers:
            def pre(mod, args, L=L):
                x = args[0]
                x.retain_grad()
                store[L] = x
            hs.pre(ad.mlp(L).down_proj, pre)
        out = handle.model(inputs_embeds=emb, use_cache=False).logits[0, -1]
        (out[a_id] - out[w_id]).backward()
    return {L: store[L].detach()[0].float().cpu() for L in layers}, {L: store[L].grad[0].float().cpu() for L in layers}


def position_set(mode: str, subject_pos: list[int], T: int) -> list[int]:
    return {"subject": subject_pos, "answer": [T - 1], "subject+answer": sorted(set(subject_pos + [T - 1])),
            "all": list(range(T))}[mode]


def attribute(handle, lens, prompts: list[str], subject: str, made_up: list[str], answer: str, wrong_answer: str,
              layers: list[int] | None = None, positions: str = "answer", top: int = 300, progress=None) -> dict:
    ad, tok = handle.adapter, handle.tokenizer
    a, w = answer_token(tok, answer), answer_token(tok, wrong_answer)
    layers = layers if layers is not None else list(range(ad.n_layers))
    total = None
    per_phr = []
    for pi, p in enumerate(prompts):
        mu = made_up_prompts(handle, p, subject, made_up, a)
        if not mu["kept"]:
            raise ValueError(f"no usable made-up subjects for phrasing {p!r}: {mu['rejected']}")
        pos = position_set(positions, mu["subject_positions"], mu["n_tokens"])
        acts, grads = _acts_and_grads(handle, _ids(tok, p), a, w, layers)
        fake = [run_forward(handle, _ids(tok, m["prompt"]), CaptureSpec(layers=layers, points=("act",), final=False)) for m in mu["kept"]]
        S = torch.stack([((acts[L][pos] - torch.stack([f.get("act", L)[pos] for f in fake]).mean(0)) * grads[L][pos]).sum(0)
                         for L in layers])  # [len(layers), m]
        D = torch.stack([(acts[L][pos] - torch.stack([f.get("act", L)[pos] for f in fake]).mean(0)).sum(0) for L in layers])
        total = S if total is None else total + S
        per_phr.append({"prompt": p, "made_up_used": [m["subject"] for m in mu["kept"]], "positions": pos, "delta": D})
        if progress:
            progress(0.6 * (pi + 1) / len(prompts), f"attribution, phrasing {pi + 1}/{len(prompts)}")
    score = total / len(prompts)
    flat = score.flatten()
    idx = flat.topk(min(top, flat.numel())).indices.tolist()
    m = score.shape[1]
    cands = []
    for rank, i in enumerate(idx):
        li, n = divmod(i, m)
        L = layers[li]
        dsum = float(sum(pp["delta"][li, n] for pp in per_phr))
        sgn = 1.0 if dsum >= 0 else -1.0
        c = {"rank": rank + 1, "layer": L, "neuron": n, "score": float(score[li, n]), "delta_activation": dsum / len(per_phr),
             "sign": "+" if sgn > 0 else "-"}
        if lens is not None and rank < 120:
            v = ad.output_vector(L, n).detach().float() * sgn
            ro = lens.readout(tok, L, v, k=20)
            c["readout"] = [x["text"] for x in ro["plus"]["top"][:8]]
            c["answer_writer"] = a in [x["id"] for x in ro["plus"]["top"]]
            c["lowers"] = [x["text"] for x in ro["minus"]["top"][:5]]
            gdir = ad.mlp(L).gate_proj.weight[n].detach().float() * ad.mlp_norm(L).weight.detach().float()
            if L > 0:
                gr = lens.readout(tok, L - 1, gdir, k=6)
                c["gate_opens_on"] = [x["text"] for x in gr["plus"]["top"]]
                c["gate_closes_on"] = [x["text"] for x in gr["minus"]["top"]]
        cands.append(c)
        if progress and rank % 20 == 0:
            progress(0.6 + 0.4 * rank / len(idx), "readouts")
    return {"answer": answer, "wrong_answer": wrong_answer, "positions": positions, "layers": [layers[0], layers[-1]],
            "candidates": cands, "phrasings": [{k: v for k, v in pp.items() if k != "delta"} for pp in per_phr],
            "method": "score = (a_real − mean a_made-up) × ∂(logit answer − logit wrong)/∂a, summed over positions, mean over phrasings"}


# ------------------------------------------------------------------------------------------------ 4/5. removal and restore
def _plan(handle, neurons: list[tuple[int, int]], method: str, pos: list[int], fake_acts: dict | None) -> InterventionPlan:
    by_layer: dict[int, list[int]] = {}
    for L, n in neurons:
        by_layer.setdefault(L, []).append(n)
    ivs = []
    for L, ns in by_layer.items():
        if method == "zero":
            ivs.append(NeuronIntervention(L, ns, "zero", positions=pos))
        else:
            vals = fake_acts[L][pos][:, ns].tolist()
            ivs.append(NeuronIntervention(L, ns, "replace", positions=pos, values=vals))
    return InterventionPlan(ivs)


def _evaluate(handle, prompts_ctx, neurons, method, answer_id, alt_ids) -> list[dict]:
    out = []
    for ctx in prompts_ctx:
        plan = _plan(handle, neurons, method, ctx["pos"], ctx["fake"])
        lg = run_forward(handle, ctx["ids"], None, plan).logits[-1]
        st = metrics.token_stats(lg, answer_id)
        out.append({"answer_prob": st["prob"], "answer_rank": st["rank"], "answer_logprob": st["logprob"],
                    "top1": handle.tokenizer.decode([int(lg.argmax())]),
                    "alternatives": {handle.tokenizer.decode([x]): metrics.token_stats(lg, x)["prob"] for x in alt_ids}})
    return out


def _contexts(handle, prompts, subject, made_up, answer_id, positions, layers):
    tok = handle.tokenizer
    ctxs = []
    for p in prompts:
        mu = made_up_prompts(handle, p, subject, made_up, answer_id)
        if not mu["kept"]:
            raise ValueError(f"no usable made-up subjects for {p!r}")
        fake = [run_forward(handle, _ids(tok, m["prompt"]), CaptureSpec(layers=layers, points=("act",), final=False)) for m in mu["kept"]]
        fake_mean = {L: torch.stack([f.get("act", L) for f in fake]).mean(0) for L in layers}
        ctxs.append({"prompt": p, "ids": _ids(tok, p), "pos": position_set(positions, mu["subject_positions"], mu["n_tokens"]),
                     "fake": fake_mean, "made_up_used": [m["subject"] for m in mu["kept"]]})
    return ctxs


def progressive_removal(handle, prompts: list[str], subject: str, made_up: list[str], answer: str, ranked: list[dict],
                        alternatives: list[str] | None = None, method: str = "resample", positions: str = "answer",
                        steps: list[int] | None = None, n_random: int = 5, seed: int = 0, progress=None) -> dict:
    ad, tok = handle.adapter, handle.tokenizer
    a = answer_token(tok, answer)
    alt_ids = [answer_token(tok, x) for x in (alternatives or [])]
    neurons = [(int(c["layer"]), int(c["neuron"])) for c in ranked]
    layers = sorted({L for L, _ in neurons})
    ctxs = _contexts(handle, prompts, subject, made_up, a, positions, layers)
    steps = steps or sorted(set([0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300]) & set(range(len(neurons) + 1)) | {len(neurons)})
    g = np.random.default_rng(seed)
    curve = []
    for si, k in enumerate(steps):
        sel = neurons[:k]
        res = _evaluate(handle, ctxs, sel, method, a, alt_ids)
        rnd = []
        for _ in range(n_random if k else 0):
            rs = [(L, int(g.integers(ad.d_mlp(L)))) for L, _ in sel]
            rr = _evaluate(handle, ctxs, rs, method, a, alt_ids)
            rnd.append({"answer_prob": float(np.mean([x["answer_prob"] for x in rr])),
                        "answer_top1_all": all(x["answer_rank"] == 1 for x in rr)})
        curve.append({"k": k, "phrasings": res, "answer_prob_mean": float(np.mean([x["answer_prob"] for x in res])),
                      "answer_top1_all": all(x["answer_rank"] == 1 for x in res),
                      "answer_top1_count": sum(x["answer_rank"] == 1 for x in res),
                      "random": rnd, "random_answer_prob_mean": float(np.mean([r["answer_prob"] for r in rnd])) if rnd else None,
                      "random_still_top1_share": float(np.mean([r["answer_top1_all"] for r in rnd])) if rnd else None})
        if progress:
            progress((si + 1) / len(steps), f"removed {k} neurons")
    first = next((c["k"] for c in curve if c["k"] > 0 and c["answer_top1_count"] == 0), None)
    return {"method": method, "positions": positions, "steps": steps, "curve": curve,
            "first_k_removed_on_all_phrasings": first,
            "made_up_used": {c["prompt"]: c["made_up_used"] for c in ctxs},
            "note": "removed = the answer's first token is no longer top-1; random sets use the same layers and counts"}


def restore_groups(handle, prompts: list[str], subject: str, made_up: list[str], answer: str, groups: dict[str, list[dict]],
                   method: str = "resample", positions: str = "answer") -> dict:
    tok = handle.tokenizer
    a = answer_token(tok, answer)
    allset = [(int(c["layer"]), int(c["neuron"])) for g in groups.values() for c in g]
    layers = sorted({L for L, _ in allset})
    ctxs = _contexts(handle, prompts, subject, made_up, a, positions, layers)
    base = _evaluate(handle, ctxs, [], method, a, [])
    full = _evaluate(handle, ctxs, allset, method, a, [])
    rows = []
    for name, g in groups.items():
        keep = {(int(c["layer"]), int(c["neuron"])) for c in g}
        part = _evaluate(handle, ctxs, [x for x in allset if x not in keep], method, a, [])
        rec = []
        for b, f, p_ in zip(base, full, part):
            den = b["answer_logprob"] - f["answer_logprob"]
            rec.append((p_["answer_logprob"] - f["answer_logprob"]) / den if abs(den) > 1e-9 else None)
        rows.append({"group": name, "n": len(keep), "answer_prob_with_group_restored": float(np.mean([p["answer_prob"] for p in part])),
                     "recovery_fraction": float(np.mean([r for r in rec if r is not None])) if any(r is not None for r in rec) else None,
                     "top1_restored_count": sum(p["answer_rank"] == 1 for p in part)})
    return {"baseline_answer_prob": float(np.mean([b["answer_prob"] for b in base])),
            "all_removed_answer_prob": float(np.mean([f["answer_prob"] for f in full])),
            "all_removed_top1_count": sum(f["answer_rank"] == 1 for f in full), "groups": rows,
            "note": "recovery = (log p with group restored − log p all removed) / (log p baseline − log p all removed); "
                    "inference-time only — model weights are not changed (use the Weight Editor for permanent removal)"}
