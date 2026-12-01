"""Finding 2 / Appendix C.2: do neuron output vectors keep their meaning when moved to other layers?

Neuron selection for a concept word t (a single token with a leading space), following C.2:
  * layers at 10–82% of depth;
  * per layer, the 50 neurons whose output vectors have the largest |cos| with t's J-lens direction at that layer;
    the sign of the cosine is the sign of the output vector used;
  * keep a neuron only if (a) that sign is the one with the larger activations on Pile-10k (Atlas: strongest
    open-gate activation of each sign), and (b) among the 15 highest or 15 lowest tokens of its gate under the J-lens
    of the previous layer, one token contains t's first four letters or is among the neuron's top-20 readout tokens;
  * direct neuron: t ranks ≤ 6 in its J-lens readout and ≤ 6 in its unembedding (logit-lens) readout;
    indirect neuron: t ranks ≤ 10 in its J-lens readout and > 500 in the unembedding;
  * keep the direct and the indirect neuron with the best readout rank.

Injection (C.2): add f · REF · unit(v) to the output of one block at every position, REF = mean norm of the final
residual on the prompt (position 0 excluded), f ∈ {0.1, 0.25, 1}; read t's logit at the last position of each prompt;
control = mean over 3 random unit directions added the same way; gain = logit(v) − control.
A concept is "kept" (paper filter) when both neurons beat the control by > 1 logit at their own layer for every
strength and prompt. "Above control" = share of layers before the last tenth of depth where gain > 0.
"""

from __future__ import annotations

import numpy as np
import torch

from evaluation import metrics
from instrumentation.activation_cache import CaptureSpec, run_forward
from instrumentation.interventions import InterventionPlan, VectorAdd
from interpretability.logit_lens import direction_scores

PROMPTS = ["I looked up and saw a", "Let me tell you about"]
STRENGTHS = [0.1, 0.25, 1.0]


def concept_token(tok, word: str) -> int:
    ids = tok.encode(" " + word.strip(), add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"' {word.strip()}' is {len(ids)} tokens; C.2 uses single-token words with a leading space")
    return ids[0]


def _rank(scores: torch.Tensor, t: int, n_valid: int) -> int:
    s = scores[:n_valid]
    return int((s > s[t]).sum()) + 1


PAPER_RANKS = {"direct_jlens": 6, "direct_unembedding": 6, "indirect_jlens": 10, "indirect_min_unembedding": 500}


def select_neurons(handle, lens, word: str, top: int = 50, layer_range: tuple[float, float] = (0.10, 0.82),
                   ranks: dict | None = None, require_sign: bool = True, require_gate: bool = True,
                   progress=None) -> dict:
    R = {**PAPER_RANKS, **(ranks or {})}
    paper = R == PAPER_RANKS and require_sign and require_gate
    from interpretability.atlas import get_store
    ad, tok = handle.adapter, handle.tokenizer
    t = concept_token(tok, word)
    nv = lens.n_valid
    st = get_store()
    nL = ad.n_layers
    L0, L1 = int(np.ceil(layer_range[0] * nL)), int(np.floor(layer_range[1] * nL))
    stem = word.strip().lower()[:4]
    cands = []
    for li, L in enumerate(range(max(L0, 1), L1 + 1)):
        D = lens.directions(L)
        Dprev = lens.directions(L - 1)
        Wd = ad.mlp(L).down_proj.weight.detach().float()
        Wn = Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-12)
        cos = D[t] @ Wn
        z = st.layer(L)
        gam = ad.mlp_norm(L).weight.detach().float()
        for n in cos.abs().topk(top).indices.tolist():
            s = 1.0 if cos[n] > 0 else -1.0
            w = s * Wn[:, n]
            ro = D @ w
            ro[nv:] = -float("inf")
            r_read = _rank(ro, t, nv)
            r_unemb = _rank(direction_scores(ad, w), t, nv)
            sign_ok = (z["top_pos_val"][n, 0] >= -z["top_neg_val"][n, 0]) == (s > 0)
            gdir = ad.mlp(L).gate_proj.weight[n].detach().float() * gam
            gc = Dprev @ (gdir / gdir.norm())
            gc[nv:] = float("nan")
            g = torch.nan_to_num(gc, nan=0.0)
            gate_toks = g.topk(15).indices.tolist() + (-g).topk(15).indices.tolist()
            readout20 = set(ro.topk(20).indices.tolist())
            gate_ok = any(stem in tok.decode([x]).lower() for x in gate_toks) or bool(readout20 & set(gate_toks))
            kind = ("direct" if (r_read <= R["direct_jlens"] and r_unemb <= R["direct_unembedding"]) else
                    "indirect" if (r_read <= R["indirect_jlens"] and r_unemb > R["indirect_min_unembedding"]) else None)
            cands.append({"layer": L, "neuron": n, "sign": "+" if s > 0 else "-", "cos": float(cos[n]),
                          "rank_jlens": r_read, "rank_unembedding": r_unemb, "sign_ok": bool(sign_ok),
                          "gate_ok": bool(gate_ok), "kind": kind,
                          "kept": bool((sign_ok or not require_sign) and (gate_ok or not require_gate) and kind is not None),
                          "readout": [tok.decode([x]) for x in ro.topk(8).indices.tolist()]})
        if progress:
            progress((li + 1) / (L1 - max(L0, 1) + 1), f"selection, layer {L}")
    kept = [c for c in cands if c["kept"]]
    best = {k: (sorted([c for c in kept if c["kind"] == k], key=lambda c: (c["rank_jlens"], -abs(c["cos"])))[:1] or [None])[0]
            for k in ("direct", "indirect")}
    return {"word": word, "token_id": t, "layers": [max(L0, 1), L1], "candidates": cands, "direct": best["direct"],
            "indirect": best["indirect"], "has_both": best["direct"] is not None and best["indirect"] is not None,
            "thresholds": R, "require_sign": require_sign, "require_gate": require_gate,
            "mode": "paper (Appendix C.2)" if paper else "relaxed (not paper)",
            "criteria": "Appendix C.2 (top-50 by |cos| with the word's J-lens direction; sign = larger Pile-10k activations; "
                        "gate J-lens check; direct: ranks ≤6/≤6, indirect: ≤10/>500)"}


def _signed_unit(handle, layer: int, neuron: int, sign: str) -> torch.Tensor:
    w = handle.adapter.output_vector(layer, neuron).detach().float().cpu() * (1 if sign == "+" else -1)
    return w / w.norm()


def sweep(handle, t: int, vectors: dict[str, torch.Tensor], prompts: list[str] | None = None,
          strengths: list[float] | None = None, n_random: int = 3, seed: int = 0, layers: list[int] | None = None,
          progress=None) -> dict:
    """Inject each unit vector at every layer; return gains over random controls."""
    ad, tok = handle.adapter, handle.tokenizer
    prompts = prompts or PROMPTS
    strengths = strengths or STRENGTHS
    layers = layers if layers is not None else list(range(ad.n_layers))
    g = torch.Generator().manual_seed(seed)
    rnd = torch.randn(n_random, ad.d_model, generator=g)
    rnd = rnd / rnd.norm(dim=1, keepdim=True)
    last = ad.n_layers - 1
    out = {name: np.zeros((len(layers), len(strengths), len(prompts))) for name in vectors}
    ctrl = np.zeros((len(layers), len(strengths), len(prompts)))
    ctrl_sd = np.zeros((len(layers), len(strengths), len(prompts)))
    base_logit = np.zeros(len(prompts))
    refs = []
    total = len(prompts) * len(layers) * len(strengths) * (len(vectors) + n_random)
    done = 0
    for pi, p in enumerate(prompts):
        ids = tok(p, return_tensors="pt").input_ids[0]
        base = run_forward(handle, ids, CaptureSpec(layers=[last], points=("resid_post",), final=False))
        hf = base.get("resid_post", last)
        ref = float(hf[1:].norm(dim=-1).mean()) if hf.shape[0] > 1 else float(hf.norm(dim=-1).mean())
        refs.append(ref)
        base_logit[pi] = float(base.logits[-1, t])
        for li, L in enumerate(layers):
            for fi, f in enumerate(strengths):
                def logit_with(v):
                    plan = InterventionPlan(vector_adds=[VectorAdd(L, v * (f * ref), "resid_post", None, 1.0)])
                    return float(run_forward(handle, ids, None, plan).logits[-1, t])
                cs = [logit_with(r) for r in rnd]
                ctrl[li, fi, pi] = float(np.mean(cs))
                ctrl_sd[li, fi, pi] = float(np.std(cs, ddof=1)) if len(cs) > 1 else 0.0
                for name, v in vectors.items():
                    out[name][li, fi, pi] = logit_with(v)
                done += n_random + len(vectors)
                if progress:
                    progress(done / total, f"prompt {pi + 1}/{len(prompts)}, layer {L}, f={f}")
    gains = {name: (out[name] - ctrl).tolist() for name in vectors}
    return {"layers": layers, "strengths": strengths, "prompts": prompts, "ref_norms": refs, "baseline_logit": base_logit.tolist(),
            "control_logit": ctrl.tolist(), "control_logit_sd": ctrl_sd.tolist(), "logit": {k: v.tolist() for k, v in out.items()}, "gain": gains, "n_random": n_random}


def run_concept(handle, lens, word: str, prompts: list[str] | None = None, strengths: list[float] | None = None,
                n_random: int = 3, seed: int = 0, extra: dict | None = None, ranks: dict | None = None,
                require_sign: bool = True, require_gate: bool = True, progress=None) -> dict:
    """Select direct/indirect neurons for a word and sweep both (plus any extra signed neurons) across all layers."""
    prog = progress or (lambda p, m="": None)
    sel = select_neurons(handle, lens, word, ranks=ranks, require_sign=require_sign, require_gate=require_gate,
                         progress=lambda p, m: prog(0.2 * p, m))
    vectors, meta = {}, {}
    for kind in ("direct", "indirect"):
        c = sel[kind]
        if c:
            vectors[kind] = _signed_unit(handle, c["layer"], c["neuron"], c["sign"])
            meta[kind] = c
    for name, spec in (extra or {}).items():
        vectors[name] = _signed_unit(handle, spec["layer"], spec["neuron"], spec.get("sign", "+"))
        meta[name] = spec
    if not vectors:
        return {"word": word, "selection": sel, "status": "no qualifying neurons", "sweep": None}
    sw = sweep(handle, sel["token_id"], vectors, prompts, strengths, n_random, seed,
               progress=lambda p, m: prog(0.2 + 0.8 * p, m))
    nL = handle.adapter.n_layers
    cutoff = int(np.floor(0.9 * nL))  # layers before the last tenth of depth
    summary = {}
    for name, c in meta.items():
        G = np.array(sw["gain"][name])  # [layers, strengths, prompts]
        own = c["layer"]
        summary[name] = {"own_layer": own, "gain_at_own_layer": G[own].tolist(),
                         "beats_control_by_1_at_own_layer_all": bool((G[own] > 1).all()),
                         "above_control_share_before_last_tenth": float((G[:cutoff] > 0).mean()),
                         "mean_gain_before_last_tenth_f025": float(G[:cutoff, sw["strengths"].index(0.25) if 0.25 in sw["strengths"] else 0].mean())}
    kept = all(summary[k]["beats_control_by_1_at_own_layer_all"] for k in ("direct", "indirect") if k in summary) and \
        all(k in summary for k in ("direct", "indirect"))
    return {"word": word, "token_id": sel["token_id"], "selection": {k: sel[k] for k in ("direct", "indirect", "has_both", "layers", "criteria",
                                                                                     "thresholds", "mode")},
            "n_candidates": len(sel["candidates"]), "n_kept_candidates": sum(c["kept"] for c in sel["candidates"]),
            "candidates_kept": [c for c in sel["candidates"] if c["kept"]][:40],
            "vectors": meta, "sweep": sw, "summary": summary, "concept_kept_by_paper_filter": kept,
            "cutoff_layer_exclusive": cutoff}


def inspect_injection(handle, prompt: str, layer: int, vec: torch.Tensor, strength_f: float, target: int | None = None,
                      k: int = 10) -> dict:
    """Baseline vs. injected predictions for one layer (the 'click a layer' view)."""
    ad, tok = handle.adapter, handle.tokenizer
    ids = tok(prompt, return_tensors="pt").input_ids[0]
    last = ad.n_layers - 1
    base = run_forward(handle, ids, CaptureSpec(layers=[last], points=("resid_post",), final=False))
    hf = base.get("resid_post", last)
    ref = float(hf[1:].norm(dim=-1).mean()) if hf.shape[0] > 1 else float(hf.norm(dim=-1).mean())
    v = vec / vec.norm()
    mod = run_forward(handle, ids, None, InterventionPlan(vector_adds=[VectorAdd(layer, v * (strength_f * ref), "resid_post", None, 1.0)]))
    out = {"layer": layer, "f": strength_f, "ref_norm": ref, "baseline_top_k": metrics.top_k(tok, base.logits[-1], k),
           "injected_top_k": metrics.top_k(tok, mod.logits[-1], k),
           "comparison": metrics.compare(tok, base.logits[-1], mod.logits[-1], k, [target] if target is not None else [])}
    return out
