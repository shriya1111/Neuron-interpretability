"""Appendix C.1: does a middle-layer MLP remove directions from the residual stream?

For each layer, the average linear map of the MLP on the residual stream, over N Pile-10k documents:

    M = W_down ( diag(E[s · SiLU'(g) · u]) W_gate + diag(E[s · SiLU(g)]) W_up ) diag(gamma)

g, u = gate and up pre-activations, gamma = gain of the RMSNorm in front of the MLP, s = 1/rms of the token's residual
stream (resid_mid), so M maps the residual stream itself. Singular values of I + M: 0 = the MLP removes the direction,
1 = unchanged. "Strongly shrunk" = singular value < 0.1. Expectations are over all positions except position 0.
The most-shrunk directions (right singular vectors) are read with the J-lens of the same layer, both signs.
The paper also tests attention sublayers; NeuronLab does not (yet).
"""

from __future__ import annotations

import numpy as np
import torch

from datasets_nl import corpus
from instrumentation.activation_cache import CaptureSpec, run_forward


def _silu_prime(z: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(z)
    return s * (1 + z * (1 - s))


def run(handle, lens=None, n_docs: int = 120, seed: int = 0, n_readout_dirs: int = 5, k: int = 10, progress=None) -> dict:
    ad, tok = handle.adapter, handle.tokenizer
    nL, d = ad.n_layers, ad.d_model
    docs = corpus.reference_docs(tok, n_docs, seed + 7)
    c1 = [torch.zeros(ad.d_mlp(L), dtype=torch.float64) for L in range(nL)]
    c2 = [torch.zeros(ad.d_mlp(L), dtype=torch.float64) for L in range(nL)]
    n_tok = 0
    for i, doc in enumerate(docs):
        ids = corpus.tokenize(tok, doc["text"])
        res = run_forward(handle, ids, CaptureSpec(points=("resid_pre", "attn_out", "gate_pre", "up"), final=False))
        for L in range(nL):
            rm = (res.get("resid_pre", L) + res.get("attn_out", L))[1:].double()
            eps = getattr(ad.mlp_norm(L), "variance_epsilon", 1e-6)
            s = 1.0 / torch.sqrt(rm.pow(2).mean(-1, keepdim=True) + eps)
            gt = res.get("gate_pre", L)[1:].double()
            up = res.get("up", L)[1:].double()
            c1[L] += (s * _silu_prime(gt) * up).sum(0)
            c2[L] += (s * torch.nn.functional.silu(gt)).sum(0)
        n_tok += ids.numel() - 1
        if progress:
            progress(0.8 * (i + 1) / len(docs), f"document {i + 1}/{len(docs)}")
    layers = []
    for L in range(nL):
        mlp = ad.mlp(L)
        Wg = mlp.gate_proj.weight.detach().double()
        Wu = mlp.up_proj.weight.detach().double()
        Wdn = mlp.down_proj.weight.detach().double()
        gam = ad.mlp_norm(L).weight.detach().double()
        A = (c1[L] / n_tok)[:, None] * Wg + (c2[L] / n_tok)[:, None] * Wu
        M = Wdn @ A * gam[None, :]
        U, S, Vh = torch.linalg.svd(torch.eye(d, dtype=torch.float64) + M)
        order = torch.argsort(S)
        row = {"layer": L, "n_strongly_shrunk": int((S < 0.1).sum()), "min_singular_value": float(S.min()),
               "smallest_singular_values": S[order[:10]].tolist()}
        if lens is not None:
            dirs = []
            for j in order[:n_readout_dirs].tolist():
                v = Vh[j].float()
                ro = lens.readout(tok, L, v, k=k)
                dirs.append({"singular_value": float(S[j]), "plus": [x["text"] for x in ro["plus"]["top"]],
                             "minus": [x["text"] for x in ro["minus"]["top"]]})
            row["most_shrunk_directions"] = dirs
        layers.append(row)
        if progress:
            progress(0.8 + 0.2 * (L + 1) / nL, f"SVD layer {L}")
    mid = [r for r in layers if 0.15 * nL <= r["layer"] <= 0.85 * nL]
    return {"n_docs": len(docs), "n_tokens": n_tok, "layers": layers,
            "middle_layers_total_shrunk": int(sum(r["n_strongly_shrunk"] for r in mid)),
            "middle_layers_median_shrunk": float(np.median([r["n_strongly_shrunk"] for r in mid])) if mid else None,
            "middle_layers_max_shrunk": int(max([r["n_strongly_shrunk"] for r in mid] or [0])),
            "paper_reference": "Llama-3.1-8B: 84 strongly shrunk directions over middle layers (15–85% depth), median 0–1 per layer, max 10",
            "method": "M = W_down(diag(E[s SiLU'(g) u]) W_gate + diag(E[s SiLU(g)]) W_up) diag(gamma); singular values of I + M"}
