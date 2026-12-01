"""Appendix C.3: a concept's neurons in different layers add different facets of it.

Per layer, the neuron whose mean activation at the concept word differs most between the target word and its
same-category controls (e.g. moon vs. sun, star, sky, sea), among neurons whose mean gate pre-activation is positive on
the target word; the sign of the difference is the sign used. Sentences end at the word (16 templates by default).

  * readouts: J-lens of each neuron's signed output vector at its own layer (top 10)
  * orthogonality: mean |cos| between every pair of the concept's unit output vectors, vs. replacing each neuron by a
    random neuron of the same layer (20 draws)
  * causal links (only drawn when an intervention supports them): add neuron i's unit signed output vector at its own
    layer, at every position, with norm ½ × the mean residual norm after that layer, on 8 neutral prompts; measure each
    later neuron j's activation at the last position and the logit change of j's 10 readout tokens; both minus the same
    for 6 random unit directions added the same way. Arrow i → j when the activation change has z > 8 vs. the randoms.
  * facet word-raising: mean over pairs of the logit-change matrix within a user-labelled facet vs. across facets
    (labels are annotations you assign; computed in the UI from the returned matrix).
"""

from __future__ import annotations

import numpy as np
import torch

from instrumentation.activation_cache import CaptureSpec, run_forward
from instrumentation.interventions import InterventionPlan, VectorAdd

TEMPLATES = [
    "Last night I looked up and noticed the {}", "She wrote a short poem about the {}", "In the picture you can clearly see the {}",
    "My grandmother told me a story about the {}", "The children drew a picture of the {}", "He could not stop thinking about the {}",
    "The documentary was entirely about the {}", "Everyone in the room was talking about the {}", "The first thing she noticed was the {}",
    "They wrote a long essay on the {}", "The song was inspired by the {}", "We spent the whole evening watching the {}",
    "The museum had an exhibit about the {}", "The teacher asked us to describe the {}", "In my dream I saw the {}",
    "The article explained the history of the {}"]
NEUTRAL = ["I looked up and saw a", "Let me tell you about", "The next thing I want to mention is", "She said that the",
           "In this article we discuss", "Here is a short story about", "The most important part is", "He pointed at the"]
Z_EDGE = 8.0


def _last_acts(handle, sentences: list[str], layers: range):
    acts, gates = [], []
    for s in sentences:
        ids = handle.tokenizer(s, return_tensors="pt").input_ids[0]
        r = run_forward(handle, ids, CaptureSpec(points=("act", "gate_pre"), final=False))
        acts.append(torch.stack([r.get("act", L)[-1] for L in layers]))
        gates.append(torch.stack([r.get("gate_pre", L)[-1] for L in layers]))
    return torch.stack(acts), torch.stack(gates)  # [S, L, N]


def select(handle, target: str, controls: list[str], templates: list[str] | None = None, progress=None) -> list[dict]:
    ad = handle.adapter
    templates = templates or TEMPLATES
    layers = range(ad.n_layers)
    a_t, g_t = _last_acts(handle, [t.format(target) for t in templates], layers)
    if progress:
        progress(0.2, "target sentences")
    a_c = torch.cat([_last_acts(handle, [t.format(c) for t in templates], layers)[0] for c in controls])
    diff = a_t.mean(0) - a_c.mean(0)  # [L, N]
    gate_pos = g_t.mean(0) > 0
    score = torch.where(gate_pos, diff.abs(), torch.full_like(diff, -1.0))
    out = []
    for L in layers:
        n = int(score[L].argmax())
        out.append({"layer": L, "neuron": n, "sign": "+" if diff[L, n] > 0 else "-", "diff": float(diff[L, n]),
                    "mean_act_target": float(a_t[:, L, n].mean()), "mean_act_controls": float(a_c[:, L, n].mean()),
                    "mean_gate_target": float(g_t[:, L, n].mean())})
    return out


def run(handle, lens, target: str, controls: list[str], templates: list[str] | None = None, n_random: int = 6,
        n_baseline_draws: int = 20, seed: int = 0, readout_k: int = 10, progress=None) -> dict:
    ad, tok = handle.adapter, handle.tokenizer
    prog = progress or (lambda p, m="": None)
    neurons = select(handle, target, controls, templates, lambda p, m: prog(0.3 * p, m))
    prog(0.3, "readouts")
    vecs = []
    for c in neurons:
        w = ad.output_vector(c["layer"], c["neuron"]).detach().float() * (1 if c["sign"] == "+" else -1)
        w = w / w.norm()
        vecs.append(w)
        ro = lens.readout(tok, c["layer"], w, k=readout_k)
        c["readout"] = [x["text"] for x in ro["plus"]["top"]]
        c["readout_ids"] = [x["id"] for x in ro["plus"]["top"]]
    V = torch.stack(vecs)
    C = (V @ V.T).abs()
    iu = torch.triu_indices(len(vecs), len(vecs), 1)
    mean_abs_cos = float(C[iu[0], iu[1]].mean())
    g = torch.Generator().manual_seed(seed)
    base = []
    for _ in range(n_baseline_draws):
        R = []
        for c in neurons:
            m = ad.d_mlp(c["layer"])
            r = ad.output_vector(c["layer"], int(torch.randint(m, (1,), generator=g))).detach().float()
            R.append(r / r.norm())
        R = torch.stack(R)
        CR = (R @ R.T).abs()
        base.append(float(CR[iu[0], iu[1]].mean()))

    # causal effects of each neuron's vector on later neurons (activations) and on readout tokens (logits)
    rnd = torch.randn(n_random, ad.d_model, generator=g)
    rnd = rnd / rnd.norm(dim=1, keepdim=True)
    nN = len(neurons)
    d_act = np.zeros((nN, nN))      # i -> j activation change (mean over prompts), minus random mean
    z_act = np.full((nN, nN), np.nan)
    d_logit = np.zeros((nN, nN))    # i -> mean logit change of j's readout tokens, minus random mean
    bases = []
    for p in NEUTRAL:
        ids = tok(p, return_tensors="pt").input_ids[0]
        r = run_forward(handle, ids, CaptureSpec(points=("act", "resid_post"), final=False))
        bases.append((ids, r))
    for i, ci in enumerate(neurons):
        L = ci["layer"]
        effects, rand_effects = [], []
        for ids, r0 in bases:
            hn = r0.get("resid_post", L)
            scale = 0.5 * float(hn[1:].norm(dim=-1).mean() if hn.shape[0] > 1 else hn.norm(dim=-1).mean())
            a0 = np.array([float(r0.get("act", cj["layer"])[-1, cj["neuron"]]) for cj in neurons])
            lp0 = torch.log_softmax(r0.logits[-1].double(), -1)

            def measure(vec):
                plan = InterventionPlan(vector_adds=[VectorAdd(L, vec * scale, "resid_post", None, 1.0)])
                rr = run_forward(handle, ids, CaptureSpec(points=("act",), final=False), plan)
                a = np.array([float(rr.get("act", cj["layer"])[-1, cj["neuron"]]) for cj in neurons]) - a0
                lp = torch.log_softmax(rr.logits[-1].double(), -1) - lp0
                lg = np.array([float(lp[cj["readout_ids"]].mean()) for cj in neurons])
                return a, lg
            effects.append(measure(vecs[i]))
            rand_effects.append([measure(rv) for rv in rnd])
        A = np.mean([e[0] for e in effects], 0)
        Lg = np.mean([e[1] for e in effects], 0)
        RA = np.array([[re[k][0] for k in range(n_random)] for re in rand_effects]).mean(0)  # [n_random, N]
        RL = np.array([[re[k][1] for k in range(n_random)] for re in rand_effects]).mean(0)
        d_act[i] = A - RA.mean(0)
        sd = RA.std(0, ddof=1)
        z_act[i] = np.where(sd > 0, (A - RA.mean(0)) / np.where(sd > 0, sd, 1), np.nan)
        d_logit[i] = Lg - RL.mean(0)
        prog(0.3 + 0.7 * (i + 1) / nN, f"causal effects of neuron {i + 1}/{nN} (layer {L})")
    edges = [{"from": i, "to": j, "z": float(z_act[i, j]), "delta_activation": float(d_act[i, j])}
             for i in range(nN) for j in range(nN) if neurons[j]["layer"] > neurons[i]["layer"]
             and not np.isnan(z_act[i, j]) and z_act[i, j] > Z_EDGE]
    return {"target": target, "controls": controls, "neurons": neurons, "mean_abs_cos": mean_abs_cos,
            "random_mean_abs_cos": float(np.mean(base)), "random_mean_abs_cos_sd": float(np.std(base)),
            "activation_effect": d_act.tolist(), "activation_z": np.nan_to_num(z_act, nan=0.0).tolist(),
            "readout_logit_effect": d_logit.tolist(), "edges": edges, "edge_rule": f"z > {Z_EDGE} vs {n_random} random directions",
            "templates": templates or TEMPLATES, "neutral_prompts": NEUTRAL,
            "paper_reference": "mean |cos| 0.019–0.043 vs 0.011–0.013 random; own-facet words raised 1.5–2.7× more than other facets'"}
