"""Phase 5: C.1 linearization pieces and the C.2 injection sweep, on tiny models."""

import numpy as np
import torch

from experiments.cross_layer import sweep
from experiments.mlp_shrink import _silu_prime
from instrumentation.activation_cache import run_forward
from instrumentation.interventions import InterventionPlan, VectorAdd


class _Tok:
    def __call__(self, text, return_tensors=None):
        g = torch.Generator().manual_seed(abs(hash(text)) % (2 ** 31))
        class R: pass
        r = R(); r.input_ids = torch.randint(0, 512, (1, 9), generator=g)
        return r
    def decode(self, x): return f"<{x[0]}>"


def test_silu_prime_matches_autograd():
    z = torch.linspace(-6, 6, 101, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(torch.nn.functional.silu(z).sum(), z)
    assert torch.allclose(_silu_prime(z.detach()), g, atol=1e-12)


def test_mlp_average_map_single_token(tiny, ids):
    """For one token, W_down(diag(SiLU'(g)u)W_gate + diag(SiLU(g))W_up) diag(gamma)/rms equals autograd's Jacobian of
    the MLP output w.r.t. resid_mid *excluding* RMSNorm's projection term — the quantity C.1 averages."""
    ad = tiny.adapter
    L = 1
    mlp, norm = ad.mlp(L), ad.mlp_norm(L)
    h = torch.randn(ad.d_model, dtype=torch.float64)
    eps = norm.variance_epsilon
    rms = torch.sqrt(h.pow(2).mean() + eps)
    x = norm.weight.double() * h / rms
    g = mlp.gate_proj.weight.double() @ x
    u = mlp.up_proj.weight.double() @ x
    M = mlp.down_proj.weight.double() @ (
        (_silu_prime(g.double()) * u.double())[:, None] * mlp.gate_proj.weight.double()
        + torch.nn.functional.silu(g.double())[:, None] * mlp.up_proj.weight.double()) * (norm.weight.double() / rms.double())[None, :]
    # autograd Jacobian with the 1/rms factor held fixed (no projection term)
    def f(hh):
        xx = norm.weight.double() * hh / rms.double()
        return mlp.down_proj.weight.double() @ (torch.nn.functional.silu(mlp.gate_proj.weight.double() @ xx) * (mlp.up_proj.weight.double() @ xx))
    J = torch.autograd.functional.jacobian(f, h)
    assert torch.allclose(M, J, atol=1e-8)


def test_sweep_gains_are_logit_minus_random_mean(tiny):
    tiny.tokenizer = _Tok()
    ad = tiny.adapter
    t = 17
    u = (ad.unembed.weight[t] * ad.final_norm.weight).detach().float()
    r = sweep(tiny, t, {"unemb": u / u.norm()}, prompts=["a b c"], strengths=[0.5], n_random=3, seed=1, layers=[0, ad.n_layers - 1])
    G = np.array(r["gain"]["unemb"])
    assert G.shape == (2, 1, 1)
    # recompute one cell by hand
    ids = tiny.tokenizer("a b c").input_ids[0]
    ref = r["ref_norms"][0]
    L = ad.n_layers - 1
    v = u / u.norm()
    zv = float(run_forward(tiny, ids, None, InterventionPlan(vector_adds=[VectorAdd(L, v * 0.5 * ref, "resid_post")])).logits[-1, t])
    assert np.isclose(r["logit"]["unemb"][1][0][0], zv, atol=1e-4)
    assert np.isclose(G[1, 0, 0], zv - r["control_logit"][1][0][0], atol=1e-4)
    # the token's own unembedding direction injected at the last block must raise it more than random directions do
    assert G[1, 0, 0] > 0


def test_replace_op_and_residual_patch(tiny, ids):
    """'replace' writes given activations; patching resid_post with another run's values reproduces that run downstream."""
    from instrumentation.activation_cache import CaptureSpec
    from instrumentation.interventions import NeuronIntervention, ResidualPatch
    L, ns, pos = 1, [3, 8], [2, 5]
    vals = [[1.5, -2.0], [0.25, 4.0]]
    r = run_forward(tiny, ids, CaptureSpec(layers=[L], points=("act",)), InterventionPlan([NeuronIntervention(L, ns, "replace", positions=pos, values=vals)]))
    am = r.get("act_mod", L)
    assert torch.allclose(am[pos][:, ns], torch.tensor(vals), atol=1e-6)
    # patching every position of resid_post at layer 0 with run B's values makes the rest of the forward equal run B
    ids_b = (ids + 7) % 512
    rb = run_forward(tiny, ids_b, CaptureSpec(layers=[0], points=("resid_post",)))
    patched = run_forward(tiny, ids, None, InterventionPlan(patches=[ResidualPatch(0, list(range(ids.numel())), rb.get("resid_post", 0))]))
    assert torch.allclose(patched.logits, rb.logits, atol=1e-4)
