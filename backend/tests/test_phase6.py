"""Phase 6: factual recall — attribution gradients, subject positions, made-up subjects, removal/restore bookkeeping."""

import numpy as np
import pytest
import torch

from experiments import factual_recall as fr
from instrumentation.activation_cache import run_forward
from instrumentation.interventions import InterventionPlan, NeuronIntervention


def test_attribution_gradient_matches_finite_difference(tiny, ids):
    """d(logit_a − logit_w)/d(activation) from the down_proj pre-hook equals a finite difference through 'add'."""
    a_id, w_id, L, n, pos = 5, 9, 1, 7, 4
    acts, grads = fr._acts_and_grads(tiny, ids, a_id, w_id, [L])
    eps = 1e-2

    def diff(e):
        lg = run_forward(tiny, ids, None, InterventionPlan([NeuronIntervention(L, [n], "add", e, positions=[pos])])).logits[-1].double()
        return float(lg[a_id] - lg[w_id])
    fd = (diff(eps) - diff(-eps)) / (2 * eps)
    assert np.isclose(float(grads[L][pos, n]), fd, rtol=2e-2, atol=1e-4)
    assert acts[L].shape == grads[L].shape


def test_position_sets():
    assert fr.position_set("subject", [2, 3], 8) == [2, 3]
    assert fr.position_set("answer", [2, 3], 8) == [7]
    assert fr.position_set("subject+answer", [2, 3], 8) == [2, 3, 7]
    assert fr.position_set("all", [2, 3], 4) == [0, 1, 2, 3]


@pytest.mark.real_model
def test_real_subject_positions_and_made_up(real):
    p = "The Eiffel Tower is located in the city of"
    pos = fr.subject_positions(real.tokenizer, p, "Eiffel Tower")
    assert real.tokenizer.decode(real.tokenizer(p).input_ids[pos[0]:pos[-1] + 1]).strip() == "Eiffel Tower"
    mu = fr.suggest_made_up(real, p, "Eiffel Tower", "Paris", n=3)
    assert mu
    r = fr.made_up_prompts(real, p, "Eiffel Tower", mu, fr.answer_token(real.tokenizer, "Paris"))
    assert len(r["kept"]) == len(mu) and all(k["answer_prob"] < 0.05 for k in r["kept"])


@pytest.mark.real_model
def test_real_removal_and_restore_bookkeeping(real):
    prompts = ["The Eiffel Tower is located in the city of"]
    mu = fr.suggest_made_up(real, prompts[0], "Eiffel Tower", "Paris", n=3)
    base = fr.baseline(real, prompts, "Paris")["phrasings"][0]["answer_prob"]
    ranked = [{"layer": 20, "neuron": i} for i in range(5)] + [{"layer": 22, "neuron": i} for i in range(5)]
    rm = fr.progressive_removal(real, prompts, "Eiffel Tower", mu, "Paris", ranked, steps=[0, 10], n_random=1)
    assert np.isclose(rm["curve"][0]["answer_prob_mean"], base, atol=1e-6)
    rs = fr.restore_groups(real, prompts, "Eiffel Tower", mu, "Paris", {"all": ranked})
    assert np.isclose(rs["groups"][0]["answer_prob_with_group_restored"], base, atol=1e-6)
    assert np.isclose(rs["all_removed_answer_prob"], rm["curve"][1]["answer_prob_mean"], atol=1e-6)
