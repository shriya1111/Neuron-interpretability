# Automated test results

## Phase 1 — 2026-11-26

Environment: CPU only (4 cores), Python 3.13, torch 2.15.0, transformers 5.24.1, float32.
Command: `cd backend && pytest -v`

**57 passed, 0 failed, 0 skipped.**

Tiny random models (Llama, Qwen2, Qwen3 configs; no download) cover most tests. Tests marked
`test_real_model` use the real `Qwen/Qwen2.5-0.5B` checkpoint (revision `060db6499f32faf8b98477b0a26969ef7d8b9987`).

| Check | Result |
|---|---|
| Hooked forward == uninstrumented forward | bitwise equal (all 3 architectures + real model) |
| Σ a_i w_i (+ bias) == MLP output | max rel. error < 1e-5 (tiny), 2.9e-7 (Qwen2.5-0.5B), 3.3e-7 (Qwen3-0.6B, manual check) |
| MLP bias handled; reconstruction without bias fails | yes |
| Recomputed gate/up/SiLU/activation == hooked values | error < 1e-4 |
| x = RMSNorm(resid_mid) recomputed from the raw residual | error < 1e-4 |
| Zero / scale / negate / set deltas == (a′−a)·w at chosen positions only | atol 1e-5 |
| Scaling is proportional | yes |
| Hook ablation == independent weight edit on a deep copy; original weights unchanged | yes |
| Hooks removed after normal runs and after exceptions | yes |
| Repeated baseline runs identical | bitwise |
| Token ↔ string round trip incl. leading whitespace (" John" ≠ "John") | yes |
| Layer/neuron/position validation; paper-neuron checkpoint guard | yes |
| Attention capture: rows sum to 1, causal, Transformers' own hooks don't alter logits | yes |
| Concurrent API requests (16 mixed requests across 8 threads) | all 200, 0 hooks left |

A bug found and fixed during Phase 1: the API's post-request hook-leak check counted hooks without
holding the model lock, so concurrent requests could see each other's hooks and fail with 500
(the check refused to return results, as designed). It is fixed, and the concurrency test above guards it.

UI end-to-end check (headless Chromium against the running backend with Qwen2.5-0.5B): the explorer shows
the real prediction " Rip" (p = 0.9394) for "The password cracking tool is called John the". The microscope
shows a reconstruction error of 2.93e-7. A zero-ablation of L10 n0 at the last token gives KL 7.65e-8.
No console errors.

## Phase 2 — 2026-11-26

Primary model switched to **Qwen3-0.6B** (revision `c1899de289a04d12100db370d81485cdf75e47ca`).
Command: `cd backend && pytest -v` → **80 passed**. Cross-check: `NEURONLAB_TEST_MODEL=Qwen/Qwen2.5-0.5B pytest tests/test_real_model.py` → **5 passed**.

New checks:

| Check | Result |
|---|---|
| Folded logit-lens scores == W_U(γ⊙w) in float64 | atol 1e-4 |
| Readout of −w is the exact negation of +w | yes |
| Residual lens at the last layer == model logits | max abs error 1.9e-6 (Qwen3-0.6B) |
| Direct logit attribution == hand-computed direct effect | rel 1e-6 |
| Zero ablation == adding −a·w via the vector-add path | atol 1e-5 |
| Vector add affects only the chosen positions; zero vector is a no-op | yes |
| Random control directions have exactly matched norm; seeded | yes |
| Neuron search == brute force | same best neuron and cosine |
| Real-model API: lens endpoints, candidate scan, Type 1 experiment, input validation | all pass |

UI end-to-end (headless Chromium, Qwen3-0.6B): Vocabulary Lenses (neuron readout, residual lens) and the
Polysemanticity Lab (scan → run experiment → verdict "inconclusive" for L27 n81 −) render with no console errors.

## Atlas + Weight Editor — 2026-11-26

`cd backend && pytest -q` → **108 passed** (102 earlier + 3 Atlas reader + 3 more weight-edit/API).

| Check | Result |
|---|---|
| prune == activation zero-ablation; revert is bit-identical | yes |
| scale_output == activation scale; scale of up row == activation scale | atol 1e-4 |
| set_output / add_direction exact; revert restores exactly | yes |
| original_weights() reproduces the unedited model exactly, then restores the edits | bitwise |
| overlapping edits must be reverted in order; failed edits roll back | yes |
| real model: prune → provenance lists edit → compare (incl. held-out) → revert all → logits bit-identical | yes |
| Atlas reader on a synthetic atlas: snippets, prefixes, rates, sorting, search, validation | yes |
| Atlas scan vs. local recomputation (16 random top firings) | max rel. error 3.5e-6; all gates open |
| Pile-10k after exclusions | 7,070 docs (paper: 7,070) |

UI end-to-end (headless Chromium):
* **Weight Editor:** apply prune → banner → compare (perplexity ratio 1.0118 for L27 n81) → revert all → banner gone.
* **Atlas:** overview canvas, word search (15 hits for "John"), neuron page, ablate-on-firing, `j` key navigation and the
  layer table all work.
* No console errors.

## Phase 3 (J-lens) — 2026-11-27

`pytest -q` → **124 passed** (18 J-lens tests across 3 architectures, plus a real-model J-lens API test).

| Check | Result |
|---|---|
| Directions = normalized rows of (W_U·diag γ)·J_l; last layer = unembedding | atol 1e-5 |
| Readout of −w = negated cosines; top token = argmax cosine | yes |
| J-share: nonnegative, ≤ 25 terms, ∈ [0,1], equals an independent NNLS on its support | 1e-8 |
| J-share of a token direction = 1 with 1 term; monotone in K; batch == single | yes |
| Random baseline seeded and reproducible; high/low classification | yes |
| Context derivative (autograd) == symmetric finite difference | rel 1e-2 |
| At the last layer, corpus-lens slope == exact derivative | rel 1e-4 |
| Real model: fitted lens loads (27 × 1024², finite); residual J-lens puts " John" at rank 1 at L26; small-ε validation within 10% | yes |

UI (headless Chromium): Atlas L14 n2000 shows logit-lens and J-lens chips and computes J-share (0.0587, middle,
37.9th pct of 256). Lenses → validate renders three curves. No console errors.

## Phase 4 + J-share census — 2026-11-27

`pytest -q` → all pass (Phase 4 adds tests for the job runner, corpus helpers incl. CJK words, Type 3 verdict rules,
paper constants, scanner split, padding-row exclusion, and the J-lens direction weight edit).

| Check | Result |
|---|---|
| Pile-10k after excluding 4 subsets | 7,070 documents (paper: 7,070) |
| Type 3 verdict rules (supported / contradicted / inconclusive / insufficient) | unit-tested on constructed inputs |
| Paper constants (150, 40, 200, 20, 5, 0.07, 0.03, 3, ¼, 15, ½) | asserted |
| Embedding padding rows never in readouts or J-share | yes |
| J-share census on GPU vs local implementation (L14, 5 neurons × 2 signs) | max diff 6.7e-9 |
| Job runner: done / failed / cancelled | yes |

UI (headless Chromium):
* census chart renders (15.9% / 67.0% / 17.1%);
* Atlas shows census J-share;
* scanner job over layers 20–22 returns 60 candidates;
* Type 2 and Type 3 tabs load;
* no console errors.

<details><summary>Full pytest listing</summary>

```
tests/test_correctness.py::test_hooked_matches_plain[llama] PASSED
tests/test_correctness.py::test_hooked_matches_plain[qwen2] PASSED
tests/test_correctness.py::test_hooked_matches_plain[qwen3] PASSED
tests/test_correctness.py::test_reconstruction[llama] PASSED
tests/test_correctness.py::test_reconstruction[qwen2] PASSED
tests/test_correctness.py::test_reconstruction[qwen3] PASSED
tests/test_correctness.py::test_reconstruction_with_bias PASSED
tests/test_correctness.py::test_inspector_recompute[llama] PASSED
tests/test_correctness.py::test_inspector_recompute[qwen2] PASSED
tests/test_correctness.py::test_inspector_recompute[qwen3] PASSED
tests/test_correctness.py::test_output_vector_is_down_proj_column[llama] PASSED
tests/test_correctness.py::test_output_vector_is_down_proj_column[qwen2] PASSED
tests/test_correctness.py::test_output_vector_is_down_proj_column[qwen3] PASSED
tests/test_correctness.py::test_intervention_delta[llama-zero-0.0-0.0] PASSED
tests/test_correctness.py::test_intervention_delta[llama-scale-2.5-2.5] PASSED
tests/test_correctness.py::test_intervention_delta[llama-negate-0.0--1.0] PASSED
tests/test_correctness.py::test_intervention_delta[llama-scale-0.0-0.0] PASSED
tests/test_correctness.py::test_intervention_delta[qwen2-zero-0.0-0.0] PASSED
tests/test_correctness.py::test_intervention_delta[qwen2-scale-2.5-2.5] PASSED
tests/test_correctness.py::test_intervention_delta[qwen2-negate-0.0--1.0] PASSED
tests/test_correctness.py::test_intervention_delta[qwen2-scale-0.0-0.0] PASSED
tests/test_correctness.py::test_intervention_delta[qwen3-zero-0.0-0.0] PASSED
tests/test_correctness.py::test_intervention_delta[qwen3-scale-2.5-2.5] PASSED
tests/test_correctness.py::test_intervention_delta[qwen3-negate-0.0--1.0] PASSED
tests/test_correctness.py::test_intervention_delta[qwen3-scale-0.0-0.0] PASSED
tests/test_correctness.py::test_set_override[llama] PASSED
tests/test_correctness.py::test_set_override[qwen2] PASSED
tests/test_correctness.py::test_set_override[qwen3] PASSED
tests/test_correctness.py::test_scaling_is_proportional[llama] PASSED
tests/test_correctness.py::test_scaling_is_proportional[qwen2] PASSED
tests/test_correctness.py::test_scaling_is_proportional[qwen3] PASSED
tests/test_correctness.py::test_ablation_matches_weight_edit[llama] PASSED
tests/test_correctness.py::test_ablation_matches_weight_edit[qwen2] PASSED
tests/test_correctness.py::test_ablation_matches_weight_edit[qwen3] PASSED
tests/test_correctness.py::test_compare_runs_layer_checks[llama] PASSED
tests/test_correctness.py::test_compare_runs_layer_checks[qwen2] PASSED
tests/test_correctness.py::test_compare_runs_layer_checks[qwen3] PASSED
tests/test_correctness.py::test_hooks_removed_on_error[llama] PASSED
tests/test_correctness.py::test_hooks_removed_on_error[qwen2] PASSED
tests/test_correctness.py::test_hooks_removed_on_error[qwen3] PASSED
tests/test_correctness.py::test_repeat_baseline_identical[llama] PASSED
tests/test_correctness.py::test_repeat_baseline_identical[qwen2] PASSED
tests/test_correctness.py::test_repeat_baseline_identical[qwen3] PASSED
tests/test_correctness.py::test_validation[llama] PASSED
tests/test_correctness.py::test_validation[qwen2] PASSED
tests/test_correctness.py::test_validation[qwen3] PASSED
tests/test_correctness.py::test_paper_neuron_checkpoint_guard PASSED
tests/test_correctness.py::test_dimensions_read_from_model[llama] PASSED
tests/test_correctness.py::test_dimensions_read_from_model[qwen2] PASSED
tests/test_correctness.py::test_dimensions_read_from_model[qwen3] PASSED
tests/test_correctness.py::test_attention_capture_and_foreign_hooks[llama] PASSED
tests/test_correctness.py::test_attention_capture_and_foreign_hooks[qwen2] PASSED
tests/test_correctness.py::test_attention_capture_and_foreign_hooks[qwen3] PASSED
tests/test_real_model.py::test_real_hooked_matches_plain_and_reconstructs PASSED
tests/test_real_model.py::test_tokens_leading_whitespace PASSED
tests/test_real_model.py::test_api_end_to_end PASSED
tests/test_real_model.py::test_api_concurrent_requests PASSED
============================= 57 passed in 11.46s ==============================
```
</details>

## Phases 5–6 — 2026-12-01

Command: `cd backend && pytest -q` (Qwen3-0.6B cached, CPU). **154 passed, 0 failed.**

| New check | Result |
|---|---|
| Single-token C.1 MLP map == autograd Jacobian (1/rms fixed) | atol 1e-8 (float64) |
| SiLU′ == autograd | atol 1e-12 |
| One sweep cell recomputed by hand == `sweep()`; own unembedding direction at the last block beats random | yes |
| `replace` op writes the given activations at the given positions only | atol 1e-6 |
| Patching every position of `resid_post` at L0 with run B's values reproduces run B's logits | atol 1e-4 |
| Attribution gradient (down_proj pre-hook, autograd) == central finite difference through `add` | rtol 2e-2 (all 3 architectures) |
| Subject positions from offsets decode back to the subject; auto made-up subjects pass token-count and p < 0.05 checks (real model) | yes |
| Removing 0 neurons, or restoring all groups, gives the baseline exactly; step-5 "all removed" == step-4 point | atol 1e-6 |

**Regression found and fixed.** The logit lens's `bottom_by_score` list could select masked padding rows, whose
score is −inf. JSON then fails with "Out of range float" (`/lens/logit`, `kind: neuron`). This was a side effect of the
padding-row fix. Bottom tokens are now chosen with padding masked on that side too, and `test_phase2_api` covers it.

**UI end-to-end check.** Headless Chromium was run against the local backend with Qwen3-0.6B. No page errors.
* **`/steering`:**
  * The relaxed *moon* sweep plots 28 points per curve with the random ±1 sd band.
  * Clicking L10 opens the injected top-k: p(" moon") goes from 1.2e-4 to 1.2e-3, rank 755 → 50.
* **`/recall`:**
  * The Eiffel preset runs all five steps through the UI's background jobs.
  * Step 1 auto-fills the made-up subjects.
  * The flow, attribution, removal and restore views render.
