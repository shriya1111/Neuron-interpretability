# 14. Factual Recall Lab (Phase 6, Finding 3 / Appendix D)

Page: **Factual Recall Lab** (`/recall`). Backend: `experiments/factual_recall.py`. Endpoints:
`/experiments/factual-recall/{presets,baseline,flow,attribute,removal,restore}`.

## The question

When the model completes *"The novel One Hundred Years of Solitude was written by Gabriel"* with *" García"*,
which neurons do the work? The paper's Finding 3 has two parts:

* The fact travels through **several parallel paths** of interpretable neurons. One example is "answer writers",
  whose output reads as the answer.
* Removing a few dozen of them makes the model forget the fact, while removing random neurons does not. Putting back
  any single path restores much of it.

## Ingredients

| Thing | What it is |
|---|---|
| phrasings | several prompts that all contain the subject and end right before the answer |
| answer | its **first token** is the criterion: recalled ⇔ it is the top-1 prediction |
| wrong answer | a fixed alternative used only for the attribution gradient |
| made-up subjects | same token count and positions as the real subject; the answer's p must be < 0.05 |

Made-up subjects are generated automatically (`suggest_made_up`). Each subject token is replaced by a random token
of the same kind: capitalized word, lowercase word, or word continuation. Short function words (*of*, *and*) are
kept. A candidate is kept only if it re-tokenizes to the same positions and the model does not already predict the
answer. They serve as the "model doesn't know this" reference.

## Step 2 — where does the information flow?

* **Residual copy:** run the made-up prompt, but overwrite the residual stream at the subject positions after layer
  $L$ with the real prompt's values (`ResidualPatch`). Then read p(answer).
  * While the curve is high, the subject positions still carry what is needed.
  * Where it drops, the answer has already been moved to later positions by attention, so copying the subject
    afterwards is too late.
* **MLP-range patching:** on the real prompt, replace the MLP outputs of a block of layers with their outputs on
  made-up subjects. This is done at the subject positions or at the answer position. A large drop means those MLPs
  are necessary there.
* **J-lens rank of the answer** at the last position, by layer. This shows when the answer becomes readable.

## Step 3 — attribution

For neuron $(l,i)$ with activation $a$ at the chosen positions $P$:

$$\text{score}_{l,i}=\frac1{|\text{phrasings}|}\sum_{\text{phrasings}}\sum_{t\in P}\big(a_t^{real}-\overline{a_t^{made\text{-}up}}\big)\cdot\frac{\partial(\mathrm{logit}_{ans}-\mathrm{logit}_{wrong})}{\partial a_t}.$$

This is the first-order (attribution-patching) estimate of how much the logit difference would fall if the
neuron's activation were resampled from made-up subjects.

**How the gradient is taken:** with autograd. A pre-hook on `down_proj` calls `retain_grad()` on its input, which
is exactly the activation vector.

**Test.** `test_attribution_gradient_matches_finite_difference` checks the gradient against a central difference
through the `add` intervention.

Each top candidate also shows:

* the J-lens readout of $\mathrm{sign}(\Delta a)\,w$;
* its gate readout at layer $l-1$.

When the answer token is in that readout's top 20, the neuron is flagged **answer writer**. Every other group name
is **your label**.

## Step 4 — progressive removal

Remove the top-$k$ candidates for $k=1,2,3,5,10,\dots$:

* **resample** (default): set the activation to its mean over made-up subjects, at the same positions (the new
  `replace` op);
* **zero**: set it to 0.

For each $k$ we record, per phrasing: p(answer), its rank, the top-1 token, and the alternatives.

**Controls:** for each $k$, matched random sets, with the same number of neurons from the same layers. The headline
number is the first $k$ at which the answer is no longer top-1 on **every** phrasing.

## Step 5 — restore groups

With all neurons up to that $k$ removed, put one group back and measure the recovery:

$$\text{recovery}=\frac{\log p_{\text{group restored}}-\log p_{\text{all removed}}}{\log p_{\text{baseline}}-\log p_{\text{all removed}}}.$$

All of this happens at inference time. **No weights change.** To make a removal permanent, use the Weight Editor's
*prune*.

**Test.** `test_real_removal_and_restore_bookkeeping` checks two things:

* removing 0 neurons, or restoring everything, gives the baseline exactly;
* "all removed" in step 5 equals the matching point of step 4.

## Differences from the paper

* The paper used Llama-3.1-8B, with facts and made-up subjects checked by Claude. We use Qwen3-0.6B, a handful of
  presets, and made-up subjects checked mechanically.
* The paper's path groups were assigned by reading neurons. Ours are flagged automatically only for answer writers;
  you assign the rest.

## How to try it

1. Open `/recall` and pick a preset (García is the default).
2. Press steps 1 → 5 in order:
   * Step 1 fills in the made-up subjects.
   * Steps 2 and 3 can run together.
   * Step 3 takes about 2–3 min on CPU.
3. Hover any neuron to see its Atlas card. Click it to make it the current neuron for the Microscope and the Weight
   Editor.

Our results are in the lab notebook (chapter 8).
