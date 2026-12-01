# 13. Cross-layer steering, MLP shrink and concept facets (Phase 5, Appendix C)

Page: **Cross-Layer Steering** (`/steering`). It has three tabs, one for each part of Appendix C.
Backend: `experiments/cross_layer.py`, `experiments/mlp_shrink.py`, `experiments/concept_facets.py`.

## The question

A neuron at layer $l$ writes $a\,w$ into the residual stream. Does that write mean the same thing to the layers
that come after it? The paper's Finding 2 says yes, for the most part. Later MLPs seldom erase the directions that
earlier neurons write (C.1). And a direction that the J-lens reads as a word will raise that word when injected at
earlier layers too (C.2). That only works if later layers carry the direction forward and turn it into the word.

## C.1 — the average MLP map ("MLP shrink" tab)

For one token, the MLP output $m(h)=W_{down}\big(\mathrm{SiLU}(W_g x)\odot W_u x\big)$ with
$x=\gamma\odot h/\mathrm{rms}(h)$ has Jacobian (holding the $1/\mathrm{rms}$ factor $s$ fixed)

$$\frac{\partial m}{\partial h}=W_{down}\Big(\mathrm{diag}\big(s\,\mathrm{SiLU}'(g)\odot u\big)W_g+\mathrm{diag}\big(s\,\mathrm{SiLU}(g)\big)W_u\Big)\mathrm{diag}(\gamma).$$

Averaging the two diagonal terms over corpus tokens (Pile-10k) gives one linear map $M$ per layer. The residual
connection means the block maps $h\mapsto h+Mh$, so the singular values of $I+M$ tell us which directions
survive:

* $\sigma\approx 1$: the direction passes through unchanged.
* $\sigma<0.1$: the MLP cancels at least 90% of it ("strongly shrunk").

The tab plots the number of strongly shrunk directions per layer. Click a layer to see the J-lens readouts of its
most-shrunk directions.

**Test.** `test_mlp_average_map_single_token` checks the formula against autograd's Jacobian for one token.
`test_silu_prime_matches_autograd` checks $\mathrm{SiLU}'$ itself.

## C.2 — direct vs indirect neurons and the injection sweep ("Cross-layer injection" tab)

**Selection.** Take the concept word's J-lens direction at each layer $l\in[10\%,82\%]$ of depth. Then:

1. Take the 50 neurons whose $w$ has the largest $|\cos|$ with it. The sign is that of the cosine.
2. *Sign check:* that sign must be the one with larger activations on Pile-10k (from the Atlas scan).
3. *Gate check:* the gate's J-lens readout at layer $l-1$ (top/bottom 15) must contain the word's stem, or
   overlap with the neuron's output readout.
4. **Direct:** J-lens rank ≤ 6 **and** unembedding rank ≤ 6.
   **Indirect:** J-lens rank ≤ 10 **and** unembedding rank > 500. The second kind means the word is visible only
   after later layers transform the direction.

The rank thresholds can be relaxed in the UI. A relaxed run is labelled **"relaxed (not paper)"** everywhere.

**Sweep.** For every layer $L$, strength $f\in\{0.1,0.25,1\}$ and prompt, add $f\cdot\mathrm{REF}\cdot\hat w$ to the
residual stream after block $L$ at every position. REF is the mean final-layer residual norm over the prompt's
tokens, excluding the first one. Then read the word's next-token logit. The same is done with $n$ random unit
directions. The **gain** is

$$\text{gain}(L,f)=\mathrm{logit}_{word}(\hat w\text{ injected})-\overline{\mathrm{logit}_{word}(\text{random injected})}.$$

The grey band is ±1 sd of the random directions. Clicking a point runs `/experiments/cross-layer/inspect`. It
shows the baseline and injected top-k at that layer, and the word's probability and rank before and after.

**Paper's predictions:**

* gain > 1 at the neuron's own layer;
* an indirect neuron's gain stays positive when injected at *earlier* layers;
* a direct neuron needs to be at or after its own layer.

**Test.** `test_sweep_gains_are_logit_minus_random_mean` recomputes one cell of the sweep by hand. It also checks that
the token's own unembedding direction, injected at the last block, beats random directions.

## C.3 — concept facets ("Concept facets" tab)

1. For a target concept (e.g. *France*) and same-category contrasts (*Germany, Italy, …*), run 16 templates.
2. Per layer, pick the neuron with the largest mean activation difference (target − contrasts) with the gate open.
3. Measure two things:
   * **Geometry:** the mean $|\cos|$ between the selected neurons' output directions, against random same-layer
     neurons.
   * **Causality:** inject each neuron's direction (0.5·REF) on 8 neutral prompts. Record:
     * every later selected neuron's activation change (activation effect, z against 6 random directions of the
       same size);
     * the log-prob change of each neuron's J-lens readout tokens.

**The graph draws only edges with z > 8.** Nothing in the graph comes from cosine similarity alone; each edge is
an intervention result.

Facet labels are typed by you and stored in your browser. They are annotations. The "own- vs other-facet gain" box
computes, from the measured readout matrix, the mean effect on neurons with the same label versus different
labels. The paper reports 1.5–2.7× more for the own facet.

## How to try it

1. Open `/steering`. With the default word **moon**, tick *relaxed rank thresholds* and press **select and sweep**
   (about 2–4 min on CPU).
2. Compare the curves to the left of each dotted line. Click a point to see what the injection did to the
   predictions.
3. In *MLP shrink*, run with 120 documents (a few minutes) and click layers.
4. In *Concept facets*, run France vs Germany/Italy/Spain/Japan/Brazil. Label the nodes, then read the
   own-facet ratio.

Results from our runs are in the lab notebook (chapter 8).
