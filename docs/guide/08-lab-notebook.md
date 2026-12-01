# 8. Lab notebook

Dated findings from real runs. Each entry says what was run, what came out, and how much it can be trusted.
Entries are never edited after the fact; corrections are added as new entries.

---

### 2026-11-26 — What Qwen3-0.6B knows about the paper's examples

Next-token probabilities, real forward passes, float32 on CPU:

| Prompt | Top prediction | Paper's answer |
|---|---|---|
| The fourth Gospel was written by the apostle | **" John" 0.416** | John ✔ |
| In the Bible, the Gospel according to Saint | **" John" 0.581** | John ✔ |
| The password cracking tool is called John the | **" Rip" 0.718** | Ripper ✔ |
| Popular password cracking tools include Hashcat and | " Rainbow"; " John" only 0.002 (rank 65) | John ✘ |
| Jaromir Jagr plays the sport of | " football" 0.091 | hockey ✘ |
| Wayne Gretzky played the sport of | " hockey" 0.062 (barely top) | hockey ~ |
| The author of One Hundred Years of Solitude is Gabriel | " García" 0.978 | ✔ |
| To use the package beautifulsoup4 … import | " beautiful" 0.769 | bs4 ✘ (the paper's *post-removal* fallback answer) |
| The CEO of SpaceX and Tesla is Elon | " Musk" 0.982 | ✔ |

**Takeaway.** The small model doesn't know several of the paper's facts, including "John" as the answer for a password
cracker, Jágr → hockey, and bs4. Experiments that need those facts can't be run as specified on this model. We use
contexts the model does know.

---

### 2026-11-26 — Type 1 test of the strongest "John" candidate: inconclusive

**Setup.**
* Contexts (target `" John"`):
  * Gospel: "The fourth Gospel was written by the apostle"
  * Elton: "The British singer and pianist Elton"
  * Beatles: "The Beatles were Paul McCartney, George Harrison, Ringo Starr and"
* Candidate scan (direct logit attribution, minimum over contexts): the top candidate is **L27 n81 (−)**,
  with DLA 0.61 / 0.83 / 0.57.
* 20 matched random-direction controls, seed 0.

| Context | p(John) base → ablated | Δ log p | controls mean | z | status |
|---|---|---|---|---|---|
| Gospel | 0.416 → 0.272 | −0.426 | −0.236 | −0.52 | inconclusive |
| Elton | 0.868 → 0.826 | −0.050 | −0.153 | +0.73 | inconclusive |
| Beatles | 0.946 → 0.936 | −0.010 | −0.031 | +0.56 | inconclusive |

**Readout.** The logit-lens readout of $-w$ ("imiters", "postId", "udeau", "Puppy", …) doesn't mention John.

**Interpretation.**
* Ablating the neuron lowers p(John) in every context, but random directions of the same size, applied the same way,
  lower it about as much.
* The neuron's activation is very large ($a\approx-150$ to $-200$), so any perturbation of that size is disruptive.
* This neuron is therefore **not** shown to be a Type 1 "John" neuron.
* This doesn't contradict the paper, which used Llama-8B, but the paper's headline example doesn't carry over to the
  top direct-path candidate in Qwen3-0.6B.

**Open.**
* Candidates in middle layers act indirectly. They need the J-lens (Phase 3) to be found properly.
* The scan should be repeated with sign filtering, more contexts and more controls.

---

### 2026-11-26 — Logit lens across depth (Gospel prompt)

* `" Jesus"` is the top logit-lens token at layers 20–22.
* `" John"` takes over from layer 23 and ends at $p=0.42$.
* Before layer ~18 the lens shows function words (`" of"`, `","`, `" and"`), the usual early-layer incoherence.
* `" John"` ranks: 42,265 (embedding) → 834 (L4) → 30 (L9) → 6 (L21) → 1 (L24 onward).

---

### 2026-11-26 — J-lens fit for Qwen3-0.6B: timings and a CPU/GPU cross-check

* **CPU (4 cores, fp32):** 360 s and 316 s for the first two prompts. The run died when the idle container was paused
  (before its first checkpoint).
* **Modal A10G (fp32, dim_batch 32):** 11–15 s per prompt.
* **Cross-check:** the per-prompt Jacobian norms $\max_L \lVert J_L\rVert/\sqrt d$ for the same first prompts were **identical**
Vert/\sqrt d$ for the same first prompts were **identical**
  on CPU and GPU (8.907, 8.926, …). That's evidence the fit is deterministic and hardware-independent.
* **Full fit:** 1,000 WikiText prompts, Anthropic's `jlens` at commit 581d398. Launched detached on Modal
  (app ap-duPL4moboS6ko65jXgBGx7). It was cancelled after 25 prompts when the local client was killed. It was relaunched
  as a spawned call on the deployed app `neuronlab-jlens` (fc-01M8CH55PVG1DF61M0QJT7QSEM), resuming at prompt 26.

---

### 2026-11-26 — Full Atlas scan of Qwen3-0.6B

* **Corpus:** Pile-10k minus Books3, BookCorpus2, StackExchange and OpenWebText2 left **7,070 documents, exactly the
  paper's count** (Appendix B.1). 1,548,037 positions were scanned, position 0 excluded. The largest domains are Pile-CC
  (548k), PubMed Abstracts (314k), GitHub (179k) and Wikipedia (157k).
* **Cost and time:** 576 s on one A10G. The first attempt stalled in the CPU threshold step because the Modal function
  had no CPU request; it ran normally once given 8 cores.
* **Verification:** 16 recorded top firings from 8 random neurons were recomputed locally, one document at a time on CPU.
  The max relative error was $3.5\times10^{-6}$, and every one had an open gate.

### 2026-11-26 — A readout that says "John" is not a John neuron (L21 n29)

* **Search:** 15 neurons have `" John"` in their ±w logit-lens top 12. The top hit is **L21 n29 (+)**, where `" John"` is
  readout token #1.
* **Firings:** its strongest + firings are code punctuation (`*>(`, `(!`, `[`) in GitHub and HackerNews text, with
  activations around 60. It fires (gate open, +) on **10.3% of all tokens**.
* **Ablation:** zeroing it in its top firing context changes the prediction very little (KL 0.039, top-1 unchanged).
  The largest changes are to tokens that were already very unlikely.
* **Conclusion:** the readout is a hypothesis, not a classification. This neuron is not shown to "add John" in any
  context. This is the paper's own caution, and why the Atlas puts firings, readouts and a causal test side by side.

---

### 2026-11-26 — J-lens fitted for Qwen3-0.6B (1,000 prompts) and a first readout

* **Fit:**
  * code: Anthropic's `jlens` at commit 581d398;
  * data: 1,000 WikiText-103 train prompts × 128 tokens;
  * hardware: fp32 on a Modal A10G;
  * time: 11,741 s (11.7 s/prompt).
* **Convergence:** the relative change of the running mean per added prompt was about 0.2% at the end
  (`max_d_mean` 1.7e-3 to 2.0e-3).
* **Checks:**
  * 27 source layers, each 1024×1024 and all finite;
  * $\lVert J_L - I\rVert/\lVert I\rVert$ falls from 4.45 (L0) to 2.43 (L13) to 0.48 (L26), so late layers transport
    the residual almost unchanged, as expected.
* **Gospel prompt, last position, J-lens readout** (compare the logit-lens entry above):

| Layer | J-lens top tokens | " John" rank |
|---|---|---|
| L6 | Apostle, ,”, apost | 213 |
| L12 | Apostle, apost, 耶稣, Jesus, Christianity | 332 |
| L18 | Jesus, Apostle, Muhammad | 48 |
| L21 | Jesus, 耶稣, Matthew, Apostle | 8 |
| L24 | Jesus, **John**, 耶稣, Paul | 2 |
| L26 | **John**, Paul, Peter, Matthew, Jesus | 1 |

The logit lens showed only function words (" of", ",", " and") before layer ~18. The J-lens surfaces the topic
(apostle, Jesus, Christianity) from layer 6–12 on. That is the advantage the J-lens paper reports, and why the
neuron-basis paper reads neurons with it.

* **Stored:** `data/jlens/qwen3-0.6b-wikitext-n1000/` (not in git; `modal volume get neuronlab-jlens
  qwen3-0.6b-wikitext-n1000/jacobian_lens.pt …` restores it).

---

### 2026-11-27 — J-lens readouts vs. firings, and J-share of L14 n2000

* **L14 n2000:**
  * the **logit lens** of +w is noise ("lice", "geries", "撬");
  * the **J-lens** of +w is coherent: **spells, magical, vampire, magic, mystical, supernatural, Witch**;
  * but its strongest + firings are code and science tokens ("translated", "license", "-trained", "methyl"), and it
    fires (gate open, +) on **28%** of all tokens;
  * its −w J-lens readout is annotation words (注明, 标注, Remarks, 名单).
* **J-share of +w = 0.059.** Against 256 random directions at L14 (p1 0.036, median 0.062, p99 0.093) that is the
  **37.9th percentile: middle**.
* **Interpretation:** a coherent readout alone doesn't establish what a neuron does. Its firings don't match it, and
  its J-share is ordinary for the layer. It needs a causal test.

### 2026-11-27 — Validating linear predictions (Gospel prompt, inject the J-lens direction of " John")

| Layer | context slope ∂z/∂ε | corpus J-lens slope | ratio | notes |
|---|---|---|---|---|
| 8 | 0.0434 | 0.378 | 8.7 | the context Jacobian matches small ε (ε=−0.02‖h‖: predicted −0.026, observed −0.027) |
| 10 | −0.0231 | 0.348 | −15.1 | **opposite sign**: locally, this direction slightly lowers " John" in this prompt |
| 20 | 0.0252 | 0.265 | 10.5 | strong nonlinearity beyond about 0.1‖h‖ |

* The context Jacobian is a correct local predictor; its tests check it against finite differences.
* The corpus J-lens overestimates same-position effects about 9–10×, consistent with its estimator **summing over all
  later target positions**. At L10 it predicts the wrong sign for this single context.
* So the corpus J-lens describes typical directions across contexts. It is not this prompt's Jacobian, and it should
  not be used to predict effect sizes.

---

### 2026-11-27 — Type 3 scanner on Qwen3-0.6B (layers 6–24): phrase halves, not two topics

* **Padding rows.** The first scan was dominated by the 267 embedding padding rows (beyond the tokenizer). They were
  then excluded everywhere (see guide chapter 12).
* **Formatting clusters.** The second scan was dominated by groups of whitespace and punctuation tokens. The scanner now
  requires ≥ 3 word-like tokens per group, leaving 53,106 neuron-signs scored.
* **What the top candidates look like.** Most of the highest-scoring "two-concept" readouts are **two halves of one phrase**:

| Neuron | Group A | Group B | Likely phrase |
|---|---|---|---|
| L24 n2084 (−) | control | Panel | control panel |
| L22 n1669 (+) | mean | sample | sample mean |
| L23 n1680 (+) | replacement | without | without replacement |
| L24 n2733 (−) | boundary | initial | initial/boundary (conditions) |
| L23 n1522 (−) | controller | view | view controller |
| L23 n951 (−) | execution | control | execution control |

  These are not Type 3 in the paper's sense: one concept spread over two tokens is not two unrelated concepts. The
  readout-split heuristic can't tell the difference, which is why the paper confirms candidates with causal checks.
* **A more plausible mixed candidate:** L19 n2780 (−), with months (September, June, April, August) vs. document
  sections (Contents, Introduction). It went to the four checks; see the next entry.

---

### 2026-11-27 — J-share census of all 86,016 Qwen3-0.6B neurons (our Figure 2)

**Setup:**
* our J-lens (1,000 WikiText prompts);
* nonnegative OMP with exact NNLS refits, ≤ 25 directions;
* dictionary = 151,669 tokenizer tokens (the 267 padding rows excluded);
* 2,048 random unit directions per layer (seeded);
* sign used = the sign with the larger open-gate activation in the Atlas (as in Appendix C.2);
* run on Modal (A10G + 16 CPUs).

**Check:** a one-layer smoke test matched the local implementation to 7e-9.

| | Qwen3-0.6B | Paper (Llama-8B, Qwen3-8B/14B, OLMo-32B) |
|---|---|---|
| high (> random p99) | **15.9%** | 19–29% |
| middle | **67.0%** | 56–81% |
| low (< random p1) | **17.1%** | 1–21% |
| median neuron ÷ median random | **0.71–1.20** (by layer) | 1.02–1.26 |

**By depth (share high / low; median ratio):**

| Layers | high | low | median ratio |
|---|---|---|---|
| L0–L8 | 4–9% | 19–29% | 0.71–0.82 |
| L9–L16 | 5–18% | 18–32% | 0.73–0.86 |
| L17–L19 | 15–22% | 15–17% | 0.90–0.95 |
| **L20–L24** | **27–40%** | **1–4%** | **1.11–1.20** |
| L25–L27 | 15–29% | 1–9% | 0.96–1.01 |

**Interpretation:**
* **The late layers (L20–24) match the paper's picture:** many high-J-share neurons, almost no low ones, and neurons
  more verbalizable than random directions.
* **The early and middle layers do not:** the median neuron is *less* verbalizable than a random direction, and a
  quarter are "low".
* **This is a disagreement with the paper's headline (median ratio 1.02–1.26) for this model.** Candidate explanations,
  none tested yet:
  1. small models write more non-verbal, structural directions early;
  2. our lens (1,000 WikiText prompts) differs from the reference fits;
  3. early-layer J-lens directions span a low-rank subspace (noted by the J-lens paper), so random directions and
     neurons are compared in a space the lens barely covers;
  4. the paper notes that low-J-share neurons tend to align with later attention queries (Appendix A.3), which we
     haven't measured.
* **Next test:** query alignment (A.3) for the low-J-share neurons.

---

### 2026-11-27 — Type 3 audit of L19 n2780 (−): months + document sections → **contradicted**

**Scanner candidate:** readout groups of months (September, June, April) and document sections (Contents, Introduction).
**Control words (ours):** weekdays for months; Conclusion/Abstract/References/Appendix for sections.

| Check | Months docs → section words | Section docs → month words |
|---|---|---|
| 1 (≥5 docs, margin ≥ 0.07) | 26/150, share 0.173 vs 0.105 → margin **0.068** ✗ | 30/150, 0.200 vs 0.105 ✓ |
| 2 (≥0.03 nats, z ≥ 3) | 0.633 nats, **z = 2.92** ✗ | 1.093 nats, **z = 5.22** ✓ |
| 3 (category controls) | ✓ (ratio 0.14) | ✓ (ratio 0.35, z 1.99) |
| 4 (≤ ½ word pieces) | **60% continuations** ✗: table, By, orm, -before, vers | 26% ✓ |

* **Paper sample sizes:** 150/40/200/20, 20 min CPU. The exploratory run (60/12/10) had called it
  *inconclusive*, with every check passing except one z = 2.78. **At full size, two more checks fail.**
* **Reading:** in document-section texts the neuron strongly supports month names (dates in front matter). In month
  texts its largest effect is on word pieces like "table" / "By". That looks like **one structural concept (document
  front matter: dates, contents, bylines)**, not two unrelated topics.
* **Consistent with the paper:** Type 3 is rare, and the scanner's best candidates mostly fail the checks.

### 2026-11-27 — Type 2 test of L14 n2000 (12 contexts per sign, 20 random directions)

* **+w words** (spells, magical, vampire, magic, mystical): own-context ablation effect **0.045 nats, z = 3.71 → supported**.
* **−w words** (注明, 标明, 标注, Remarks, 名单): **0.028 nats, z = 1.81 → inconclusive** (just under 0.03).
* **Cross-sign effects ≈ 0.**
* **Steering on neutral prompts:** setting a = +A raises the + words by 0.14 nats (− words +0.03); setting a = −A'
  lowers the + words by 0.14.
* **Verdict:** inconclusive overall. The magic concept is causally supported; the annotation concept isn't established.

---

### 2026-12-01 — Appendix C.2 for *moon*: direct neuron found, no indirect neuron → concept dropped by the paper's filter

* **Selection** (layers 3–22; 1,000 candidates = top-50 by |cos| at each of 20 layers):
  * **L22 n2617(+)** passes the paper's *direct* thresholds (J-lens rank 5, unembedding rank 2, sign and gate checks
    pass). It reads 火星 · Moon · lunar · Mars · moon.
  * **No indirect neuron** qualifies, even with relaxed ranks (20/20/30/500); only 2 candidates are kept in total.
  * The paper needs both kinds, so its filter drops *moon* in Qwen3-0.6B.
* **Sweep of the direct neuron** (relaxed run, 2 prompts, 3 random directions):

  | f | gain at its own layer (two prompts) |
  |---|---|
  | 0.1 | 2.96, 2.07 |
  | 0.25 | 5.85, 4.35 |
  | 1 | 10.8, 11.7 |

  * It beats random by more than 1 everywhere. ✓
  * It is above random at **100% of the layers before the last tenth**, including layers well *before* its own layer.
  * Mean gain at f = 0.25 = 7.45.
* **Reading:** the paper predicts that a *direct* neuron should mostly work from its own layer on. Here the direction
  also raises "moon" when injected 20 layers earlier, which is what the paper says of *indirect* neurons. In this small
  model, the distinction between direct and indirect neurons is not visible for this concept.

### 2026-12-01 — Appendix D: *One Hundred Years of Solitude → García* (Qwen3-0.6B)

**Setup.**
* Two phrasings; p(" García") = 0.979 / 0.975 (top-1 on both).
* 6 auto-generated made-up subjects; all have p < 0.05.

**Information flow (first phrasing).**
* *Residual copy into made-up prompts:* p stays ≈ 0.97 up to layer 9. It falls to 0.52 at L14 and below 0.1 from L16.
  So the subject positions stop carrying the answer around layers 11–16.
* *MLP patching at the subject positions:* replacing **L0–3** gives p → 0.03, and L4–7 gives p → 0.27. Later ranges
  have no effect there.
* *MLP patching at the answer position:* only **L20–23** (p → 0.37) and L24–27 (0.62) matter.
* *J-lens rank of " García" at the last position:* 34 at L0 → 2 by L17 → 1 from L22.
* This matches the paper's picture:
  1. early MLPs at the subject build a representation;
  2. it is moved to the last position by mid-depth;
  3. late MLPs at the last position write the answer.

**Attribution** (answer position, 2 phrasings).
* The top 15 neurons are in L18–27, most of them in L27.
* None of their J-lens readouts contains " García" in the top 20, so **0 neurons are flagged as answer writers**.
* Visible readouts include:
  * L27 n1438(+): Greek · Roman · Egyptian (nationality);
  * L18 n2926(−): cities · городе.

**Progressive removal** (resample ablation at the answer position; 3 matched random sets per k).

| k removed | 0 | 10 | 20 | 30 | **40** | 60 | 100 |
|---|---|---|---|---|---|---|---|
| p(García) | 0.977 | 0.835 | 0.436 | 0.151 | **0.042** | 0.009 | 0.001 |
| random sets | — | 0.978 | 0.977 | 0.977 | 0.978 | 0.977 | 0.980 |

At **k = 40**, " García" is no longer top-1 on either phrasing; the new top-1 tokens are " de" and " M".

**Verdict.**
* **Supported:** a few dozen neurons, out of 86,016, carry the fact, and matched random removals do nothing.
* **Not reproduced:** the "answer-writer" path. No top neuron reads out the answer through the J-lens. The answer seems to
  be written jointly by many neurons whose individual readouts are not the answer.
* Result file: `data/results/phase6_garcia_qwen3.json`.

### 2026-12-01 — Appendix D: *Eiffel Tower → Paris* (Qwen3-0.6B, run through the UI)

**Setup.** Two phrasings; p(" Paris") = 0.912 / 0.979.

**Information flow.**
* The subject positions carry the answer until about L6; it then falls steadily and reaches about 0 by L20.
* MLPs L0–3 at the subject positions are necessary (p → ≈ 0 when patched).
* At the answer position, only L20–23 matter (p → 0.21).
* The J-lens rank of " Paris" jumps to 1 at L20.

**Attribution** (answer position).
* Top neurons:
  * L23 n2252(−): French · 巴黎 · Claude
  * L21 n437(+): 法国 · French · 巴黎
  * L20 n551(−): Kazakhstan · Москов · İstanbul
* These are clearly about the answer: France, and Paris in Chinese. But the exact token " Paris" is not in any top-20 readout,
  so there are 0 automatic "answer writers". The exact-token criterion is stricter than the paper's reading by eye.

**Progressive removal** (resample ablation at the answer position).

| k removed | 0 | 5 | 10 | 20 | 40 | 60 |
|---|---|---|---|---|---|---|
| p(Paris) | 0.945 | 0.605 | 0.553 | 0.481 | 0.275 | 0.227 |
| random sets | — | 0.945 | 0.946 | 0.946 | 0.947 | 0.945 |

**Verdict.**
* **Supported in part:** the attributed neurons, unlike random ones, carry most of the probability.
* **Paris is still top-1 after 60 removals.** This fact is spread over more neurons than García. A larger k is needed.
* Results: `data/results/phase6_eiffel_*.json`.

### 2026-12-01 — Appendix C.1: MLP shrink (Qwen3-0.6B, 120 Pile-10k docs, 26,842 tokens)

* **Strongly shrunk directions** (σ(I+M) < 0.1) in the middle layers, 15–85% depth (L5–L23):
  * **35 in total, median 1 per layer, max 7 (L18).**
  * L21–L25 have none; L23 has min σ = 0.44.
* **Paper (Llama-3.1-8B):** 84 in total, median 0–1, max 10.
* **Readouts:** the J-lens readouts of the shrunk directions are mostly code fragments, rare scripts and whitespace, not
  concept words.
* **Verdict: consistent with the paper.**
  * Each middle-layer MLP cancels only a handful of the 1,024 residual directions.
  * The cancelled ones are not concept directions.
  * So a concept written early mostly survives to later layers.

### 2026-12-01 — Appendix C.3: facets of *France* (vs Germany, Italy, Spain, Japan, Brazil; 16 templates)

* **Geometry:** the mean |cos| between the 28 selected neurons (one per layer) is **0.041**, against **0.026 ± 0.001** for
  random same-layer neurons, about 15 sd above random.
  * Paper: 0.019–0.043 vs 0.011–0.013.
  * **Consistent.**
* **Causal graph:** 9 edges have z > 8. The strongest form a chain of neurons that all read *France / French / 巴黎*:
  * L7 n1636(−) → L9 n243(−): z = 24
  * L9 n243(−) → L21 n437(+): **z = 141**
  * L17 n398(−) → L21 n437(+): z = 72
  * L7 n1636(−) → L21 n437(+): z = 17
* **Cross-check with Phase 6:** L21 n437 and L23 n2252 (French · 巴黎) are also among the top neurons attributed for
  *Eiffel Tower → Paris*. Two independent methods, contrast-selection here and gradient attribution there, find the
  same neurons.
* **Facets:** other selected neurons read Germany/German (L4), America (L3), Spain/Portugal (L0). These look like
  contrast-concept neurons, which is expected from "largest |difference|" selection. Several late ones read code or
  whitespace.
* **Own- vs other-facet gain:** not computed yet. It needs facet labels, which you can add in the UI.
* Results: `data/results/phase5_*.json`.
