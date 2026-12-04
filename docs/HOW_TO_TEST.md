# How to test every feature — a hands-on walkthrough

This guide walks through every page of NeuronLab in order. Every action is written as four parts:

* **Do:** exactly what to click or type.
* **What it does:** what the app computes when you do it.
* **Watch:** which numbers or pictures change, with the values we measured on Qwen3-0.6B where we have them.
* **Why:** the reason those numbers move the way they do.

Values marked *(measured)* come from our own runs and should reproduce exactly on Qwen3-0.6B in float32. If you see
different numbers, check for a WEIGHTS MODIFIED banner and that Qwen3-0.6B is loaded. The maths is in the
[guide](guide/README.md); this page is about using the app and reading what it shows.

---

## 0. Getting started

### Hosted (nothing to install)
1. Open the hosted link with your access key: `https://shriyae3--neuronlab.us-east.modal.run/?key=<your key>`.
   The key is saved in your browser after the first visit.
2. **The first request after about 15 idle minutes takes 1–3 minutes**, while the container starts and loads the model.
   The green dot next to the backend URL in the top bar turns on when the backend is ready.
3. An *access key* banner means the key is missing or wrong. Re-open the link with `?key=…`.

### Local
```bash
cd backend && NEURONLAB_PRELOAD=Qwen/Qwen3-0.6B uvicorn main:app --port 8000
```
```bash
cd frontend && npm run dev
```
Then open http://localhost:3000.

### Things common to every page
* **Model panel (left):** shows the loaded model. Load `Qwen/Qwen2.5-0.5B` to cross-check a result on a second model.
* **Hover** a neuron ID such as `L21 n437` to see its Atlas card. **Click** it to make it the "current neuron" that
  other pages use.
* **learning / research** (top right): learning mode shows the blue-bordered explanation boxes; research mode hides
  them.
* **Colour key:** every page that uses colour has a *Colour key* box at the bottom of its middle column (on the
  Atlas, at the bottom of the page).
* **Long experiments** run as background jobs with a progress bar and **cancel**. They share one model, so they run
  one after another.
* **WEIGHTS MODIFIED banner:** if you edited weights in the Weight Editor, every page computes on the edited model
  until you revert.

### Two ideas used everywhere
* **A neuron's job in one line.** At each token a neuron computes an activation **a**, then adds **a × w** to the
  residual stream. **w** is the neuron's fixed output vector.
  * When a is positive, it pushes the stream in direction +w; when a is negative, in direction −w.
  * Bigger |a| means a bigger push.
  * Most "what does this neuron do" questions come down to two things: which tokens +w and −w promote, and when a is
    large.
* **Every edit is a second, real forward pass.** When you zero or scale a neuron, the app runs the model again with
  that one number changed and shows *both* runs. Nothing is estimated, and the model's weights are not touched (except
  in the Weight Editor).

---

## 1. Neuron Atlas (`/atlas`) — browse every neuron

1. **Do:** open `/atlas/qwen3-0.6b`.
   * **What it does:** shows the layer strip, summarising all 28 × 3,072 = 86,016 neurons from a scan of Pile-10k text.
   * **Watch:** each block is a layer and each dot a neuron. Darker dots fire more often (see the colour key).
   * **Why:** firing rates differ by orders of magnitude, so the scale is logarithmic. A few neurons fire on almost
     every token; most fire rarely.
2. **Do:** click layer **21**, then sort by **strongest +**.
   * **What it does:** lists the layer's neurons, ranked by their largest positive activation on the corpus.
   * **Watch:** the *writes +w* (orange) and *writes −w* (blue) columns. They show the tokens each neuron promotes on
     each side.
3. **Do:** type `L21 n437` in the search box and press Enter.
   * **What it does:** opens the neuron's page.
   * **Watch:**
     * J-lens readout *法国 · French · 巴黎* (France / French / Paris);
     * the top firing contexts, with the strongest token highlighted;
     * the J-share and its class.
   * **Why:** the readout is what +w "says" once later layers have processed it. The firing contexts show *when* a is
     large. If the two agree (France-related text makes it fire, and it writes France), the neuron is interpretable.
4. **Do:** search the word `France`.
   * **What it does:** finds neurons whose readouts contain that word.
5. **Do:** press **ablate on + firing 1**.
   * **What it does:** takes that real firing context and reruns the model with this neuron's activation set to 0 at
     the firing token.
   * **Watch:** how much the next-token probabilities change.
   * **Why:** if the neuron matters there, removing it should lower the tokens it writes. One context is only an
     anecdote; the Polysemanticity Lab runs the controlled version.
6. **Keyboard:** `/` search, `r` random neuron, `j`/`k` next/previous neuron. **edit weights…** sends the neuron to the
   Weight Editor.

---

## 2. Model Explorer (`/explorer`) — one forward pass, end to end

> Every box, chart and number on this page, including the heat map, is explained in [EXPLORER_EXPLAINED.md](EXPLORER_EXPLAINED.md).

1. **Do:** prompt `The Eiffel Tower is located in the city of`, then **run forward pass**.
   * **What it does:** one normal forward pass, recording every layer.
   * **Watch:** the top prediction is ` Paris` with p = 0.912 *(measured)*; next come ` New` 0.005 and ` the` 0.005.
   * **Why:** the model knows this fact well. p ≈ 0.9 means it is confident.
2. **Do:** click tokens in the token strip.
   * **What it does:** selects which position to inspect.
   * **Watch:** the "Next-token prediction" panel changes. At an earlier token it shows what the model would predict
     *there*.
3. **Do:** switch metrics in the **Layer × token** heat map: ‖MLP out‖, ‖attn out‖, ‖resid_post‖, gate-open fraction or
   max |activation|.
   * **Watch:** where each quantity is large. The gate-open fraction is the share of the layer's 3,072 neurons whose gate
     is open at that token.
   * **Why:** the residual norm grows with depth, because each layer adds to it. A few tokens, often the first one,
     have very large norms: that is the "attention sink".
4. **Do:** click a block in the architecture graph, e.g. **Block 23**.
   * **What it does:** selects that layer. The block is outlined and marked "▶ (selected)", and the page scrolls to
     **Block 23 internals**, just below the graph. No new forward pass is needed: the numbers were all computed in step 1,
     so the prediction on the right correctly stays the same.
   * **Watch:**
     * the chips "Neurons in this block with the largest |activation|"; for Block 23 the first is **n2252 −47.97**, the
       neuron used in the Microscope example. Click it to open it in the Microscope;
     * tick **capture attention pattern** to see where the last token looks.
   * **Watch:** which earlier tokens the last token looks at. Each row of the attention map sums to 1.
5. **Sanity check:** run the same prompt twice. Every number must be identical, because the runs are deterministic.

---

## 3. Neuron Microscope (`/microscope`) — one neuron in detail

> Every button, chart and number on this page is explained in [MICROSCOPE_EXPLAINED.md](MICROSCOPE_EXPLAINED.md).

Setup:
* prompt `The Eiffel Tower is located in the city of`;
* layer **23**, neuron **2252**;
* select the **last token** (" of"), where the model predicts the next word.

### Reading the computation
**Watch "Computation at token…"** *(measured)*:

| Quantity | Value | What it means |
|---|---|---|
| gate g·x | 7.52 | Positive, so the gate is **open**: the neuron is "on" here. |
| SiLU(g) | 7.51 | SiLU of a large positive number is almost the number itself. |
| up u·x | −6.39 | Sets the sign and size of the output. |
| activation a = SiLU(g)·u | **−47.97** | Large and negative, so this token adds **−w**. It is near this neuron's largest-ever |a| in the prompt (50.5). |

**Why it matters:** this neuron's **−w** reads as *French · 巴黎 (Paris) · Claude* in the J-lens. A big negative
activation here therefore pushes the model toward Paris-related tokens.

**MLP reconstruction check:** max relative error 2.6e-7 *(measured)*.
* **Why:** adding up a × w over all 3,072 neurons reproduces the MLP's real output to rounding error.
* This proves the app reads the right numbers from the model. If it were above 1e-4, something would be broken.

### The four buttons under "Intervene on this neuron"
Keep the scope on **this token only**, so only the last position is edited. For each button, compare the
**Baseline vs. modified** panel (two real forward passes) with the residual-change chart.

| Button | Activation becomes | Change in this neuron's output | p(" Paris") *(measured)* | KL | What else moves |
|---|---|---|---|---|---|
| (baseline) | −47.97 | — | 0.912 | — | — |
| **zero** | 0 | removes the −w push | **0.875** | 0.021 | ` Chicago` 0.005 → 0.017 |
| **scale ×3** | −143.9 | adds 2 × the push again | **0.913** | 0.029 | ` Lyon` and ` Mont` up a little; ` Chicago` and ` New` down |
| **reverse sign** | +47.97 | push now goes the *other* way (+w) | **0.765** | 0.130 | ` Chicago` 0.052, ` London` 0.017, ` Berlin` up |
| **restore** | −47.97 | none | 0.912 | 0 | everything back to baseline |

**Zero.** The neuron no longer pushes toward Paris, so Paris loses about 4 points and other cities gain.
* **Why only 4 points?** One neuron out of 86,016 is only one path. Others (for example L21 n437, which also reads
  France/Paris) still carry the fact. This redundancy is exactly what the Recall Lab measures.

**Scale ×3.** You might expect Paris to rise a lot. It barely moves (0.912 → 0.913).
* **Why:** p is already 0.91. Probabilities come from a softmax, which saturates: pushing an already-winning token
  further gains little.
* The later layers also partly renormalise the residual stream, through RMSNorm.
* The extra push does still show up: in the residual chart (twice the bar of *zero*) and in small shifts among the
  *other* French cities (Lyon and Mont up; Chicago and New down).

**Reverse sign.** This hurts Paris the most (0.912 → 0.765), even though the activation changes by *the same amount*
as with scale ×3 (Δa = ±2 × 47.97).
* **Why:** the push now points *away* from Paris and toward −(−w) = +w.
* Removing confidence from a saturated winner is much easier than adding to it. This asymmetry is a property of the
  softmax, not of the neuron.

**Restore** shows that the baseline is unchanged: edits never persist outside the Weight Editor.

### The residual-change chart (by layer)
It plots ‖Δh‖ / ‖h‖: how far the residual stream at that token moved, relative to its size. *(measured, zero)*:

| Layer | 22 | 23 | 24 | 25 | 26 | 27 |
|---|---|---|---|---|---|---|
| ‖Δh‖ / ‖h‖ | 0 | 0.15 | 0.13 | 0.12 | 0.11 | 0.14 |

* **Layer 22 is exactly 0.** Layers before the edited one cannot be affected, because the model is causal in depth.
* **The change appears at layer 23 and persists** through the later layers, which neither erase it nor blow it up.
  This is Finding 2 of the paper (later MLPs rarely cancel earlier writes); the MLP-shrink tab tests it directly.
* With **scale ×3** or **reverse sign**, the bars are about twice as tall (0.30 at L23), because Δa is twice as large.

### Layer check (expand under the comparison)
It says "L23 activations changed: 1 at positions [10]".
* The expected change in this neuron's output there is |Δa| · ‖w‖ = 51.07, and the observed change is 51.07.
  Every other position changed by about 1e-5 (rounding).
* **Why it matters:** this proves the edit touched *only* this neuron at *only* this token.

### Contrast and scope
* **A weak neuron:** at the same token, L23 n5 has a = −3.6. Zeroing it gives KL = 0.00002 and p(Paris) 0.9127.
  * **Why:** a small activation means a small push. Use this to check that a large effect isn't something every
    neuron would produce.
* **All positions:** switching the scope to **all positions** and pressing *zero* gives p(Paris) 0.834 and KL 0.051
  *(measured)*. That is more than for the last token alone.
  * **Why:** the neuron also writes at earlier tokens, and attention carries some of that forward to the last
    position.

### The "Layer 23 — all neurons × tokens" grid
* **Watch:** each cell's colour is one neuron's activation at one token (orange +, blue −, faded = gate closed).
  "top max|a|" jumps to the neurons with the largest |a| in this prompt.
* **Why:** most cells are pale. Only a handful of neurons are strongly active at any token; that sparsity is what
  makes individual neurons worth studying.

---

## 4. Vocabulary Lenses (`/lenses`) — what does a vector "say"?

Pick a mode in the **Lens** box.

1. **neuron output vector** — L23 n2252, target ` Paris`.
   * **What it does:** multiplies ±w by the unembedding, i.e. asks which tokens this push would raise *if it went
     straight to the output*.
   * **Watch:** the +w table (orange) and the −w table (blue). Switch the ranking between *score* and *cosine*.
   * **Why:** score is the actual logit change per unit of activation. Cosine ignores the token's own vector length,
     so it favours rarer tokens. Both are shown because they can disagree.
2. **residual stream state** — the Eiffel prompt, target ` Paris`.
   * **What it does:** applies the same readout to the whole residual stream after each layer (the logit lens).
   * **Watch** *(measured)*:
     * ` Paris` is invisible (rank in the thousands) through the first ~20 layers;
     * it reaches rank 3 (p 0.08) around layer 21;
     * it is top-1 with p > 0.9 from about layer 24.
   * **Why:** the model only turns "France / this tower" into the word "Paris" in its last few layers, which matches
     the Recall Lab's finding that MLPs 20–27 at the last token write the answer.
   * **Sanity check:** the page reports that the lens at the last layer matches the model's real output (error 2e-6).
3. **find neurons that promote a token** — ` Paris`, sign +.
   * **What it does:** ranks every neuron by how much its w directly raises ` Paris`.
   * **Watch:** hover the top results.
   * **Why:** this is "who *could* write Paris"; the Recall Lab measures who *does* in a given prompt.
4. **neuron: J-lens readout + J-share** — L21 n437.
   * **What it does:**
     * the J-lens readout: what w says *after* later layers transform it, not just at the output;
     * the J-share: how much of w is explained by vocabulary directions, compared with random directions.
   * **Watch:** the histogram (grey = random directions, red line = this neuron) and its class (green high, amber
     middle, red low).
   * **Why:** a red line far to the right of the grey bars means the neuron's output is unusually "word-like".
   * **Random directions:** use 256 for a quick run, or 2,048 to match the paper (≈2 min).
5. **residual: J-lens across depth** — the Eiffel prompt.
   * **Watch:** compare with step 2. With the J-lens, the answer usually becomes readable *earlier* than with the
     logit lens.
   * **Why:** the J-lens accounts for what later layers will do to the current state.
6. **validate linear predictions** — the default form.
   * **What it does:** adds a small push ε of a direction, runs the model for real at about 20 sizes, and compares with
     two linear predictions.
   * **Watch:** at small ε the observed line and the *context Jacobian* line should overlap. At large ε they separate.
   * **Why:** any smooth function is linear up close. Where they separate is where the linear readout stops being
     trustworthy. The corpus J-lens line is an average over many prompts, so it can be off for one particular prompt.
7. **J-share census** — **load J-share census**.
   * **Watch:** all 86,016 neurons: 15.9% high / 67.0% middle / 17.1% low. The paper's ranges are shown beside them.
   * **Why:** this tests the paper's Figure 2 on our model. Late layers match the paper; early and middle layers have
     more low-J-share neurons than the paper reports.

---

## 5. Polysemanticity Lab (`/polysemanticity`) — does one neuron do two jobs?

Every tab ends with a verdict: green **supported**, red **contradicted**, amber **inconclusive**. The core move
everywhere is: *remove the neuron's push, measure the effect, and compare it with removing random pushes of the same
size.*

### Type 1 — one concept, many unrelated contexts
1. **Do:** keep the three "John" contexts (Gospel, Elton, Beatles) and press **scan all neurons**.
   * **What it does:** finds neurons that directly push ` John` in *all three* contexts.
   * **Why:** a neuron that does this across unrelated topics is a candidate "John neuron".
2. **Do:** click a candidate, choose its sign, then **run experiment**.
   * **What it does:** for each context, ablates the neuron at the prediction token and measures the drop in
     log p(" John"). It then repeats with 20 random directions of the same size.
   * **Watch:** per context, the neuron's drop compared with the control histogram, and its z-score.
   * **Why:** a drop only means something if it is far outside what random pushes do (roughly z ≥ 3).
   * Our run was *inconclusive*: some contexts passed and some didn't.

### Type 2 — two signs, two concepts
**Do:** set layer **14**, neuron **2000**, then **run Type 2 test**.
* **What it does:** tests the + side on contexts where it fires positively (magic words) and the − side on contexts
  where it fires negatively (annotation words). Each side is compared with random directions. The test also steers
  neutral prompts.
* **Watch:**
  * the + side is *supported* (z ≈ 3.7);
  * the − side is *inconclusive* (z ≈ 1.8);
  * cross-effects ≈ 0.
* **Why:** a real Type 2 neuron needs *both* sides to matter, each only for its own words. Here only one side clears
  the bar.

### Type 3 — one sign, two concepts (the four Appendix B checks)
**Do:** set L **19**, n **2780**, sign **−**. Use two topics (months; document sections), then run. Tick **paper
sample sizes** for the full version (~20–30 min on CPU).

The four checks:
1. The neuron fires strongly on both topics' documents, beyond a reference rate.
2. Ablating it in topic-A documents hurts topic-B words, more than random directions do (z ≥ 3).
3. The effect is specific: same-category control words are hurt less.
4. The affected words are whole words, not word pieces. Amber-bordered chips are pieces.

* **Watch:** at paper sizes, checks 1, 2 and 4 fail on the months side → *contradicted*.
* **Why:** the "two concepts" were really one structure: document front matter, which contains dates and section
  titles.

### Scanner
**Do:** choose a layer range (e.g. 20–22) and press **scan**.
* **What it does:** a fast heuristic search for neurons whose readout has two unrelated word groups.
* **Why:** candidates are *leads only*. The best ones often turn out to be two halves of a phrase ("control" +
  "panel"), so confirm them in the Type 3 tab.

---

## 6. Weight Editor (`/weights`) — change the model until you revert

1. **Do:** kind **prune**, layer 23, neuron 2252 → **apply edit**.
   * **What it does:** sets that neuron's gate row, up row and output vector to zero *in the model's weights*.
   * **Watch:** the red **WEIGHTS MODIFIED** banner appears on every page.
   * **Why:** unlike the Microscope, this changes the model itself, so every page and experiment now uses the pruned
     model.
2. **Do:** under **Compare edited vs. original**, add `The Eiffel Tower is located in the city of`, target ` Paris`,
   and press **compare**.
   * **Watch:** p(" Paris") 0.912 → **0.834**.
   * **Why:** a pruned neuron outputs 0 at *every* token, so this must equal the Microscope's *zero at all positions*
     result (0.834, KL 0.051). It does, because the two use independent code paths. That agreement is the editor's
     correctness check.
3. **Do:** set the number of held-out WikiText texts (e.g. 10) and compare.
   * **What it does:** measures the average next-token loss (NLL) on ordinary text, before and after.
   * **Watch:** Δ mean NLL (red = worse, green = better).
   * **Why:** removing one neuron should barely change general ability (|Δ| ≪ 0.01 nats). A large rise means the edit
     broke something broader than its target.
4. **Do:** try the other kinds:
   * *scale output w ×3* — like Microscope scale ×3, but permanent and at every token;
   * *scale input g/u* — changes *when* the neuron fires rather than what it writes;
   * *add a direction* to w (e.g. token ` Rome`) — makes the neuron also push Rome whenever it fires;
   * *replace w* with another neuron's w — the neuron keeps its trigger but writes something else.

   **Watch** the compare panel after each one. Ask: did the target move the way the edit predicts, and did held-out NLL
   stay flat?
5. **Do:** **revert** one edit or **revert all**.
   * **Watch:** the banner disappears, and comparing again gives exactly the original numbers.
   * **Why:** edits store the original weights and restore them bit for bit. Optionally **save copy to
     data/edited_models/** before reverting.

---

## 7. Cross-Layer Steering (`/steering`) — Appendix C

### Tab: Cross-layer injection (C.2)
1. **Do:** word `moon`, keep the prompts, tick **relaxed rank thresholds**, then **select and sweep** (~5–10 min on
   CPU).
   * **What it does, part 1 (select):** looks for a *direct* neuron (it writes "moon" at its own layer) and an
     *indirect* one (it reads as "moon" only after later layers transform it).
   * **What it does, part 2 (sweep):** adds each neuron's output direction to the residual stream after every layer,
     at three strengths, and measures the " moon" logit minus the average over random directions of the same size.
     That difference is the **gain**.
   * **Watch:**
     * direct neuron **L22 n2617+**, which reads Moon · lunar · Mars;
     * its curve sits above the grey random band at almost every layer;
     * gain at its own layer *(measured)*: 2.1–3.0 (f 0.1), 4.3–5.9 (f 0.25), 10.8–11.7 (f 1).
   * **Why:**
     * Gain rises with f, because a bigger push gives a bigger logit change.
     * Above the band means "more than any random push of this size".
     * The paper expects a *direct* neuron to work only from its own layer on. Here it also works from much earlier
       layers. This disagreement is recorded in the lab notebook.
   * **Why relaxed:** with the paper's strict ranks, no *indirect* neuron for moon exists in this small model.
2. **Do:** change **f** in the chart header.
   * **Watch:** the curves scale up or down, and the grey band widens with f.
   * **Why:** random pushes also do more when they are bigger.
3. **Do:** click a point (e.g. layer 10).
   * **What it does:** reruns the injection at that layer and shows the real top-k predictions before and after.
   * **Watch** *(measured)*: p(" moon") goes 1.2e-4 → 1.2e-3 and its rank 755 → 50. Moon-related tokens appear in the
     injected list.
   * **Why:** the chart is an average of logits; this shows what the model would actually say.
4. **Optional:** tick **also sweep the current neuron**.
   * **Sanity check:** an unrelated neuron's curve should stay inside the grey band.

### Tab: MLP shrink (C.1)
**Do:** 120 documents → **run** (~5 min).
* **What it does:** averages each layer's MLP behaviour over real text into one linear map, then finds the directions
  that map almost erases (σ < 0.1).
* **Watch** *(measured)*:
  * blue bars: 35 erased directions over the middle layers, median 1, max 7 at L18;
  * none at L21–25;
  * click a bar to see what the erased directions read as (mostly code fragments and whitespace).
* **Why:** if MLPs erased concept directions, an early neuron's message would never reach later layers. Few erased
  directions, and junk ones at that, support the paper's claim that what neurons write is preserved.

### Tab: Concept facets (C.3)
**Do:** target `France`, contrasts `Germany, Italy, Spain, Japan, Brazil` → **run** (~15–20 min).
* **What it does:**
  * picks, in each layer, the neuron that best separates France from the contrasts;
  * checks whether their output directions are related;
  * injects each one and measures every later selected neuron.
* **Watch** *(measured)*:
  * mean |cos| 0.041 vs random 0.026;
  * 9 arrows, the strongest **L9 n243 → L21 n437** (z ≈ 141);
  * both neurons read France / French.
* **Why:**
  * The higher cosine means the neurons share a "France" direction.
  * An arrow means injecting one *causes* the other to change, far beyond random pushes (z > 8). The graph contains
    no arrows based on similarity alone.

**Do:** type a **facet label** next to each neuron, then read the **own- vs other-facet gain** box.
* **Why:** it tests whether neurons you labelled the same raise each other's words more than they raise other
  facets'. The paper reports 1.5–2.7× more.

---

## 8. Factual Recall Lab (`/recall`) — Appendix D

Pick the preset *One Hundred Years of Solitude → García* and press the steps **in order**.

**1 · baseline + made-up subjects**
* **What it does:** runs each phrasing, then invents fake titles with the same token layout (e.g. *"Rudd Immun Joey of
  Gilluet"*).
* **Watch:** p(" García") ≈ 0.98, rank 1 (green), and six made-up titles that each give p < 0.05.
* **Why:** the fakes are the "model doesn't know this" reference. Everything later is real − fake.

**2 · information flow**
* **What it does:** swaps pieces of computation between the real prompt and the fake prompts.
* **Watch:**
  * the copy curve stays high until about L10, then falls by L16;
  * replacing MLPs 0–3 at the title kills the answer;
  * replacing MLPs 20–27 at the last token hurts it;
  * the J-lens rank of García reaches 1 by L22.
* **Why:**
  * The answer leaves the title's tokens by mid-depth (attention moves it to the end).
  * Early MLPs build the title's representation.
  * Late MLPs write the name.

**3 · attribute neurons (~3 min)**
* **What it does:** scores every neuron by (real activation − fake activation) × how much that activation affects
  García-vs-Márquez.
* **Watch:** the top neurons are in L18–27. None show green "answer writer" readouts.
* **Why:** the score estimates how much the answer would drop if that neuron behaved as if the model didn't know the
  fact.

**4 · progressive removal**
* **What it does:** gives the top-k neurons their "fake-title" activations, for k = 1, 2, 3, 5, … The same is done with
  random neurons from the same layers.
* **Watch** *(measured)*:
  * k = 10 → p 0.835;
  * k = 20 → 0.436;
  * k = 40 → 0.042, and García is no longer top-1 (pink markers);
  * the random line stays at 0.977.
* **Why:** a few dozen of 86,016 neurons carry the fact, and the flat random line shows it isn't "any 40 neurons
  would do".

**5 · restore groups**
* **What it does:** with all neurons up to k removed, puts back one group you named (in the group column) and measures
  how much of the answer returns.
* **Why:** the paper finds several parallel paths, each restoring much of the answer.

Compare with *Eiffel Tower → Paris*: 60 removals lower p from 0.945 to 0.227, but Paris stays top-1. That fact is
spread over more neurons.

**Your own fact:**
* Write 2+ phrasings that each contain the subject and end right before the answer, then set the subject, answer and a
  wrong answer.
* If step 1 can't make fake subjects, type some yourself, one per line, with the same token count as the subject.

---

## 9. Not built yet

**Custom Experiments** and **Experiment History** (Phase 7) are placeholders.

---

## 10. Automated tests (for code changes)

```bash
cd backend && pytest -q
```
* **Expected:** 154 passed. The real-model tests are skipped if Qwen3-0.6B isn't downloaded.
* **Cross-check model:** run `NEURONLAB_TEST_MODEL=Qwen/Qwen2.5-0.5B pytest tests/test_real_model.py`.
* **What each test proves:** [guide chapter 7](guide/07-testing.md) and [TEST_RESULTS.md](TEST_RESULTS.md).

## If something looks wrong

| Symptom | Likely cause |
|---|---|
| Everything spins for 1–3 min | Hosted container is cold-starting |
| "access key" banner / 401 | Open the link with `?key=…` again |
| Numbers differ from this guide | Look for a WEIGHTS MODIFIED banner; check Qwen3-0.6B is loaded and dtype is float32 |
| A job seems stuck | Jobs share the model and run one at a time; it is waiting for the previous one (cancel that if needed) |
| "cannot reach backend" | The backend is starting (wait 1–3 min), or a request crashed. Since 2026-12-04, crashes show their real error message instead; report that message. |
| Weight edits disappeared | Edits live in the server's memory. The hosted server shuts down after ~15 idle minutes and restarts on every redeploy, so re-apply them (or export a copy first). |
| "no qualifying neurons" (steering) | Tick relaxed thresholds, or add the current neuron to the sweep |
