# How to test every feature — a hands-on walkthrough

This guide walks through every page of NeuronLab, in order. For each feature it gives:

* **Try:** exact inputs.
* **Expect:** what you should see. Numbers are from our own runs on Qwen3-0.6B.
* **Sanity check:** how to tell the feature works and isn't just showing something plausible.

The maths behind each page is in the [guide](guide/README.md). This page is only about *using* it.

---

## 0. Getting started

### Hosted (nothing to install)
1. Open the hosted link with your access key: `https://shriyae3--neuronlab.us-east.modal.run/?key=<your key>`.
   The key is saved in your browser after the first visit.
2. **The first request after about 15 idle minutes takes 1–3 minutes.** The GPU-less container has to start and load
   the model. The green dot next to the backend URL (top bar) turns on when the backend is ready.
3. If the page shows an *access key* banner, the key is missing or wrong. Re-open the link with `?key=…`.

### Local
```bash
cd backend && NEURONLAB_PRELOAD=Qwen/Qwen3-0.6B uvicorn main:app --port 8000
```
```bash
cd frontend && npm run dev
```
Then open http://localhost:3000.

### Things common to every page
* **Model panel (left):** shows the loaded model. You can load `Qwen/Qwen2.5-0.5B` to cross-check any result on a second
  model.
* **Hover** over any neuron ID (`L21 n437`) to see its Atlas card: readouts, firing contexts and J-share.
  **Click** it to make it the "current neuron" that other pages use.
* **learning / research** (top right): learning mode shows the blue explanation boxes; research mode hides them.
* **Long experiments** run as background jobs. They show a progress bar with **cancel**, and you can leave the page
  section and come back.
* **Colour key:** every page that uses colour has a *Colour key* box at the bottom of its middle column (on the
  Atlas, at the bottom of the page). It explains each colour, line style and symbol on that page.
* **WEIGHTS MODIFIED banner:** if you edited weights in the Weight Editor, every page is computing on the edited model
  until you revert.

---

## 1. Neuron Atlas (`/atlas`) — browse every neuron

**Try**
1. Open `/atlas/qwen3-0.6b`. You'll see the layer strip: each bar is one layer, coloured by its statistics.
2. Click layer **21**. Sort by **strongest +**.
3. Click neuron **437**, or type `L21 n437` in the search box and press Enter.
4. Search a word: `France`. You get the neurons whose readouts contain it.
5. Keyboard: `/` focuses search, `r` jumps to a random neuron, `j`/`k` go to the next/previous neuron.

**Expect on L21 n437**
* J-lens readout: *法国 · French · 巴黎* (France / French / Paris).
* Its top firing contexts from Pile-10k, with the firing token highlighted.
* A J-share value and its class (high / middle / low).

**Sanity check**
* Press **ablate on + firing 1**. The probability of the next token in that context should change.
  A neuron that strongly fires there should matter there.
* **edit weights…** / **prune (weight edit)** sends the neuron to the Weight Editor (section 6).

---

## 2. Model Explorer (`/explorer`) — one forward pass, end to end

**Try**
1. Prompt: `The Eiffel Tower is located in the city of` → **run forward pass**.
2. Click a token in the token strip to select a position.
3. Click a block in the architecture graph to open that layer's internals (attention, MLP, residual norms).

**Expect**
* Top prediction ` Paris` with p ≈ 0.91.
* A layer × token grid of activity.
* Provenance at the bottom: model revision, dtype, token IDs.

**Sanity check**
* Run the same prompt twice. The numbers must be identical (runs are deterministic).
* Load Qwen2.5-0.5B and run it again. Different numbers are expected; it's a different model.

---

## 3. Neuron Microscope (`/microscope`) — one neuron in detail

**Try**
1. Prompt: `The Eiffel Tower is located in the city of`; layer **23**; neuron **2252**.
2. Pick the last token position.
3. Look at **Computation at token…**. It shows the gate g·x, up u·x, SiLU(g)·u = activation a, and the contribution a·w.
4. Under **Intervene on this neuron**, press **zero**, then **scale ×** (try 3), then **reverse sign**, then **restore**.

**Expect**
* **MLP reconstruction check:** max relative error ~1e-7. The sum of every neuron's a·w equals the MLP output, which
  proves the hooks read the right thing.
* **Baseline vs. modified:** two separate forward passes, with the change in top-k probabilities.
* The per-layer chart shows how the edit's effect on the residual stream grows through later layers.

**Sanity check**
* Zeroing a neuron that is barely active (|a| ≈ 0) should change almost nothing (KL ≈ 0).
* Zeroing one that is strongly active should change more.

---

## 4. Vocabulary Lenses (`/lenses`) — what does a vector "say"?

Pick a mode in the **Lens** box.

| Mode | Try | Expect / check |
|---|---|---|
| neuron output vector | L21 n437, target ` French` | Tokens that +w most promotes (score = direct logit effect, or cosine). Flip to −w to see what it suppresses. |
| residual stream state | `The Eiffel Tower is located in the city of`, target ` Paris` | p(Paris) by layer. **Check:** the last layer must match the model's real prediction; the page reports the error, about 1e-5. |
| find neurons that promote a token | ` Paris`, sign + | Ranked neurons; hover them to see their Atlas cards. |
| neuron: J-lens readout + J-share | L21 n437 | J-lens readout, and the J-share with its random baseline. Use 256 random directions for a quick run, 2,048 to match the paper (≈2 min). |
| residual: J-lens across depth | same Eiffel prompt | The answer becomes readable earlier with the J-lens than with the logit lens. |
| validate linear predictions | the default form | Linear prediction vs. a real intervention for ~20 sizes. For small ε they should agree. |
| J-share census | **load J-share census** | All 86,016 neurons: overall 15.9% high / 67.0% middle / 17.1% low. The paper's ranges are shown beside it. |

---

## 5. Polysemanticity Lab (`/polysemanticity`) — does one neuron do two jobs?

Four tabs. Each gives a verdict: **supported / contradicted / inconclusive**.

### Type 1 — one concept, many unrelated contexts
1. Keep the three default "John" contexts (Gospel, Elton, Beatles).
2. **scan all neurons** lists candidates that push " John" in every context. Click one.
3. **run experiment** ablates the neuron in each context, compared with 20 random neurons.
4. **Expect:** our result was *inconclusive*. Read the per-context z-scores.

### Type 2 — two signs, two concepts
1. Set layer **14**, neuron **2000**, then **run Type 2 test**.
2. **Expect:**
   * the + side (magic / spells) is supported, z ≈ 3.7;
   * the − side (annotation words) is inconclusive.

### Type 3 — one sign, two concepts (the four Appendix B checks)
1. Set L **19**, n **2780**, sign **−**. Fill the two topics: months, and document sections.
2. Run quickly with the default reduced sizes, or tick **paper sample sizes** (~20–30 min on CPU).
3. **Expect:** at paper sizes, *contradicted* (checks 1, 2 and 4 fail on the months side).

### Scanner
1. Choose a layer range, e.g. 20–22, and press **scan**.
2. The candidates are only *leads*; confirm any of them with Type 3.

---

## 6. Weight Editor (`/weights`) — change the model permanently (until reverted)

**Try**
1. Kind **prune**, layer 23, neuron 2252 → **apply edit**. The red *WEIGHTS MODIFIED* banner appears on every page.
2. Under **Compare edited vs. original**, add the prompt `The Eiffel Tower is located in the city of` with target
   ` Paris` → **compare**.
3. Other kinds:
   * **scale output w** by 3;
   * **scale input g/u**;
   * **add a direction** to w (e.g. the token ` Rome`);
   * **replace w** with another neuron's w.
4. **General capability: held-out text:** set the number of held-out WikiText texts (e.g. 10) to check the edit didn't break the model in general
   (loss before/after).
5. **revert** one edit, or **revert all**. Optionally **save copy to data/edited_models/**.

**Sanity check**
* A prune must give the same result as zero-ablating that neuron in the Microscope at every position.
  The test suite checks this too.
* After **revert all**, the banner disappears and predictions are back to the original, bit for bit.

---

## 7. Cross-Layer Steering (`/steering`) — Appendix C

### Tab: Cross-layer injection (C.2)
1. Word `moon`. Leave the prompts as they are.
2. Tick **relaxed rank thresholds** (the strict paper rule finds no indirect neuron in this small model).
3. Press **select and sweep** (~5–10 min on CPU).
4. **Expect:**
   * direct neuron **L22 n2617+** (reads Moon · lunar · Mars);
   * its curve is above the grey random band at almost every layer;
   * gain at its own layer: 2–3 (f = 0.1), 4–6 (f = 0.25), 11–12 (f = 1).
5. Switch **f** in the chart header.
6. **Click any point.** The right panel shows the real predictions with the injection at that layer, e.g. at L10
   p(" moon") goes 1.2e-4 → 1.2e-3 and its rank 755 → 50.
7. Optional: tick **also sweep the current neuron** to add any neuron you're curious about as an extra curve.

**Sanity check:** an unrelated neuron added as an extra curve should stay inside the grey band.

### Tab: MLP shrink (C.1)
1. 120 documents → **run** (~5 min).
2. **Expect:** a few strongly shrunk directions per middle layer (total 35, median 1, max 7 at L18). Layers 21–25 have none.
3. Click a layer bar to see what the shrunk directions read as. Mostly code and whitespace, not concepts.

### Tab: Concept facets (C.3)
1. Target `France`, contrasts `Germany, Italy, Spain, Japan, Brazil` → **run** (~15–20 min).
2. **Expect:**
   * mean |cos| 0.041 vs random 0.026;
   * a graph with 9 arrows, the strongest **L9 n243 → L21 n437** (z ≈ 141). Both read France / French.
3. Type a **facet label** next to each neuron (e.g. "France", "Germany", "junk"). The **own- vs other-facet gain** box
   then compares same-label pairs with different-label pairs. Labels stay in your browser.

**Sanity check:** every arrow is an intervention result with z > 8. No arrows come from similarity alone.

---

## 8. Factual Recall Lab (`/recall`) — Appendix D

1. Pick a preset (*One Hundred Years of Solitude → García* is the clearest).
2. Press the steps **in order**:

| Step | What it does | Expect (García) |
|---|---|---|
| 1 · baseline | The model's answer on each phrasing; auto-generates made-up subjects | p(" García") ≈ 0.98, rank 1; six made-up titles fill the box |
| 2 · information flow | Patches the residual stream and MLPs between real and made-up prompts | Copy curve falls between L11 and L16; MLPs L0–3 at the subject and L20–27 at the answer matter |
| 3 · attribute neurons | Ranks neurons by gradient × activation difference (~3 min) | Top neurons in L18–27 |
| 4 · progressive removal | Removes the top-k (resample) vs random sets | At k = 40, García is no longer top-1; random sets stay at 0.977 |
| 5 · restore groups | Puts each group you named back | Recovery % per group |

3. In the step-3 table:
   * type group names in the **group** column (e.g. "French-related", "code junk");
   * rows in green are automatic *answer writers* (the answer token is in the neuron's J-lens top-20);
   * then run step 5 to see which group brings the answer back.
4. Try your own fact: write 2+ phrasings that each contain the subject and end right before the answer, and set the
   subject, answer and a wrong answer.
   * If step 1 says it can't make made-up subjects, type a few yourself, one per line. They need the same token count as
     the subject.

**Sanity check**
* The random-neuron line in step 4 should stay flat.
* If it drops as much as the attributed line, the attribution isn't telling you anything.
* Eiffel → Paris is a harder case: 60 removals bring p from 0.945 to 0.227, but Paris stays top-1.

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
| Results differ from this guide | Check for a WEIGHTS MODIFIED banner, and that the loaded model is Qwen3-0.6B |
| A job seems stuck | Jobs run one at a time (shared model lock), so a job waits for the one before it; cancel the earlier job if needed |
| "no qualifying neurons" (steering) | Tick relaxed thresholds, or add the current neuron to the sweep |
