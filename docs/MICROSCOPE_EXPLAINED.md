# The Neuron Microscope, explained piece by piece

This page explains **everything you can see or click** on the Neuron Microscope (`/microscope`), in the order it appears
on screen: left column, middle column, right column.

All numbers come from one worked example that you can reproduce:

| Setting | Value |
|---|---|
| Model | Qwen3-0.6B |
| Prompt | `The Eiffel Tower is located in the city of` |
| Neuron | layer **23**, neuron **2252** (written **L23 n2252**) |
| Selected token | the last one, `·of` (position 10) |
| Tracked token | ` Paris` |

`·` stands for a space. Tokens usually start with one, and ` Paris` and `Paris` are different tokens.

---

## Part 1 — The big picture (read this first)

### What the model does with your prompt
1. Your prompt is cut into **tokens** (pieces of words). Our prompt is 11 tokens:
   `The · E · iff · el · Tower · is · located · in · the · city · of`.
2. Each token becomes a list of 1,024 numbers, a **vector**. This list is called the **residual stream** at that
   token. Think of it as the model's notepad for that position.
3. The notepad goes through **28 layers** (numbered 0–27). Each layer has two parts that each *add* something to the
   notepad:
   * **attention**, which copies information from earlier tokens;
   * the **MLP**, which does computation on what is there.
4. After the last layer, the notepad at the last token is turned into a score for every word in the vocabulary. Those
   scores become probabilities for the next token (here ` Paris`, p = 0.912).

### What a "neuron" is
Each layer's MLP contains **3,072 neurons**. Neuron *i* in layer *L* owns three fixed lists of 1,024 numbers, learned
in training. They never change while you use the app.

| Name | What it is for | Where it lives in the model |
|---|---|---|
| **g** (gate row) | decides *whether* the neuron turns on | row *i* of `gate_proj` |
| **u** (up row) | decides *how much* and *which sign* | row *i* of `up_proj` |
| **w** (output vector) | *what* the neuron writes into the notepad | column *i* of `down_proj` |

### What a neuron computes at one token (the five steps)
Let **x** be the notepad at this token, just before the MLP (after normalisation; see Part 4).

1. **gate** = g · x. This is a dot product: multiply the two lists element by element and add everything up. The result
   is one number.
2. **up** = u · x. Another single number.
3. **SiLU(gate)** = gate × σ(gate), where σ is the sigmoid (a smooth switch from 0 to 1).
   * If gate is clearly positive, SiLU(gate) ≈ gate: the gate is **open**.
   * If gate is negative, SiLU(gate) ≈ 0: the gate is **closed**.
4. **activation a** = SiLU(gate) × up. **This is the number the whole page is about.**
5. The neuron adds **a × w** to the notepad.
   * If a is positive, it pushes in direction **+w**; if negative, in direction **−w**.
   * The bigger |a|, the bigger the push.

The weights g, u and w are the same at every token, but x is different at every token. So **a is different at every
token**. That is why the same neuron has a different colour on each token.

### What "intervening" means
The Microscope lets you change *a* for this one neuron (set it to 0, multiply it, flip it, or set any value). It then
runs the model **a second time** with that one number changed and shows both runs side by side.

* Nothing is estimated: both runs are real forward passes.
* **The model's weights are never changed** on this page. Only that one number is changed during the second run. To
  change weights permanently, use the Weight Editor.

---

## Part 2 — The top bar (same on every page)

| What you see | What it is |
|---|---|
| **NeuronLab** | The app name. |
| `Qwen/Qwen3-0.6B · float32 · cpu · rev c1899de2` | The loaded model, the number precision (float32 = full precision), where it runs (cpu or cuda = GPU), and the exact checkpoint version. Results are only comparable when all four match. |
| Backend URL with a **green/grey dot** | Where the computation runs. Green means the backend is reachable and a model is loaded. Grey means it is not reachable or is starting up (wait 1–3 min on the hosted app). |
| **↻** | Re-checks the backend. |
| **learning / research** | Learning shows the blue-bordered explanation boxes; research hides them. Nothing else changes. |
| **light / dark** | Colour theme. |
| Red **WEIGHTS MODIFIED** banner (only if present) | You changed weights in the Weight Editor, so this page is computing on the edited model. Revert there to go back. |

---

## Part 2½ — "You are looking at" (top of the middle column)

A blue-bordered box that always says which neuron the page is showing:
* **Layer 23 · Neuron 2252** means neuron number 2252, one of the 3,072 neurons inside layer 23;
* the selected token;
* that neuron's activation there.

Hover the neuron name for its Atlas card.

**How we found L23 n2252 for this example (and how you can find neurons yourself):**
1. **Model Explorer:** click **Block 23**. Under "Neurons in this block with the largest |activation| at this token", the
   first chip is **n2252 −47.97**. Click it to open it here.
2. **Here, right column:** "Top neurons in L23 at this token" lists the same neurons, ranked by how hard they push.
   n2252 is first.
3. **Here, middle column:** the grid's **top max|a|** shortcuts list the strongest neurons in the layer over the whole
   prompt.
4. **Factual Recall Lab:** on the Eiffel → Paris preset, step 3 (attribution) ranks n2252 as the #1 neuron for the
   answer. That is how it was originally picked.
5. **Neuron Atlas:** search a word like `France` to find neurons whose output reads as that word.

## Part 3 — Left column (inputs and controls)

### 3.1 Model panel
| What you see | What it does |
|---|---|
| Model box (`Qwen/Qwen3-0.6B`) | Which model to load. `Qwen/Qwen2.5-0.5B` is the cross-check model. You can type another model ID. |
| **auto** dropdown | Device: auto, cpu, cuda or mps. Auto picks the GPU if there is one. |
| **dtype: default** dropdown | Number precision. Default is float32 on CPU. bfloat16/float16 are faster on GPU but less exact. |
| **load** | Loads the chosen model. Takes 10–60 s. Every number on the page is recomputed. |
| type | Architecture family (`qwen3`). |
| layers × d_mlp | **28 × 3072**: 28 layers, each with 3,072 neurons. That makes 86,016 neurons in total. |
| d_model / heads | **1024 / 16 (kv 8)**: the notepad has 1,024 numbers; attention has 16 query heads sharing 8 key/value heads. |
| tied embed/unembed | `true`: the same matrix turns tokens into vectors at the start and vectors into word scores at the end. |
| revision | Exact checkpoint hash, for reproducibility. |
| Blue box | Notes on the model choice. It also warns that neuron IDs from the paper (on other models) are refused here, because they don't exist in this model. |

### 3.2 Prompt
A text box. Type any text, and the page re-runs automatically half a second after you stop typing. The model always
looks at **the next token after each position**, so end the prompt right before the word you care about. For example,
`…in the city of` rather than `…in the city of Paris`.

### 3.3 Neuron
| What you see | What it does |
|---|---|
| **L** box | The layer, 0–27. Low layers are closer to the raw words; high layers are closer to the output. |
| **n** box | The neuron number inside that layer, 0–3071. |
| Search box `search e.g. "L12 n345"` | Type `L23 n2252` and press Enter to jump there. |
| "layer range 0–27, neuron range 0–3071" | Reminder of the valid values. |

Changing L or n clears any edit, because the edit belonged to the old neuron.

### 3.4 Token position (the coloured word chips)
Each chip is one token of your prompt, with spaces shown as `·`.

**Clicking a chip** selects that position. The right column then shows the neuron's computation *at that token*, and
edits in "this token only" mode apply there. To study what the model predicts next, select the **last** token.

**Colour** shows this neuron's **activation a** at that token:
* **orange** = positive (pushes +w);
* **blue** = negative (pushes −w);
* **no colour** = about 0;
* **stronger colour** = bigger |a|, compared with the largest |a| *in this prompt*.

**⊘ mark** means the gate is closed there (gate ≤ 0). The neuron is essentially off, and any small value is only SiLU's
leak (SiLU can go down to −0.28). The paper does not count the sign of such activations.

**Outlined chip** = the selected position.

**Hover a chip** to see its position, token ID, exact text and a value.

In our example the colours are:
* darkest blue at `·in` (a = −50.5);
* strong blue at `·of` (−48.0) and `·the` (−36.1);
* medium blue at `iff` (−19.6);
* nearly blank elsewhere;
* ⊘ on `·E`, `·Tower`, `·is`, `·located` and `·city`.

**Why:** the neuron switches on right after the model has read "Eiffel", at positions where the next word could be a
French place.

### 3.5 Intervene on this neuron
These controls change *a* for this one neuron and run a second forward pass. The baseline run is never touched.

| Control | What it does to a | Example (a = −47.97 at `·of`) |
|---|---|---|
| **zero** | sets a = 0, so the neuron writes nothing | a → 0 |
| **reverse sign** | sets a = −a, so it writes the opposite direction | a → +47.97 |
| **scale ×** + number box | multiplies a by the number in the box. The box starts at **2**; edit it and press the button. Values between 0 and 1 weaken; above 1 strengthen; negative values flip. | ×3: a → −143.9 |
| **restore** (red) | removes the edit; the comparison disappears | a → −47.97 |
| **override a** slider | sets a to any value you drag to. The number on the right shows the value being used. The range is ±(the larger of 4×\|a\| and 1.5× the neuron's largest \|a\| in the prompt), here ±191.9. | drag to 0 = same as zero |
| **this token only** / **all positions** | where the edit applies: only the selected token, or every token of the prompt | see Part 5 |
| **track target tokens** box | the exact tokens whose probability you want reported, separated by commas, with leading spaces. It starts as ` John` (from another example); change it to ` Paris` for ours. | ` Paris` |

**Why "this token only" and "all positions" differ:** the neuron also fires at earlier tokens (`·in`, `·the`), and
attention carries some of that to the last token. Zeroing everywhere therefore removes more:

| Scope (zero) | p(Paris) |
|---|---|
| this token only | 0.875 |
| all positions | 0.834 |

### 3.6 Red error box (only when something fails)
It shows the backend's error message. Typical ones are "layer must be in [0, 27]" and "No model loaded".

---

## Part 4 — Right column (the numbers at the selected token)

### 4.1 "Computation at token 10 ("·of")"
This box is the five steps from Part 1, with real numbers. The app recomputes them in float64 (extra precision) from
the captured x and the neuron's weights.

| Line | Our value | Meaning |
|---|---|---|
| gate = g·x | **7.517** (open) | Positive, so the neuron is on. Green "open" or amber "closed". |
| up = u·x | **−6.385** | Negative, so the output will be negative. |
| σ(gate) | 0.99946 | The sigmoid of 7.5 is almost 1: fully open. |
| silu = gate·σ(gate) | **7.513** | ≈ gate, because the gate is wide open. |
| a = silu·up | **−47.97** → adds −w | 7.513 × −6.385. Blue because negative. "adds −w" tells you which direction it pushes. |
| contribution = a·w, ‖a·w‖ | **51.07** (‖w‖ = 1.065) | The size of the push: \|a\| × ‖w‖ = 47.97 × 1.065. ‖·‖ means the length of a vector. |
| amber "closed-gate leakage" line (only sometimes) | — | Appears when the gate is closed but a ≠ 0. That sign shouldn't be interpreted. |

**What −w means here:** in other pages (Lenses, Atlas), −w for this neuron reads as *French · 巴黎 (Paris) · Claude*.
A big negative a therefore means "push the model toward French/Paris words". That is why zeroing it lowers p(Paris).

#### The four expandable sections (click to open)
**hooked values & recompute error**
* **hooked gate / up / a** = the values read directly from inside the running model (7.517 / −6.385 / −47.97).
* **|Δ| gate / up / a** = the difference between those and the float64 recomputation (7e-8 / 3e-8 / 2e-6).
* **Why it's there:** it proves the app reads the right place inside the model. Tiny differences are float32 rounding.

**x vs. raw residual stream**: x is *not* the notepad itself, but a normalised copy.

| Field | Value | Meaning |
|---|---|---|
| note | — | x = γ × resid_mid / rms(resid_mid): the notepad divided by its typical size, times a learned per-number gain γ (RMSNorm). |
| rms_resid_mid | 9.46 | The notepad's typical number size (root-mean-square). |
| gamma_mean / gamma_std | 2.25 / 0.41 | The average and spread of the learned gains γ. |
| cos_x_resid_mid | 0.73 | How similar x's direction is to the raw notepad's (1 = same direction). γ reshapes it a fair amount. |
| norm_x / norm_resid_mid | 61.4 / 302.8 | Lengths of x and of the raw notepad. Normalisation shrinks it. |
| max_abs_error_recomputed_norm | 7e-7 | Recomputing x from the notepad matches the captured x. |

**contribution relative to the MLP output**: how big this one neuron is within its layer at this token.

| Field | Value | Meaning |
|---|---|---|
| norm | 51.07 | Size of this neuron's push. |
| w_norm | 1.065 | Length of w. |
| norm_mlp_out | 90.03 | Size of the whole MLP's output (all 3,072 neurons added together). |
| cos_with_mlp_out | 0.54 | How much this neuron's push points the same way as the whole MLP's output. |
| fraction_of_mlp_out_along_contribution | **0.31** | About 31% of this layer's MLP output, along this direction, comes from this single neuron. That is unusually large for one neuron out of 3,072. |
| norm_resid_post | 340.4 | Size of the notepad after the layer. |
| cos_w_with_resid_post | −0.18 | How aligned w is with the notepad afterwards. |

**tensor shapes**: the sizes of the objects involved.
* x, g, u and w each have 1,024 numbers.
* W_gate and W_up are [3072, 1024]: 3,072 rows (one per neuron), each of 1,024 numbers.
* W_down is [1024, 3072]: one column per neuron.

### 4.2 MLP reconstruction check
* **Formula** `MLP_out[t] = sum_i a_i[t] * w_i`: if the app reads the neurons correctly, adding every neuron's a × w must
  give exactly the MLP's real output, at every token.
* **max |error| (all tokens)**: 5e-6.
* **max relative error**: 2.6e-7. Green if below 1e-3, red otherwise. Red would mean the app is reading the wrong thing,
  and you shouldn't trust the page.
* **bias included**: `false`. Qwen's MLP has no bias term; for models that do, the bias is added.

### 4.3 Top neurons in L23 at this token
Chips listing the neurons in this layer that push hardest at the selected token, ranked by ‖a·w‖.
* "(672/3072 gates open)" = how many of the layer's neurons are on at this token. Most are off. That sparsity is why
  single neurons are worth studying.
* Each chip shows the neuron number and its push size; the colour is its sign (orange +, blue −).
* Our neuron n2252 is first (51.07), then n1996 (28.87) and n862 (18.81).
* **Hover** a chip for that neuron's Atlas card. **Click** it to switch the page to that neuron.

### 4.4 Baseline vs. modified (appears only after you press an edit button)
Two separate forward passes: the unchanged model (baseline) and the one with your edit (modified).

| Field | Example: **zero** at this token | Meaning |
|---|---|---|
| intervention | `zero @ pos 10` | What was changed, and where. |
| KL(base ‖ mod) | **0.021** | How different the two next-token distributions are overall. 0 = identical. Below ~0.01 is tiny; above ~0.1 is a clear change. |
| top-1 changed | false | Whether the single most likely next token changed. |
| Tracked token block (` Paris`, id …) | | One block for each token in "track target tokens". |
| · p base → mod | 0.912 → **0.875** | Its probability before and after. |
| · logit Δ / logprob Δ | −0.44 / −0.042 | Change in its raw score (logit) and in its log-probability. The logit is the score before softmax; log-prob is the log of the probability. |
| · rank base → mod | 1 → 1 | Its position in the ranking (1 = top). |
| **baseline** table | ` Paris` 0.912, ` New` 0.005, ` the` 0.005, ` Chicago` 0.005, … | The 12 most likely next tokens without the edit. |
| **modified** table | ` Paris` 0.875, ` Chicago` 0.017, ` New` 0.010, ` Saint` 0.007, … | The same with the edit. The **Δp** column is the change, or "new" if the token wasn't in the baseline top 12. |
| "Largest changes across the full vocabulary (Δ log-prob)" | | The 6 tokens that gained most and the 6 that lost most, among all 151,669. Orange = more likely, blue = less likely, with base→mod probabilities. These can be rare tokens with large *relative* changes. |

**The same table for the other buttons** (this token only):

| Button | p(Paris) | KL | What happens |
|---|---|---|---|
| zero | 0.875 | 0.021 | The push toward Paris is removed; other cities gain. |
| scale ×3 | 0.913 | 0.029 | Barely changes: Paris is already at 0.91 and the softmax saturates, so more push gains little. Other French cities (Lyon, Mont) rise slightly. |
| reverse sign | 0.765 | 0.130 | The push now goes *away* from Paris; Chicago rises to 0.052. The biggest effect, because taking confidence from a near-certain winner is easier than adding to it. |

**Why does one neuron only move Paris by a few points?** The fact is stored redundantly: many neurons, for example
L21 n437, also push toward Paris. The Factual Recall Lab measures how many you must remove.

**intervention integrity checks** (expandable): proof that the edit did exactly what was asked.

| Field | Example | Meaning |
|---|---|---|
| L23 activations changed | 1 at positions [10] | Only one number in the whole layer was changed. |
| pre-edit a matches baseline | true | Before the edit, the activation was the same as in the baseline run, so nothing earlier was disturbed. |
| max \|Δmlp_out − Σ(a′−a)w\| | 5e-6 | The MLP output changed by exactly (new a − old a) × w, up to rounding. |
| hooks remaining | 0 | All the app's temporary probes were removed from the model afterwards. |

**provenance** (expandable): a full record of the run, so it can be reproduced. It includes the model and revision,
software versions, dtype, device, the exact token IDs, your edit, the code version, and whether weights were modified.

---

## Part 5 — Middle column (the charts)

### 5.1 "L23 n2252 across tokens" (bar + line chart)
* **x-axis:** every token of the prompt, labelled `position:token` (e.g. `10:·of`).
* **Bars (left axis, "a"):** the activation a at each token, the same numbers as the chip colours, but exact.
  * Orange bar = positive with the gate open.
  * Blue bar = negative with the gate open.
  * Grey bar = gate closed: a leak, not a real firing.
* **Line (right axis, "gate"):** the gate value g·x at each token. Where the line is above 0 the neuron is on; below 0 it
  is off.
* **Reading it together:** a tall bar needs *both* an open gate (line above 0) *and* a large up value. In our example:
  * the line is above 0 at `iff`, `·in`, `·the` and `·of`, and those have the tall blue bars;
  * at `·city` the gate is −1.67, so the bar is grey and small (+1.44), even though up is −5.45.
* **Click a bar** to select that token (same as clicking a chip).
* **Hover** to see exact values.
* **Plotly toolbar** (top right of any chart, on hover):
  * camera = save as image;
  * magnifier / ± = zoom;
  * cross = pan;
  * house = reset view.

### 5.2 "Layer 23 — all neurons × tokens" (the big grid)
A heat map of the **entire layer**: one row per neuron (all 3,072; scroll down) and one column per token.
* **Cell colour:** the chosen quantity for that neuron at that token (orange +, blue −, stronger = bigger). Faded cells
  have a closed gate.
* **Dropdown (top right):**
  * **activation a**: the default, as above;
  * **gate g·x**: shows where each neuron is on or off;
  * **up u·x**: the up values.
* **go to neuron** box: type a number and press Enter to scroll there and select it.
* **top max|a|:** shortcuts to the 12 neurons with the largest |a| anywhere in this prompt. Click one to jump to it.
* **Click a row** to make that neuron the selected one. The whole page switches to it. The current neuron is outlined.
* **Hover a row number** for that neuron's Atlas card. Hover a cell for its exact value and gate state.
* Rows load in pages of 256 as you scroll, so you may briefly see empty rows.
* **Why it's useful:** you see at a glance that only a few neurons are strongly active at each token (sparse), and
  you can find the strongest ones.

### 5.3 "Learned weights and vectors" (line chart)
It plots a list of 1,024 numbers: the x-axis is the position in the list (0–1023), and the y-axis is the value.

The dropdown chooses which list:

| Option | What it is | Changes with token? | Example (min … max, length) |
|---|---|---|---|
| **w (down_proj[:, i])** | the output vector: *what* the neuron writes | no (fixed weight) | −0.12 … 0.11, length 1.07 |
| **g (gate_proj[i])** | the gate row: *when* it switches on | no | −0.11 … 0.09, length 0.95 |
| **u (up_proj[i])** | the up row | no | −0.12 … 0.11, length 1.10 |
| **x** | the normalised notepad at the selected token | **yes** | −21.3 … 11.6, length 61.4 |
| **a·w** | the actual push at the selected token = a × w | **yes** | −5.1 … 5.7, length 51.07 |

* **How to read it:** the weight vectors look like noise. That's normal, because their meaning is in *which words* they
  point at, not in their shape. The Vocabulary Lenses page translates them into words.
* x has a few very large entries (here entry 7 = −21.3). These "outlier dimensions" are common in transformers.
* a·w is just w flipped (a is negative) and multiplied by 47.97.
* **raw values** (expandable): every number, with its index, if you want to copy them.

### 5.4 "Change in residual stream at the selected token, by layer" (appears only after an edit)
* **x-axis:** layers 0–27.
* **Bar height:** ‖Δh‖ / ‖h‖, i.e. how far your edit moved the notepad at the selected token, as a fraction of the
  notepad's size, after each layer.

Our example (zero):

| Layer | 0–22 | 23 | 24 | 25 | 26 | 27 |
|---|---|---|---|---|---|---|
| ‖Δh‖ / ‖h‖ | **0** | 0.15 | 0.13 | 0.12 | 0.11 | 0.14 |

* **Exactly 0 before layer 23:** layers before the edited one can't be affected, because information only flows upward.
  If you ever saw non-zero bars there, something would be wrong.
* **The change appears at 23 and persists:** later layers neither erase it nor amplify it much. The paper's Finding 2
  ("later MLPs rarely cancel earlier writes") predicts this.
* With **scale ×3** or **reverse sign**, the bars are about twice as tall (0.30 at L23), because a changes by twice as
  much (Δa = ±2 × 47.97).

### 5.5 Colour key (bottom of the middle column)
A summary of every colour and symbol on the page:
* activation colours;
* ⊘ for a closed gate;
* the outline for the selection;
* the bar colours;
* orange/blue text for the + and − sides;
* the orange/blue Δ log-prob in the comparison table.

---

## Part 6 — A 10-minute tour

1. Set the prompt to `The Eiffel Tower is located in the city of`, the neuron to **L23 n2252**, and the target tokens to
   ` Paris`. Click the last chip.
2. **Read the chips and the bar chart.** Where does the neuron fire? (`iff`, `in`, `the`, `of`.) Where is the gate
   closed? (the ⊘ tokens.)
3. **Read "Computation at token 10".** Gate 7.5 (open) × up −6.4 → a = −48 → adds −w (the French/Paris direction).
4. **Check that you can trust the page:**
   * reconstruction check green (2.6e-7);
   * recompute errors ~1e-6.
5. **Press zero.** p(Paris) goes 0.912 → 0.875, and the residual-change chart starts at layer 23.
6. **Press reverse sign.** Paris drops to 0.765 and Chicago rises.
7. **Set the box to 3 and press scale ×.** Paris barely moves (saturation).
8. **Switch to all positions** and press zero. Paris drops to 0.834, more than for one token.
9. **Click the second chip in "Top neurons"** (n1996) and repeat, to compare a neuron that pushes less.
10. **Press restore.** Everything returns to the baseline, because nothing was permanently changed.

## Glossary

| Term | Meaning |
|---|---|
| token | a piece of text the model reads as one unit (often a word or part of a word, usually with its leading space) |
| residual stream / notepad | the 1,024-number vector at each token that every layer reads from and adds to |
| layer | one of 28 processing steps (attention + MLP) |
| MLP | the per-token computation block in each layer; it contains 3,072 neurons |
| neuron | one unit of an MLP, with weights g, u and w |
| dot product (·) | multiply two lists element by element and add up: one number saying how much they point the same way |
| gate / up | the neuron's two input readings, g·x and u·x |
| SiLU | the smooth on/off function applied to the gate |
| activation a | SiLU(gate) × up: how strongly, and in which sign, the neuron fires at a token |
| w / +w / −w | the neuron's output direction; positive a adds +w, negative a adds −w |
| logit | a raw score for a candidate next token, before softmax |
| softmax | turns scores into probabilities that sum to 1 |
| log-prob | the natural log of a probability (0 = certain; more negative = less likely) |
| KL divergence | one number for how different two probability distributions are (0 = identical) |
| rank | position of a token in the sorted predictions (1 = most likely) |
| ‖v‖ (norm) | the length of a vector |
| RMSNorm | rescales a vector to a standard size, then multiplies each entry by a learned gain γ |
| float32 / float64 | standard / extra-precise number formats |
