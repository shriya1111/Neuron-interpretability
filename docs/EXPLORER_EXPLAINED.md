# The Model Explorer, explained in depth

The Model Explorer (`/explorer`) shows **one complete run of the model on your prompt**: every layer, every token,
and the final prediction. The Neuron Microscope zooms in on one neuron; the Explorer is the zoomed-out view of the
whole model.

This document explains:
1. how the model gets from text to a prediction (Part 1), because every box on the page is one step of that;
2. every control, box, chart and number on the page (Parts 2–6);
3. what the numbers mean, with a real example (all values measured on Qwen3-0.6B);
4. experiments to try, and common confusions (Parts 7–8).

**The example used throughout:**

| Setting | Value |
|---|---|
| Model | Qwen3-0.6B, float32, CPU |
| Prompt | `The Eiffel Tower is located in the city of` |
| Selected token | the last one, `·of` (position 10) |

`·` means a space.

---

## Part 1 — How the model turns your prompt into a prediction

### 1.1 Step 1: tokenization
The text is cut into **tokens**, and each token becomes an ID number from a vocabulary of 151,669 entries:

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Token | `The` | `·E` | `iff` | `el` | `·Tower` | `·is` | `·located` | `·in` | `·the` | `·city` | `·of` |
| ID | 785 | 468 | 3092 | 301 | 21938 | 374 | 7407 | 304 | 279 | 3283 | 315 |

* Most tokens carry their leading space (`·Tower`).
* Rare words are split: "Eiffel" = `·E` + `iff` + `el`.
* The model never sees letters or whole words, only these IDs.

### 1.2 Step 2: embedding — every token gets a notepad
Each ID looks up its own row in the **embedding table W_E**. The table is 151,936 rows × 1,024 numbers; the 267 extra
rows are unused padding.

That row is the token's **notepad**: a list of 1,024 numbers, called the **residual stream**. From here on, every token
position has its own notepad.

Starting notepads are small: sizes 0.7–1.0 in our prompt. The "size" is explained in 1.5.

### 1.3 Step 3: 28 blocks, each adding two updates
The notepads pass through **28 blocks** (layers 0–27). Each block does two things, one after the other.

**(a) Attention: "copy useful information from earlier tokens."** For each token and each of 16 **heads**:
1. **Query** q: a 128-number vector computed from this token's notepad. It says what this token is looking for.
2. **Key** k: a 128-number vector computed from *each earlier token's* notepad (and its own). It says what that token
   offers.
3. **Score** = q·k / √128 for each earlier token. A high score means a good match.
4. **Softmax** turns the scores into **attention weights** that are ≥ 0 and add up to 1. These are what the attention map
   shows.
5. **Value** v: a 128-number vector from each earlier token. The head's output is the weighted average of the values.
6. The 16 head outputs are combined by the **output matrix o** into one 1,024-number update, which is **added** to the
   notepad.

A token can only look at itself and **earlier** tokens. This is the causal mask: the model predicts left to right, so
it may not peek ahead.

Qwen3 details shown on the page:
* 16 query heads share 8 key/value heads ("kv 8"), which saves memory.
* Queries and keys are normalised before scoring ("qk-norm").
* Positions are encoded by rotating q and k (rotary embeddings). The page doesn't show this; it's built into q·k.

**(b) MLP: "compute something new at this token."** It looks only at its own token. Its 3,072 neurons each compute an
activation a = SiLU(gate) × up and add a × w (see [MICROSCOPE_EXPLAINED.md](MICROSCOPE_EXPLAINED.md), Part 1). Their
sum is the MLP's update, which is **added** to the notepad.

**Before each part, the notepad is normalised (RMSNorm).** It is divided by its typical size and multiplied by learned
gains γ. Attention and the MLP therefore read a *normalised copy*, while the notepad itself keeps growing.

### 1.4 Step 4: from the last notepad to probabilities
After block 27, the notepad at the selected token is normalised once more (the **final norm**). It is then multiplied
by the **unembedding** table W_U, which is the *same* table as W_E here ("tied").

That gives one **logit** (score) per vocabulary entry. **Softmax** turns the logits into probabilities:

> p(token) = e^logit(token) / Σ over all tokens e^logit

Worked example:
* ` Paris` has logit 18.943 and ` New` has 13.747.
* The difference is 5.196, and e^5.196 ≈ 181, so Paris is about 181× more likely than New.
* The probabilities agree: 0.9119 / 0.0050 ≈ 182.
* Only *differences* between logits matter; adding the same number to every logit changes nothing.

### 1.5 Sizes: the ‖·‖ numbers all over the page
Most numbers on the page are **sizes of vectors**. For a notepad or an update v = (v₁, …, v₁₀₂₄), the size is

> ‖v‖ = √(v₁² + v₂² + … + v₁₀₂₄²)

It is the length of an arrow in 1,024-dimensional space. Sizes tell you **how much** something contributes, never
**what** it says. To see what, use the Microscope, the Lenses or the Atlas.

**Sizes don't simply add up.** If update A and update B point in different directions, ‖A + B‖ is less than ‖A‖ + ‖B‖.
If they point in *opposite* directions, they partly cancel. Our block 27 shows this (see 3.1): the notepad entering it
has size 550.8, attention adds 93.6, the MLP adds 268.6, and the notepad leaving it has size **440.0**, *smaller* than
it started. Block 27's MLP mostly erases things the earlier blocks wrote; that is how the model "cleans up" before the
final prediction.

---

## Part 2 — Top bar and left column

### 2.1 Top bar
Model name, precision, device and revision; the backend status dot; learning/research mode; and the light/dark theme.
[MICROSCOPE_EXPLAINED.md](MICROSCOPE_EXPLAINED.md), Part 2, explains each one.

### 2.2 Model panel
* Model ID box and **load**, with device (auto/cuda/mps/cpu) and precision (default/float32/bfloat16/float16).
* Read-outs:
  * type `qwen3`;
  * **28 × 3072**: 28 blocks with 3,072 MLP neurons each, 86,016 neurons in total;
  * **1024 / 16 (kv 8)**: notepad size 1,024, 16 attention heads sharing 8 key/value heads;
  * tied embed/unembed `true`;
  * revision `c1899de289a0`.

### 2.3 Prompt and **run forward pass**
* Type text, then press **run forward pass**. While it runs, the button says "running…".
* **What it does:** sends the prompt to the backend, which runs the model **once**. During that single run it records
  these values at every block and every token:

| Recorded value | Exact definition (backend code) | Shown as |
|---|---|---|
| notepad entering the block | ‖resid_pre‖ | "‖resid_pre‖" in block internals |
| attention's update | ‖attn_out‖ | ‖attn‖ / ‖attn out‖ |
| MLP's update | ‖mlp_out‖ | ‖mlp‖ / ‖MLP out‖ |
| notepad leaving the block | ‖resid_post‖ | ‖h‖ / ‖resid_post‖ |
| share of neurons on | fraction of the 3,072 neurons with gate > 0 | gate-open |
| strongest neuron | the largest \|a\| among the 3,072 neurons | max \|activation\| |
| 10 strongest neurons at the selected token | the top 10 by \|a\| at that token | chips in block internals |
| prediction at the selected token | the top 15 tokens by probability | right column |

* Typing alone does **not** re-run the model; press the button. That way you can edit a long prompt without waiting.
* A run takes about 0.25 s on CPU. On the hosted app, the first run after a pause is slow, because the server is
  starting.

### 2.4 Tokens (11) — click to select position
* The chips are your prompt's tokens. `·` = space, `↵` = new line.
* **Hover** a chip to see its position, ID and raw tokenizer piece. Example: `·Tower`, ID 21938, piece `ĠTower`, where
  the tokenizer writes a space as `Ġ`.
* **Click** a chip to select that position. This re-runs the model, because the prediction and the per-block numbers are
  then reported for *that* token.
* The selected chip is outlined.

What the model predicts **after each token** of our prompt:

| After token | Top prediction (p) | Runner-up | What it tells you |
|---|---|---|---|
| 0 `The` | `·Question` 0.014 | `·Instructions` 0.012 | Almost anything could follow; no guess is confident. |
| 1 `·E` | `iff` 0.24 | `uchar` 0.03 | Already suspects "Eiffel". |
| 2 `iff` | `el` **0.999** | — | Completing "Eiffel" is near-certain. |
| 3 `el` | `·Tower` **0.99** | `·tower` | Knows the landmark. |
| 4 `·Tower` | `·is` 0.34 | `,` 0.24 | Grammar: many continuations are possible. |
| 5 `·is` | `·a` 0.47 | `·` 0.15 | |
| 6 `·located` | `·at` 0.49 | `·in` 0.30 | |
| 7 `·in` | `·Paris` **0.64** | `·the` 0.15 | Already knows the answer, one step early. |
| 8 `·the` | `·city` 0.32 | `·center` 0.11 | |
| 9 `·city` | `·of` **0.92** | `·center` | |
| 10 `·of` | `·Paris` **0.912** | `·New` 0.005 | The answer. |

**Why this is useful:** the model predicts at *every* position in parallel. Clicking through tokens shows what it
"thinks" at each point in the sentence.

### 2.5 Selection
| Control | What it does | Re-runs the model? |
|---|---|---|
| **layer** box (0–27) | which block's internals to show. Also set by clicking a block in the graph or a heat-map cell. | No, unless the attention checkbox is on. |
| **head** box (0–15) | which attention head the attention map shows | No. All 16 heads are already recorded. |
| **capture attention pattern of layer N** | records the attention weights of block N (all heads, all token pairs) | Yes. These are large, so they're only collected on request. They also need a slower "eager" attention mode. |

---

## Part 3 — Middle column: the architecture graph

### 3.1 The diagram
A flow diagram of the loaded model, built from its actual configuration. Read it top to bottom, then column by column:
blocks 0–9, 10–19, 20–27.

| Box | What it is | Example text |
|---|---|---|
| **Tokenization** | text → IDs | `11 tokens · selected pos 10` |
| **Token embedding** | ID → starting notepad | `W_E 151936×1024` |
| **Block 0 … 27** | attention + MLP. **The numbers are at the selected token.** | `‖h‖ 340.4 · ‖attn‖ 35.1 · ‖mlp‖ 90.0 · gate-open 22%` |
| **Final norm** | last RMSNorm, with 1,024 learned gains γ | `Qwen3RMSNorm γ [1024]` |
| **Unembedding** | notepad → one logit per vocabulary entry | `W_U 151936×1024 (tied to W_E)` |
| **Next-token probabilities** | softmax of the logits | `top: " Paris" p=0.912` |

Before you run a prompt, blocks show `attn 16h · MLP 3072 neurons` instead of numbers.

**The four numbers in each block box:**
* **‖h‖**: size of the notepad *after* the block (‖resid_post‖).
* **‖attn‖**: size of attention's update in this block.
* **‖mlp‖**: size of the MLP's update in this block.
* **gate-open**: share of the block's 3,072 neurons that are on (gate > 0).

**All 28 blocks at `·of`** (what you see if you read every box):

| Block | ‖h‖ in | ‖attn‖ | ‖mlp‖ | ‖h‖ out | gate-open | strongest neuron (a) |
|---|---|---|---|---|---|---|
| 0 | 0.8 | 5.2 | 4.9 | 7.6 | 23% | n2435 (−1.8) |
| 1 | 7.6 | 2.7 | 6.6 | 10.7 | 7% | n1898 (−4.4) |
| 2 | 10.7 | 3.6 | 7.2 | 13.1 | 15% | n2318 (−2.2) |
| 3 | 13.1 | 2.0 | 7.6 | 15.2 | 8% | n684 (+3.4) |
| 4 | 15.2 | 4.0 | 9.5 | 17.0 | 9% | n2825 (−6.5) |
| 5 | 17.0 | 4.8 | 9.0 | 18.9 | 19% | n206 (+2.8) |
| 6 | 18.9 | 5.5 | 10.7 | 20.3 | 18% | n1197 (−3.1) |
| 7 | 20.3 | 6.8 | 12.1 | 23.8 | 17% | n79 (−6.8) |
| 8 | 23.8 | 7.7 | 12.9 | 26.9 | 20% | n1164 (+6.5) |
| 9 | 26.9 | 8.5 | 13.5 | 30.7 | 22% | n1944 (−4.2) |
| 10 | 30.7 | 8.8 | 14.9 | 36.3 | 28% | n2134 (+4.7) |
| 11 | 36.3 | 13.3 | 14.6 | 45.0 | 35% | n1278 (−5.1) |
| 12 | 45.0 | 7.2 | 15.2 | 48.8 | 41% | n2664 (−5.6) |
| 13 | 48.8 | 8.7 | 13.2 | 49.3 | 42% | n132 (+4.1) |
| 14 | 49.3 | 9.3 | 13.4 | 51.3 | 44% | n1303 (−4.4) |
| 15 | 51.3 | 13.4 | 16.8 | 55.5 | 45% | n177 (−7.2) |
| 16 | 55.5 | 13.2 | 26.1 | 69.5 | 51% | n1088 (+9.9) |
| 17 | 69.5 | 18.0 | 33.4 | 88.2 | 35% | n317 (+31.2) |
| 18 | 88.2 | 25.9 | 31.2 | 105.6 | 33% | n2808 (−10.3) |
| 19 | 105.6 | 27.6 | 52.0 | 133.1 | 31% | n715 (+18.2) |
| 20 | 133.1 | 42.9 | 52.2 | 164.7 | 26% | n943 (+14.7) |
| 21 | 164.7 | 44.6 | 69.7 | 207.8 | 22% | **n437 (+33.5)** |
| 22 | 207.8 | 56.1 | 122.7 | 295.4 | 19% | n3023 (−59.7) |
| 23 | 295.4 | 35.1 | 90.0 | 340.4 | 22% | **n2252 (−48.0)** |
| 24 | 340.4 | 46.3 | 127.1 | 422.9 | 29% | n2997 (+60.1) |
| 25 | 422.9 | 62.0 | 122.7 | 499.7 | 37% | n24 (−36.6) |
| 26 | 499.7 | 76.1 | 137.9 | 550.8 | 38% | n2247 (+43.7) |
| 27 | 550.8 | 93.6 | 268.6 | **440.0** | 20% | n81 (−194.9) |

**How to read this table, in four phases:**
1. **Blocks 0–15 (building up):** small updates (‖mlp‖ 5–17). The notepad grows slowly, from 1 to 55. Neurons fire weakly
   (\|a\| < 8). The model is working out what the words are and how they relate.
2. **Blocks 16–22 (the fact appears):** the updates grow quickly (‖mlp‖ 26 → 123) and strong neurons appear:
   * n317 (+31) at block 17;
   * **n437 (+33.5) at block 21**, which reads France/French/Paris;
   * n3023 (−60) at block 22.

   The logit lens shows ` Paris` becoming readable around blocks 20–24 (Vocabulary Lenses page).
3. **Blocks 22–26 (writing the answer):** the largest MLP updates. **n2252 (−48) at block 23** also pushes toward
   Paris (see the Microscope document).
4. **Block 27 (final clean-up):** the biggest update (‖mlp‖ 268.6), from very strong neurons (n81 −195), yet the notepad
   *shrinks* from 550.8 to 440.0. The last MLP removes material that is no longer needed. Its update points largely
   *against* the existing notepad (see 1.5).

**gate-open across depth:** it rises from 7–20% in early blocks to a peak of **51% at block 16**, then falls to 20% at
block 27. Middle blocks use many neurons at once; late blocks use fewer, stronger ones.

### 3.2 Clicking a block
* The block gets a thick blue outline and the label "▶ Block N (selected)".
* A line under the graph names the selected block.
* The page scrolls down to **Block N internals**.
* **No new run is needed:** every block was computed in the one forward pass, so the prediction on the right correctly
  stays the same.
* **Graph controls** (bottom-left): **+** / **−** zoom; **⤢** fits the whole diagram in view. Drag the background to
  pan.

---

## Part 4 — Middle column: Block N internals at position t

Example: **Block 23 internals at position 10 (" of")**.

### 4.1 Attention (left half)
| Field | Block 23 value | Meaning |
|---|---|---|
| input | `RMSNorm_in(resid_pre)` | Attention reads a normalised copy of the incoming notepad. |
| q / k / v / o | `2048×1024 / 1024×1024 / 1024×1024 / 1024×2048` | The four weight matrices, written as output size × input size. q: 1,024 → 2,048 (16 heads × 128). k and v: 1,024 → 1,024 (8 shared heads × 128). o: 2,048 → 1,024 (combines the heads back into one update). |
| heads / kv heads / head_dim | `16 / 8 / 128` | 16 parallel "lookers"; pairs share keys/values; each works with 128-number vectors. |
| qkv bias / qk-norm | `false / true` | No bias terms. Queries and keys are normalised before scoring, which stabilises attention. |
| ‖resid_pre‖ → ‖attn_out‖ | `295.45 → 35.05` | The notepad entering block 23 has size 295, and attention's update has size 35 (about 12% of the notepad). |

### 4.2 MLP (SwiGLU) (right half)
| Field | Block 23 value | Meaning |
|---|---|---|
| x | `RMSNorm_post(resid_mid)` | The MLP reads a normalised copy of the notepad *after* attention's update. Every neuron reads this same x. |
| W_gate / W_up / W_down | `3072×1024 / 3072×1024 / 1024×3072` | W_gate and W_up have one row per neuron (g and u). W_down has one column per neuron (w, the output vector). |
| a | `silu(W_gate x) ⊙ (W_up x)` | All 3,072 activations at once; ⊙ multiplies element by element. "SwiGLU" names this gate × up design. |
| bias | `false` | No bias terms in Qwen's MLP. |
| ‖mlp_out‖ / gate-open | `90.03 / 21.9%` | The MLP's update has size 90. 21.9% of neurons (about 672) are on. |

### 4.3 The neuron chips
"Neurons in this block with the largest |activation| at this token."

* These are the 10 neurons with the largest |a| at the selected token, strongest first. The number is a: orange =
  positive (adds +w), blue = negative (adds −w).
* Block 23 at `·of`: `n2252 −47.97`, `n1996 −30.14`, `n862 −18.53`, `n134 −17.31`, `n3 +16.36`, `n2511 −13.84`, ….
* **Hover** a chip for the neuron's Atlas card: what it writes (its J-lens readout), where it fires in a large corpus,
  and its J-share.
* **Click** a chip to open the neuron in the Microscope, with layer and neuron already set.
* **Ranking by |a| vs by push size:** these chips rank by |a|. The Microscope's "Top neurons" ranks by ‖a·w‖, the actual
  push size. The two orders are usually similar, because most w have size about 1.
* **Why it's the best starting point:** to find which neurons matter for a prediction, select the last token, click
  the late blocks (20–26), and hover the chips.

### 4.4 The attention map (after ticking "capture attention pattern of layer N")
A square grid for **one head**: **rows = the token doing the looking (query)** and **columns = the token being looked at
(key)**.

* Cell colour = attention weight (white 0 → dark blue 1). **Each row adds up to 1.**
* The upper-right triangle is empty, because of the causal mask: no looking ahead.
* Hover a cell for "q (row) · k (column) · p (weight)".
* Change **head** to see the others.

**The most important row is the last one**, because that is where the next word is predicted. Here is what `·of` looks
at, across several blocks *(measured)*:

| Block | Heads whose top target is `The` (first token) | Heads looking elsewhere |
|---|---|---|
| 0 | 0 of 16 | all look at nearby words: `·city` (heads 1, 5, 14: 0.86–0.97), `·of` itself (head 3: 0.99), `·in`, `·the` |
| 3 | **16 of 16** | none |
| 10 | 13 of 16 | head 3 → `·city` 0.67; head 2 → `·of` 0.57; head 6 → `·is` 0.50 |
| 15 | 14 of 16 | head 3 → `·city` 0.88; head 13 → `·in` 0.38 |
| **20** | 13 of 16 | **head 13 → `iff` 0.51 (and `el` 0.36); head 12 → `iff` 0.31; head 4 → `iff` 0.33** |
| 23 | 15 of 16 | head 6 → `·of` 0.34 |
| 27 | 14 of 16 | heads 5 and 14 → `·of` itself (0.67, 0.75) |

**What this shows:**
1. **Block 0 has no sink yet:** heads look at neighbouring words, building local context ("city of", "in the").
2. **From block 3 on, most heads "park" on the first token**, the attention sink (see 5.4). A head that parks there is
   effectively *switched off* for this token. It must put its weight somewhere, because the weights sum to 1.
3. **The few heads that don't park do the real work.** In **block 20, heads 4, 12 and 13 look back at `iff`/`el`**, the
   pieces of "Eiffel". This is the moment the subject's information is copied to the last position. It matches the
   Factual Recall Lab: copying the subject's notepad stops helping after about block 16, because by then the
   information is on its way to the last token.

---

## Part 5 — Middle column: the Layer × token heat map

### 5.1 What it is
The whole forward pass in one picture: **rows = blocks** (L0 at the top, L27 at the bottom) and **columns = tokens**
(`0:The` … `10:·of`). Each cell is one number for that block at that token. Every cell comes from the same single
forward pass as the rest of the page.

### 5.2 The dropdown: what each cell shows
| Metric | Exact definition | What a big value means | Range in our run |
|---|---|---|---|
| **‖MLP out‖** (default) | size of the MLP's update in that block at that token | the MLP wrote a lot there | 4–10 early, 50–120 in L20–23, 200–300 in L27; the first token at L2 = **6,590** |
| **‖attn out‖** | size of attention's update | attention copied a lot into that token | 3–15 early, 25–45 at L20, 50–120 at L27 |
| **‖resid_post‖** | size of the notepad after the block | the token's notepad is large | grows down the rows (~9 → ~450); the first token ≈ **6,590** from L2 to L26 |
| **gate-open fraction** | share of the 3,072 neurons with gate > 0 (0–1) | many neurons active at once | 0.05 (L1) to 0.51 (L16); the first token at L5 = **0.93** |
| **max \|activation\|** | the single strongest neuron's \|a\| | one neuron firing very hard | 1–10 early, 10–60 in L17–26, 120–220 at L27; the first token at L2 = **3,658** |

### 5.3 Colour, log scale, hover and clicking
* **Colour scale** (Viridis): dark purple = small, teal = middle, yellow = large. The colour bar on the right shows the
  mapping.
* **log color** (on by default) colours each cell by log₁₀(value). Each step on the colour bar is ×10: 0 = 1, 1 = 10,
  2 = 100, 3 = 1,000.
  * **Why it's the default:** the first token's cells are about 1,000× larger than the rest. On a plain scale those few
    cells would be yellow and *everything else* the same dark purple.
  * **Hover always shows the real value**, never the logged one.
* **Hover** a cell to see a three-line tooltip. For example, at row L23, column `10:·of`, with ‖MLP out‖ selected:

  > block L23 · token 10:·of
  > ‖MLP out‖ = **90.0280**
  > *size of what this block's MLP added to this token's notepad*

  1. **Line 1, where you are:** the block (row) and the token (column, as `position:token`).
  2. **Line 2, the value:** the metric chosen in the dropdown and its exact value. This is the real value, even when
     the colours use the log scale.
  3. **Line 3, what it means:** a one-line definition of the metric.

  For our example, 90.03 means block 23's MLP added an update of size 90 to the notepad at `·of`. That is large compared
  with early blocks (≈5–15) and is the update in which neuron n2252 contributes 51.
* **Click** a cell to select that block *and* that token. The page re-runs for the new token and scrolls to that block's
  internals.
* **Plotly toolbar** (hover the chart's top-right corner):
  * camera = save as PNG;
  * zoom box, pan;
  * + / − zoom;
  * house = reset;
  * double-click the chart = reset zoom.

### 5.4 The bright first column: the attention sink
In every metric, the `0:The` column stands out. In detail:

1. **At block 2, three neurons fire enormously on the first token:**
   * **n55 at +3,658**;
   * n128 at −2,642;
   * n1489 at −2,562.

   Ordinary activations are below 10. The MLP's update there has size 6,590, about 500× the update at any other token,
   and the notepad jumps from 18 to 6,592.
2. **It happens on any prompt.** n55 fires at +3,601 on the first token of "Hello world" and +3,573 on "Paris is the
   capital of". So this is not about the word "The"; it marks *the first position*.
3. **From block 3 on, attention heads use that huge notepad as a parking spot** (Part 4.4: 16 of 16 heads at block 3).
   Its key is so distinctive that heads with nothing useful to fetch put their attention there. Its value is designed to
   contribute almost nothing, so parking is harmless.
4. **Its gate-open fraction is 0.93 at block 5** (almost every neuron on), yet the MLP's update there is tiny (0.2). The
   neurons are "on" but write almost nothing.
5. **At block 27 it is partly undone:** neurons n1551 (−1,508), n2520 and n2038 write a large update (5,039), and the
   first token's notepad shrinks from about 6,590 to 1,841.

This "attention sink" (or "massive activation") is a well-known feature of transformer language models. It is **not** a
bug in the app, and it is why the log colour scale is on by default.

### 5.5 Other patterns to look for
1. **Values grow down each column.** Later blocks write larger updates, and the notepad keeps growing. This is how
   pre-norm transformers work: each block's input is normalised, so the notepad's growth doesn't disturb later blocks.
2. **Some cells stand out within a row.** The model does extra work at specific tokens:
   * L10: `·E` (‖mlp‖ 44, max \|a\| 64) and `·the` (30, 43);
   * L23: `iff` (‖mlp‖ 118).
3. **gate-open has a band** around L12–L16, where many neurons are on at every token.
4. **Compare columns:** content words (`iff`, `·Tower`, `·city`) versus function words (`·is`, `·in`). Untick log colour to
   compare mid-range values more precisely.

---

## Part 6 — Right column

### 6.1 Next-token prediction at position 10
The model's real prediction for the token **after** the selected one. This is the actual model output, not an
approximation like the lenses.

| # | token | id | logit | p |
|---|---|---|---|---|
| 1 | `·Paris` | 12095 | 18.943 | **0.9119** |
| 2 | `·New` | 1532 | 13.747 | 0.0050 |
| 3 | `·the` | 279 | 13.663 | 0.0046 |
| 4 | `·Chicago` | 10557 | 13.636 | 0.0045 |
| 5 | `·Saint` | 14205 | 13.506 | 0.0040 |
| … | `·E`, `·La`, `·Lyon`, `·L`, `·Montreal`, `·Vers`, `·Met`, `·France`, `·Moscow`, `·Notre` | | 12.6–13.2 | 0.0016–0.0031 |

* **#** = rank. **token** = the candidate, with its leading space. **id** = its vocabulary number. **logit** = its
  raw score. **p** = its probability.
* The 15 shown add up to 0.955. The remaining 0.045 is spread over the other ~151,900 entries.
* **Reading it:**
  * The runners-up are other cities, and *first pieces* of city names: `·New` (York), `·Saint`, `·La`, `·L`, `·Vers`
    (ailles), `·Met`, `·Notre` (Dame).
  * The model's second choice is never a random word. It knows the answer is a place name.
* **forward 0.253 s** = how long the run took.

### 6.2 Dataflow (per block)
The exact equations each block runs. Each one is tied to a number on the page:

| Line | Plain words | Measured on the page as |
|---|---|---|
| `resid_pre[L] = h_L` | the notepad entering block L | ‖resid_pre‖ (block internals) |
| `attn_out = Attn(RMSNorm_in(h_L))` | attention reads a normalised copy and produces an update | ‖attn‖, ‖attn out‖ |
| `resid_mid = h_L + attn_out` | add attention's update | (not shown separately) |
| `x = RMSNorm_post(resid_mid)   # the actual MLP input` | normalise again for the MLP; every neuron reads this x | the Microscope's x |
| `gate = W_gate x ; up = W_up x ; a = silu(gate) * up` | all 3,072 neurons' gate, up and activation | gate-open, max \|activation\|, chips |
| `mlp_out = W_down a (+ b_down)` | each neuron adds a × w, all summed (Qwen has no bias) | ‖mlp‖, ‖MLP out‖ |
| `resid_post[L] = resid_mid + mlp_out` | add the MLP's update; this is the notepad for block L+1 | ‖h‖, ‖resid_post‖ |
| `logits = W_U RMSNorm_final(resid_post[last])` | after block 27: final norm, then one score per vocabulary entry | the prediction table |

**The key idea is the "+" signs.** Blocks never overwrite the notepad; they only add to it. That is why:
* each block's contribution can be measured separately (the four numbers per block);
* one neuron's contribution (a × w) is a well-defined piece you can remove or change (the Microscope);
* something written early can still be there, and still matter, at the end.

### 6.3 Provenance → "show reproducibility record"
Everything needed to reproduce the run exactly:

| Field | Meaning |
|---|---|
| model_id, model_revision | which model, and the exact checkpoint hash |
| model_type, dtype, quantization, device | architecture family, number precision, no compression, CPU/GPU |
| tokenizer_class, tokenizer_vocab_size | which tokenizer, and its 151,669 real tokens |
| torch_version, transformers_version | software versions; results can change slightly between versions |
| weights_modified, weight_edits | whether the Weight Editor changed the model (if true, results are for the edited model) |
| code_version (git_sha, dirty_worktree) | which version of NeuronLab's code ran, and whether it had uncommitted changes |
| input_token_ids | the exact token IDs, so the run doesn't depend on re-tokenizing |
| params, seed, mode, timestamp_utc | the request settings, random seed, mode and time |

### 6.4 Colour key (bottom of the middle column)
Summarises:
* the selected-token outline;
* the heat-map colours;
* the attention-map colours;
* the selected-block outline;
* orange/blue for positive/negative activations.

---

## Part 7 — Experiments to try (with what you should see)

1. **Watch the answer form.**
   * Click each token from left to right and read the prediction.
   * After `·in`, the model already says `·Paris` (0.64): it knows the answer before the sentence asks for it.
   * After `·the`, it says `·city` (0.32).
2. **See the sink being created.**
   * Heat map, **max |activation|**: the cell L2 × `0:The` is 3,658.
   * Click it, and the chips show `n55 +3658`.
   * Try another prompt; n55 fires on its first token again.
3. **Find the subject-fetching heads.**
   * Select the last token, set layer 20, tick **capture attention pattern**, and set head 13.
   * In the last row, most weight is on `iff` and `el`.
   * Then try head 2: everything is on `The` (parked).
4. **Find neurons behind the answer.**
   * Last token; click blocks 21, 22, 23 and hover the top chips.
   * Block 21 n437 and block 23 n2252 read France/Paris. Click one to open it in the Microscope.
5. **Compare prompts.**
   * Run `The Colosseum is located in the city of`. The prediction becomes `·Rome` (p 0.95; measured).
   * The heat map's general shape stays the same, but the late-block chips change.
6. **See why sizes don't add.** Click Block 27. In the internals, ‖resid_pre‖ is 550.8; ‖attn out‖ + ‖mlp out‖ =
   93.6 + 268.6 = 362; yet ‖h‖ after the block is 440.0, *smaller*. The updates partly cancel the existing notepad.

---

## Part 8 — Common confusions

| Question | Answer |
|---|---|
| I clicked a block and the prediction didn't change. | Correct: the prediction is the model's output after *all* blocks, which doesn't depend on which block you inspect. Clicking only chooses what to display. To change the output, edit a neuron in the Microscope or weights in the Weight Editor. |
| Why do the block numbers change when I click a token? | They are reported **at the selected token**. Each token has its own notepad, so each has its own sizes. |
| Why is the first column so bright? | The attention sink (5.4). It's normal, and every transformer of this kind has one. |
| Is a big ‖mlp‖ good or bad? | Neither. It only means a large update. Whether it helps the answer is tested by intervening (Microscope, Recall Lab). |
| Why is "Eiffel" three tokens? | Rare words are split into common pieces so the vocabulary stays finite. |
| Why does the table show 15 tokens if there are 151,669? | Only the top 15 are shown; the rest have tiny probabilities. |
| Some top tokens are word pieces (`·L`, `·Vers`). | The model predicts one token at a time. `·Vers` would be followed by `ailles`. |
| The numbers differ slightly from this document. | Check the model (Qwen3-0.6B), dtype (float32) and the WEIGHTS MODIFIED banner. bfloat16 or a GPU can change the last digits. |

## Glossary

| Term | Meaning |
|---|---|
| forward pass | one complete run of the model over the prompt |
| token / token ID | a piece of text / its number in the vocabulary |
| embedding (W_E) / unembedding (W_U) | the table turning IDs into starting notepads / notepads into logits (the same table here) |
| notepad / residual stream | the 1,024-number vector each token carries through the blocks |
| block / layer | one of 28 repeated units (attention + MLP) |
| resid_pre / resid_mid / resid_post | the notepad entering a block / after attention / after the MLP |
| RMSNorm | rescale a vector to a standard size, then multiply by learned gains γ |
| attention head | one of 16 parallel "lookers" per block |
| query / key / value | what a token looks for / what each token offers / what gets copied |
| attention weight | how much a token copies from another (each row sums to 1) |
| causal mask | a token can only attend to itself and earlier tokens |
| attention sink | the first token, where idle heads park their attention |
| MLP / neuron / activation | see the Microscope document |
| gate-open fraction | the share of a block's neurons with gate > 0 |
| ‖v‖ (norm) | the size (length) of a vector |
| logit / softmax / p | raw score / the function turning scores into probabilities / probability |
| log scale | colouring by powers of ten |
