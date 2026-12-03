# The Model Explorer and its heat map, explained piece by piece

The Model Explorer (`/explorer`) shows **one complete run of the model on your prompt**: every layer, every token, and
the final prediction. The Neuron Microscope zooms in on one neuron; the Explorer is the zoomed-out view of the whole
model.

All numbers below come from this example, which you can reproduce:

| Setting | Value |
|---|---|
| Model | Qwen3-0.6B |
| Prompt | `The Eiffel Tower is located in the city of` |
| Selected token | the last one, `·of` (position 10) |

`·` means a space.

If terms like *residual stream*, *neuron* or *activation* are new, read Part 1 of
[MICROSCOPE_EXPLAINED.md](MICROSCOPE_EXPLAINED.md) first. In short:
* every token carries a 1,024-number **notepad** (the residual stream);
* each of the 28 layers ("blocks") *adds* two things to it: what **attention** copies from earlier tokens, and what
  the **MLP** (3,072 neurons) computes;
* after the last block, the notepad at the last token is turned into probabilities for the next word.

---

## Part 1 — What "size" (‖·‖) means, because it is everywhere on this page

Most numbers on this page are **sizes of vectors**, written ‖v‖ (the "norm").
* A vector here is a list of 1,024 numbers.
* Its size is √(sum of squares), like the length of an arrow.

Sizes tell you *how much* something contributes, not *what* it says:
* **‖h‖ (or ‖resid_post‖)**: the size of the whole notepad after a block. It grows with depth, because every block adds
  to it.
* **‖attn‖ (‖attn out‖)**: the size of what attention added in that block.
* **‖mlp‖ (‖MLP out‖)**: the size of what the MLP added in that block.

A large ‖mlp‖ means the MLP wrote a lot at that token. To see *what* it wrote, use the Microscope, the Vocabulary
Lenses or the Atlas.

---

## Part 2 — Left column

### 2.1 Model panel
Same as on every page:
* the model name;
* **load**;
* type (`qwen3`);
* **28 × 3072** (layers × neurons per layer);
* **1024 / 16 (kv 8)** (notepad size / attention heads);
* tied embeddings;
* revision.

[MICROSCOPE_EXPLAINED.md](MICROSCOPE_EXPLAINED.md), Part 3.1, has every field.

### 2.2 Prompt + **run forward pass**
* Type text, then press **run forward pass**.
* It runs the model once on the prompt and records, at every block and every token:
  * the four sizes;
  * the share of neurons that are on;
  * the largest neuron activation;
  * the 10 strongest neurons at the selected token.
* "running…" shows while it computes. On CPU it takes about 0.25 s; on the hosted app the first run after a pause takes
  longer (start-up).
* Unlike the Microscope, the Explorer does **not** re-run while you type. Press the button.

### 2.3 Tokens (11) — click to select position
Your prompt cut into tokens:

`The · ·E · iff · el · ·Tower · ·is · ·located · ·in · ·the · ·city · ·of`

* "Eiffel" is split into three pieces (`·E`, `iff`, `el`). The model never sees whole words, only these pieces.
* **Click a token** to select it. The prediction panel, the block numbers and the block details then describe *that*
  position. This one re-runs the model, because the prediction is position-specific.
* The **outlined** token is the selected one.
* **Hover** a token for its ID number in the vocabulary and the tokenizer's raw piece.
* To see what the model predicts *after* the whole prompt, keep the **last** token selected.

### 2.4 Selection
| Control | What it does |
|---|---|
| **layer** box | Which block to inspect (0–27). Clicking a block in the graph or a heat-map cell sets it too. |
| **head** box | Which of the 16 attention heads to show in the attention map (0–15). Only matters when the checkbox is on. |
| **capture attention pattern of layer N** | Records where each token looks in that layer. It re-runs the model, because attention patterns are large and only collected on request. The map appears inside "Block N internals". |

---

## Part 3 — Middle column

### 3.1 Architecture (actual loaded model) — click a block
A flow diagram of the real model, read top to bottom and then column by column (blocks 0–9, 10–19, 20–27). It is built
from the loaded model itself, so its sizes are the real ones.

| Box | What it is | Example text in the box |
|---|---|---|
| **Tokenization** | text → token IDs | `11 tokens · selected pos 10` |
| **Token embedding** | looks up each token's starting notepad. The table has one row of 1,024 numbers per vocabulary entry. | `W_E 151936×1024` |
| **Block 0 … Block 27** | one layer each: attention, then MLP. The numbers are **at the selected token**. | Block 23: `‖h‖ 340.4 · ‖attn‖ 35.1 · ‖mlp‖ 90.0 · gate-open 22%` |
| **Final norm** | rescales the last notepad (RMSNorm with learned gains γ) | `Qwen3RMSNorm γ [1024]` |
| **Unembedding** | turns the notepad into a score for each of the 151,936 vocabulary entries. "Tied" = the same table as the embedding. | `W_U 151936×1024 (tied to W_E)` |
| **Next-token probabilities** | the scores turned into probabilities | `top: " Paris" p=0.912` |

How to read Block 23's numbers:
* `‖h‖ 340.4`: the notepad at `·of` has size 340 after block 23. It was 18.9 after block 5 and 164.7 after block 20, so
  the notepad grows as blocks add to it.
* `‖attn‖ 35.1`: attention in block 23 added a vector of size 35.
* `‖mlp‖ 90.0`: the MLP added a vector of size 90, so here the MLP wrote more than attention. Neuron n2252 alone wrote
  51 of that (see the Microscope).
* `gate-open 22%`: 22% of block 23's 3,072 neurons (about 670) are switched on at this token. The rest are off.

**Clicking a block:**
* the block gets a thick outline and "▶ Block N (selected)";
* the page scrolls to **Block N internals**, just below the graph;
* no new run is needed, because every block was computed in the single forward pass, so the prediction on the right
  stays the same.

**Controls** (bottom-left of the graph): + / − zoom, and ⤢ fits the whole graph back in view. Drag the background to
pan.

### 3.2 Block N internals at position t
The details of the selected block at the selected token. Example: **Block 23 at position 10 (" of")**.

**Attention (left half)**

| Field | Value | Meaning |
|---|---|---|
| input | `RMSNorm_in(resid_pre)` | Attention reads a normalised copy of the notepad. |
| q / k / v / o | `2048×1024 / 1024×1024 / 1024×1024 / 1024×2048` | The four weight matrices. **q** (query: what am I looking for?), **k** (key: what do I contain?), **v** (value: what do I pass on?), **o** (output: mix the heads back into the notepad). The numbers are their shapes. |
| heads / kv heads / head_dim | `16 / 8 / 128` | 16 heads look in parallel, each with 128-number queries. Pairs of heads share keys/values (8), which saves memory. |
| qkv bias / qk-norm | `false / true` | No bias terms; queries and keys are normalised (a Qwen3 feature). |
| ‖resid_pre‖ → ‖attn_out‖ | `295.45 → 35.05` | The notepad entering block 23 has size 295, and attention adds a vector of size 35 to it. |

**MLP (SwiGLU) (right half)**

| Field | Value | Meaning |
|---|---|---|
| x | `RMSNorm_post(resid_mid)` | The MLP reads a normalised copy of the notepad *after* attention has added its part. |
| W_gate / W_up / W_down | `3072×1024 / 3072×1024 / 1024×3072` | One row of W_gate and W_up per neuron (g and u), and one column of W_down per neuron (w). |
| a | `silu(W_gate x) ⊙ (W_up x)` | Every neuron's activation at once: ⊙ multiplies element by element. "SwiGLU" is this gate × up design. |
| bias | `false` | No bias terms. |
| ‖mlp_out‖ / gate-open | `90.03 / 21.9%` | The size of what the MLP adds, and the share of neurons that are on. |

**"Neurons in this block with the largest |activation| at this token"**
* These chips are the 10 neurons that fire hardest here. The number is the activation a: orange = positive, blue =
  negative.
* Block 23: `n2252 −47.97`, `n1996 −30.14`, `n862 −18.53`, `n134 −17.31`, `n3 +16.36`, …
* **Hover** a chip for that neuron's Atlas card (what it writes, where it fires). **Click** it to open it in the
  Neuron Microscope.
* This is the easiest way to find which neurons matter for a prediction.

**Attention map** (only when "capture attention pattern" is ticked)
* A grid with **rows = the token doing the looking (query)** and **columns = the token being looked at (key)**.
* The colour is the attention weight: white 0 → dark blue 1. Each row adds up to 1.
* The upper-right triangle is always white, because a token can only look at itself and earlier tokens.
* Change the **head** box to see the other 15 heads.

Example: layer 20, last row (what `·of` looks at):

| Head | Looks mostly at | Reading |
|---|---|---|
| 2, 3, 8, 10, 14, 15 | `The` (0.92–0.99) | "Resting" on the first token: the attention sink (see Part 4). These heads have nothing to fetch here. |
| **13** | `iff` 0.51, `el` 0.36 | **Looks back at "Eiffel"**: this is how the subject reaches the last token. |
| **12** | `iff` 0.31, `The` 0.27, `el` 0.27 | Also fetches "Eiffel". |
| 0, 1 | `The` ~0.5, `·city` 0.3–0.4 | Fetch "city". |

This matches the Factual Recall Lab: by layer ~16–20 the information about the subject has moved from the "Eiffel"
tokens to the last position.

### 3.3 Layer × token — the heat map
The whole forward pass in one picture: **rows = blocks (L0 at the top → L27 at the bottom)** and **columns = tokens**
(`0:The` … `10:·of`). Each cell is one number for that block at that token. Colour runs from dark purple = small, through
teal, to yellow = large. Hover a cell for its exact value.

**The dropdown chooses what each cell shows**, with typical values from our example:

| Metric | What the cell is | Typical | Extremes in our run |
|---|---|---|---|
| **‖MLP out‖** (default) | size of what the MLP added at that block and token | 4–10 in early blocks, 50–120 in L20–23, 200–300 in L27 | `0:The` at L2 = **6,590**, and at L27 = 5,039 |
| **‖attn out‖** | size of what attention added | 3–15 early, 25–45 at L20, 50–120 at L27 | `3:el` at L27 = 122 |
| **‖resid_post‖** | size of the whole notepad after the block | grows steadily: ~9 (L0) → ~20 (L5) → ~40 (L10) → ~175 (L20) → ~340 (L23) → ~450 (L27) | `0:The` stays **~6,590** from L2 to L26 |
| **gate-open fraction** | share of the block's 3,072 neurons that are on (0–1) | 0.05 (L1) to 0.45 (L15) | `0:The` at L5 = **0.93** (almost every neuron on) |
| **max \|activation\|** | the single strongest neuron's \|a\| at that block and token | 1–10 early, 10–60 in L20–23, 120–220 at L27 | `0:The` at L2 = **3,658** (one neuron) |

**log color** (checkbox, on by default) colours by log10 of the value: each step of the scale is ×10.
* It's on because a few cells (the first token) are about 1,000× bigger than the rest. On a plain scale everything else
  would be the same dark purple.
* The colour bar's numbers are then powers of ten: 1 = 10, 2 = 100, 3 = 1,000.
* Hovering always shows the real (un-logged) value.

**Click a cell** to select that block *and* that token. The page scrolls to that block's internals.

**Patterns you can see in the heat map:**
1. **The bright first column (`0:The`): an attention sink.**
   * At block 2, one neuron fires at about 3,658 on the first token and makes the notepad there about 500× larger than
     elsewhere (6,590 vs ~13).
   * Many attention heads then "park" their attention on that token when they have nothing useful to fetch (see heads
     2, 3, 8, … above).
   * This is a known feature of transformers, not a bug in the app, and it's why the log scale is the default.
2. **Values grow down the rows.** Later blocks write bigger updates, and the notepad keeps growing. The last block
   (L27) writes the most, because it prepares the final prediction.
3. **Some cells stand out within a row.**
   * At L10, `·E` (‖mlp‖ 44, max \|a\| 64) and `·the` (30, 43) stand out: the model is doing extra work at those
     tokens.
   * At L23, `iff` has ‖mlp‖ 118 and `·of` 90.

### 3.4 Colour key (bottom)
Explains the selected-token outline, the heat-map colours (purple → yellow), the attention-map colours (white → dark
blue), the selected block's outline, and orange/blue for positive/negative activations.

---

## Part 4 — Right column

### 4.1 Next-token prediction at position 10
What the model predicts comes **after** the selected token, from the real full model. It is not an approximation like
the lenses.

| Column | Meaning | Example (#1) |
|---|---|---|
| # | rank (1 = most likely) | 1 |
| token | the candidate next token | `·Paris` |
| id | its number in the vocabulary | 12095 |
| logit | its raw score before softmax. Higher is better; only differences between tokens matter. | 18.943 |
| p | its probability (all 151,936 add up to 1) | **0.9119** |

The rest of our top 15: `·New` 0.005, `·the` 0.005, `·Chicago` 0.005, `·Saint` 0.004, … `·Lyon` 0.003, `·France` 0.002.

The model is 91% sure of Paris; the alternatives are mostly other cities, and the first pieces of city names ("New" →
New York, "Saint" → Saint-…).

* **Why a logit gap of ~5 means ~180× more likely:** p ∝ e^logit, and e^(18.94 − 13.75) ≈ 180.
* **forward 0.253 s**: how long the run took.
* Click an earlier token to see what the model predicts there instead. For example, after `·the` the top guesses are
  different, because the sentence isn't finished.

### 4.2 Dataflow (per block)
The exact equations each block runs, in order. `h_L` is the notepad entering block L.

| Line | Plain words |
|---|---|
| `resid_pre[L] = h_L` | the notepad entering the block |
| `attn_out = Attn(RMSNorm_in(h_L))` | attention reads a normalised copy and produces an update |
| `resid_mid = h_L + attn_out` | add attention's update to the notepad |
| `x = RMSNorm_post(resid_mid)   # the actual MLP input` | normalise again for the MLP; this x is what every neuron reads |
| `gate = W_gate x ; up = W_up x ; a = silu(gate) * up` | every neuron's gate, up and activation (Part 1 of the Microscope doc) |
| `mlp_out = W_down a (+ b_down)` | each neuron adds a × its output vector w; all are summed (Qwen has no bias b) |
| `resid_post[L] = resid_mid + mlp_out` | add the MLP's update; this is h for the next block |
| `logits = W_U RMSNorm_final(resid_post[last])` | after the last block: normalise and score every vocabulary entry |

The key idea is the **"+" signs**: blocks never overwrite the notepad, they only add to it. That is why one neuron's
contribution (a × w) can be studied on its own, and why it can travel to later layers.

### 4.3 Provenance — "show reproducibility record"
The full record needed to reproduce the run: model ID and exact revision, dtype, device, software versions, the exact
token IDs, the settings, the code version, and whether weights were modified.

---

## Part 5 — A 5-minute tour

1. Prompt `The Eiffel Tower is located in the city of`, then **run forward pass**. The right column shows `·Paris`
   0.912.
2. **Heat map, ‖MLP out‖:**
   * notice the bright first column (the sink) and how values grow toward the bottom;
   * untick **log color** to see why it's needed (everything goes dark except the sink), then tick it again.
3. **Click the cell at row L23, column `10:·of`.** You jump to Block 23 internals: ‖mlp_out‖ 90.03, gate-open 21.9%,
   with chips `n2252 −47.97`, `n1996 −30.14`, ….
4. **Hover `n2252`** to see what it writes (French · 巴黎 = Paris). **Click it** to open it in the Microscope.
5. Back in the Explorer: set layer **20**, tick **capture attention pattern**, and set head **13**. In the last row, `·of`
   looks mostly at `iff` and `el` ("Eiffel"). That is attention fetching the subject.
6. Click the token **`·the`** (position 8). The prediction changes to what the model expects after "…in the", and every
   block number now describes position 8.

## Glossary (Explorer-specific)

| Term | Meaning |
|---|---|
| forward pass | one complete run of the model over the prompt |
| block / layer | one of the 28 repeated units (attention + MLP) |
| ‖v‖ | the size (length) of a vector |
| resid_pre / resid_mid / resid_post | the notepad entering a block / after attention / after the MLP |
| attention head | one of 16 parallel "lookers" in each block; each decides which earlier tokens to copy from |
| query / key / value | what a token is looking for / what each token offers to be matched on / what gets copied |
| attention sink | a token, usually the first, where heads put their attention when they have nothing useful to fetch |
| gate-open fraction | the share of a block's neurons that are switched on at a token |
| logit | raw score for a candidate next token |
| log scale | colours by powers of ten, so that very large and small values are both visible |
| embedding / unembedding | the table turning tokens into notepads / notepads into token scores |
