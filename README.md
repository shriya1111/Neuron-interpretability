# NeuronLab

An interactive research instrument for reproducing, testing and extending
[*Returning to the Neuron Basis for Interpretability, Part 1*](https://alignment.anthropic.com/2026/neuron-basis-theory/)
(Anthropic, 2026). Every number shown comes from a real forward pass of a real model. There are
no mock activations and no hard-coded probabilities.

**Primary model: `Qwen/Qwen3-0.6B`** (same family as the paper's Qwen3-8B/14B), with `Qwen/Qwen2.5-0.5B` as a
cross-check. Results are therefore *replications of the paper's methods on smaller models*, not reproductions of its
numbers. Llama-3.1-8B-Instruct remains supported if a GPU becomes available.

**Status:**
* Phases 1–2 are built and tested: neuron microscope, logit lens, neuron search, and the Type 1 polysemanticity
  experiment with matched random controls.
* The J-lens/J-share, Types 2/3, cross-layer steering and factual recall are planned in [`docs/PLAN.md`](docs/PLAN.md),
  and appear in the UI as clearly marked pages.

**Start with the guide: [`docs/guide/`](docs/guide/README.md)**, a running explanation of the maths, layers,
features and tests, plus a lab notebook of findings.

| Doc | Contents |
|---|---|
| [`docs/EXPLORER_EXPLAINED.md`](docs/EXPLORER_EXPLAINED.md) | **Model Explorer and heat map, explained**: architecture graph, block internals, attention map, every heat-map metric, prediction table |
| [`docs/MICROSCOPE_EXPLAINED.md`](docs/MICROSCOPE_EXPLAINED.md) | **Neuron Microscope, explained**: every button, chart and number on the page, with a worked example |
| [`docs/HOW_TO_TEST.md`](docs/HOW_TO_TEST.md) | **How to test every feature**: page-by-page walkthrough with exact inputs, expected results and sanity checks |
| [`docs/guide/`](docs/guide/README.md) | **Guide**: architecture, neuron maths, interventions, lenses, experiments, features, testing, lab notebook |
| [`docs/guide/10-atlas.md`](docs/guide/10-atlas.md), [`09-weight-editing.md`](docs/guide/09-weight-editing.md) | **Neuron Atlas** (per-neuron pages) and **Weight Editor** (prune/rewrite neurons, exact undo) |
| [`docs/TUTORING_REPORT.md`](docs/TUTORING_REPORT.md) | **Tutoring report**: step-by-step account of how the project was built, with commands, checks and pitfalls |
| [`docs/PLAN.md`](docs/PLAN.md) | Technical plan, with every implementation-relevant detail from the paper and Appendices A–D |
| [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md) | Automated correctness test results per phase |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | Differences from the paper, approximations, open issues |

## Hosted version (Modal)

`cloud/modal_web.py` deploys the backend (CPU, reading the Atlas, J-lens and census from the Modal volumes) and the
frontend, each at its own `*.modal.run` URL. An access key, stored as the Modal secret `neuronlab-access`, guards every
API call except `/health`; the frontend picks it up from `?key=` in the link. The backend runs as a single container
that scales to zero after 15 idle minutes, so the first request after a pause takes about a minute.

## Public demo

A separate public deployment, with no access key: **https://shriyae3--neuronlab-demo.us-east.modal.run**

* **Your own model state:** every visitor's weight edits and model choice apply only to their own copy of the model, and experiments are private.
* **Spending limits:** per visitor $0.25/day (also $0.75/day per network), all visitors $3/day and $25/month (estimated from server time).
  Experiments are capped at 10 minutes. A banner on every page shows the meters.
* **Deploy:** `NEURONLAB_DEPLOY=demo modal deploy cloud/modal_web.py`. Change the limits with the `NEURONLAB_DEMO_*` variables
  (see `backend/api/demo.py`), and set a workspace spending limit in Modal's billing settings as the hard cap.

## Try it yourself (local, ~15 minutes)

You need Python ≥ 3.10, Node ≥ 20, about 8 GB RAM and 6 GB disk. No GPU is required for Qwen3-0.6B.

**1. Get the code** (all work is on the `phase-1-neuron-microscope` branch):

```bash
git clone -b phase-1-neuron-microscope https://github.com/shriya1111/neuron-lens.git
```

```bash
cd neuron-lens
```

**2. Install the backend:**

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r backend/requirements.txt modal
```

**3. Download the precomputed data** (Atlas, J-lens, census) from the Modal account that made it:

```bash
modal token set --token-id <id> --token-secret <secret>
```

```bash
./scripts/fetch_data.sh
```

```bash
cd backend && python scripts/precompute_jlens_readouts.py && cd ..
```

**4. Start the backend.** The first start downloads Qwen3-0.6B (~1.5 GB):

```bash
cd backend && NEURONLAB_PRELOAD=Qwen/Qwen3-0.6B uvicorn main:app --port 8000
```

**5. In a second terminal, start the frontend:**

```bash
cd neuron-lens/frontend && npm install && npm run dev
```

**6. Open http://localhost:3000.**

Without step 3 everything still works except the Atlas, J-lens and J-share features, which say what's missing.

### What to try first

* **Neuron Atlas:** search `John`, open `L21 n29`, and compare its readout with what it actually fires on.
* **Neuron Atlas:** `L14 n2000`. The logit lens shows noise, the J-lens shows spells/magic; click **compute J-share**.
* **Vocabulary Lenses → J-share census:** our version of the paper's Figure 2.
* **Vocabulary Lenses → validate linear predictions:** three curves showing where the linear picture holds.
* **Neuron Microscope:** pick any neuron and token, drag the override slider, and watch the predictions change.
* **Weight Editor:** prune `L27 n81`, click **compare** (held-out perplexity rises about 1%), then **revert all**.
* **Polysemanticity Lab:** Type 1 with the default "John" contexts, Type 2 on `L14 n2000`, and the scanner on layers 18–22.
* **Learning / research** toggle (top right): learning mode adds explanations.

## What Phase 1 does

* **Model Explorer:** the actual loaded architecture, with dimensions read from the checkpoint:
  * tokenization with visible whitespace
  * a clickable block graph annotated with real residual, attention and MLP norms
  * a layer × token heatmap
  * block internals (q/k/v/o, gate/up/down shapes)
  * per-head attention patterns
  * next-token probabilities
* **Neuron Microscope** for any layer, neuron and token:
  * the actual normalized MLP input `x`, plus `g`, `u` and `w = down_proj.weight[:, i]`
  * `gate = g·x`, `up = u·x`, `silu`, signed activation `a` and contribution `a·w`, all recomputed
    in float64 and checked against the hooked values
  * gate-open vs. closed-gate leakage
  * an MLP reconstruction check `MLP_out = Σ a_i w_i (+ b)` with its error
  * a virtualized all-neurons × tokens grid
  * interventions: zero, reverse sign, scale, override slider, restore, on one token or all positions
  * baseline vs. modified forward passes kept separate, with full-vocabulary largest changes,
    tracked target tokens, KL, per-layer residual change, and integrity checks
* **Reproducibility:** every response includes the model ID and commit hash, dtype, device,
  library versions, code git SHA, input text and token IDs, parameters and a timestamp.

## Setup

### Backend (Python ≥ 3.10)

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r backend/requirements.txt
```

```bash
cd backend && NEURONLAB_PRELOAD=Qwen/Qwen3-0.6B uvicorn main:app --host 0.0.0.0 --port 8000
```

Environment variables:

| Variable | Purpose |
|---|---|
| `NEURONLAB_PRELOAD` | Model to load at startup (optional; you can also load from the UI) |
| `NEURONLAB_CORS_ORIGINS` | Comma-separated frontend origins (default `http://localhost:3000`) |
| `HF_TOKEN` | Needed for gated models (Llama-3.1-8B-Instruct: accept the license on Hugging Face first) |
| `HF_HUB_DISABLE_XET` | Set to `1` by default; uses plain HTTPS downloads |

### Frontend (Node ≥ 20)

```bash
cd frontend && npm install
```

```bash
npm run dev
```

Open http://localhost:3000. To use a remote GPU backend, click the backend URL in the header
bar and enter, for example, `http://<gpu-host>:8000`. Add the frontend origin to `NEURONLAB_CORS_ORIGINS`
on the backend.

### Tests

```bash
cd backend && pytest -v
```

The tests use tiny random Llama/Qwen2/Qwen3 models, plus the real Qwen3-0.6B when it is cached
(`NEURONLAB_TEST_MODEL=Qwen/Qwen2.5-0.5B` selects the cross-check model).

### Docker

```bash
docker compose up --build
```

For a CPU-only host, remove the `deploy:` block in `docker-compose.yml`. On a remote GPU, run only the
backend image:

```bash
docker run --gpus all -p 8000:8000 -e HF_TOKEN -v hf-cache:/root/.cache/huggingface neuronlab-backend
```

The Dockerfiles have not yet been built in CI. The development container had no Docker daemon.

## Models and compute

| Mode | Model | Memory (weights) | Hardware |
|---|---|---|---|
| **Primary** | Qwen3-0.6B | ~2.4 GB fp32 | CPU (forward pass < 1 s on 4 cores) |
| Cross-check | Qwen2.5-0.5B | ~2 GB fp32 | CPU |
| Optional, paper's model | meta-llama/Llama-3.1-8B-Instruct | ~16 GB bf16 | GPU ≥ 24 GB |

* **J-lens:** no published lens exists for Qwen3-0.6B or Qwen2.5-0.5B, so NeuronLab will fit its own (Phase 3).
  Measured cost on this 4-core CPU, unbatched: about 4–7 minutes per 128-token prompt. Batching will reduce that.
  About 100–200 prompts fit in a few CPU hours, or 1,000 prompts in under an hour on a free Kaggle/Colab GPU.
* **Published lenses:** Llama-3.1-8B-Instruct and Qwen3-8B have them (`neuronpedia/jacobian-lens`).

Supported architectures: Llama, Qwen2/2.5, Qwen3 (dense), Mistral, meaning any SwiGLU decoder whose
MLP is `down(silu(gate(x)) * up(x))`. The activation function is verified numerically at load time.

## How to reproduce the paper

Phase 2 provides the logit lens and the Type 1 experiment; Phases 3–6 add the rest (see `docs/PLAN.md` §2). Paper neuron IDs (e.g. Llama L28 n2760,
L20 n2287) are stored in `backend/models/registry.py`, and the backend refuses to use them with any other
checkpoint. A result is labelled a reproduction only when the checkpoint, dataset and sample sizes match
the paper. Everything else is labelled `exploratory`.
