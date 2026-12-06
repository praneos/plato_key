# Plato's Key — Open-Source Reproduction

This repository reproduces Stanford Hazy Research's [**Plato's Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau, and Ré, Nov 2026).

We test the code on two platforms:
- **Apple Silicon:** MacBook M4 Pro (24 GB, MPS `bfloat16`)
- **Google Colab:** Tesla T4 (16 GB, CUDA `float16`)

All experiments use ungated open-weight base models.

> **New to LLM research?** Read our beginner guide in [`docs/Tutorial.md`](docs/Tutorial.md). It explains residual streams, MLP memories, activation patching, Procrustes SVD, mKNN, and dark memories in plain steps.

> **Main result:** One closed-form rotation and one global scale let a frozen LLM use hidden states from a different LLM. You do not train weights or run gradient descent. When you swap a donor LLM's rotated `"France"` state into a recipient LLM's `"Germany"` state, `"The capital of Germany is"` changes from **`Berlin.`** to **`Paris.`**.

![Plato's Key Extract, Map, and Swap Flow](docs/diagrams/platos_key_flow.svg)

---

## How Plato's Key Works

First, collect hidden states at the **last token of each subject** (for example, `"France"` in `"The capital of France is"`). Extract these keys from donor model `A` at layer `l_A` and recipient model `B` at layer `l_B`. Use only shared facts that both models recall.

Next, compute the map in closed form:

```text
z_hat_B = μ_B + s · R · (z_A - μ_A)

where:
  μ_A, μ_B       = mean donor and recipient keys on training facts
  Z̃_A, Z̃_B       = centered key matrices (columns = training facts)
  Z̃_B · Z̃_Aᵀ     = U · Σ · Vᵀ              (thin SVD)
  R              = U · Vᵀ                  (orthogonal or semi-orthogonal rotation)
  s              = ||Z̃_B||_F / ||Z̃_A||_F   (global Frobenius spread scale)
```

- **Thin SVD** maps between different model widths (for example, `Qwen2.5-1.5B` `d = 1536` to `granite-3.1-2b-base` `d = 2048`).
- During a forward pass on `"The capital of Germany is"`, a PyTorch forward hook replaces **one vector only**: the residual stream at the `"Germany"` token at layer `l_B`. All model weights and all other tokens stay the same.

---

## System Design

We load one model at a time, extract candidate layer keys once, and save them to `.safetensors` files. All rotation, PCA, chaining, and mKNN tests then run in seconds from disk.

![System Pipeline Diagram](docs/diagrams/system_pipeline.svg)

---

## Reproduced Results

### 1. Live Figure 1 Demo (Held-Out Countries)
Donor: **`Qwen/Qwen2.5-1.5B`** (`L9/28`) → Recipient: **`ibm-granite/granite-3.1-2b-base`** (`L9/40`).  
We hold out France, Germany, Italy, Japan, and Spain from training so all 4 demo swaps are out-of-sample (`3/4` top-1 flips; `Japan → Italy` shifts `' Tok'` to #2):

```text
Recipient: 'The capital of Germany is'  (swap 'Germany' <- Qwen 'France')
  Original   : ' Berlin.'   (top-1: ' Ber' 0.77)
  After swap : ' Paris.'    (top-1: ' Par' 0.62)

Recipient: 'The capital of Italy is'    (swap 'Italy'   <- Qwen 'Japan')
  Original   : ' Rome.'     (top-1: ' R'   0.63)
  After swap : ' Rome.'     (top-1: ' R'   0.49, top-2: ' Tok' 0.05)

Recipient: 'The capital of Germany is'  (swap 'Germany' <- Qwen 'Spain')
  Original   : ' Berlin.'   (top-1: ' Ber' 0.77)
  After swap : ' Madrid.'   (top-1: ' Mad' 0.62)

Recipient: 'The capital of France is'   (swap 'France'  <- Qwen 'Italy')
  Original   : ' Paris.'    (top-1: ' Par' 0.59)
  After swap : ' Rome.'     (top-1: ' R'   0.62)
```

---

### 2. Phase 2 — Cross-Model Transfer, Layer Sweep, and Baselines (Fig. 2)
We use **16 single-hop relations** (`9,370` CounterFact and world capital facts after string-leakage removal). Both models recall `2,542` shared facts (`Qwen`: `32.8%`, `Granite`: `41.2%`). We split strictly by subject (`1,772` train, `383` val, `387` test) and evaluate all `387` held-out swaps with full multi-token greedy decode:

| Method (`Qwen2.5-1.5B → granite-3.1-2b-base`) | Held-Out Test Acc | Notes |
|---|---:|---|
| **Self-swap** (Granite own key at `L9`) | **51.4%** | Upper reference limit |
| **Plato's Key (Procrustes + Frobenius `s`)** | **47.8%** | **93.0% retention** of self-swap (blog: 60–93%) |
| Procrustes at uncentered mKNN layers (`L11→L11`, val `N=383`) | 45.7% | See [`docs/REFINEMENTS.md`](docs/REFINEMENTS.md) |
| Procrustes + least-squares `s` | 25.3% | Least-squares scale shrinks norms |
| Procrustes at centered mKNN layers (`L21→L30`, val `N=383`) | 22.5% | Deep centered mKNN misses causal peak |
| Ridge regression (rescaled) | 14.2% | Overfits even when `N_train ≈ d` |
| Ridge regression (unrescaled) | 11.1% | |
| Whitened rotation (VecMap-style) | 9.0% | |
| Control: random orthogonal rotation | 4.7% | |
| Procrustes at PRH uncentered mKNN (`L1→L2`, `N=2000`) | 3.6% | Large-N mKNN peaks in first 5% depth |
| Control: shuffled Procrustes | 1.8% | |

- **Best transfer layers:** Donor `L9/28` (**32.1% depth**) → Recipient `L9/40` (**22.5% depth**). This sits inside Stanford's **22–38%** depth window.

![Phase 2 Map Comparison](artifacts/results/fig_map_comparison__Qwen2.5-1.5B__to__granite-3.1-2b-base.png)

---

### 3. Apple M4 Pro (24 GB, `bf16`) vs. Google Colab Tesla T4 (16 GB, `fp16`)

| Metric (`Qwen2.5-1.5B → granite-3.1-2b-base`) | Apple M4 Pro (`bf16`) | Google Colab T4 (`fp16`)* | Notes |
|---|---:|---:|---|
| **Qwen2.5-1.5B (9.3k facts)** | 87.3s (`32.8%` recall) | **27.9s** (`33.5%` recall) | **~3.1× faster** on T4 Tensor Cores |
| **Granite-3.1-2B (9.3k facts)** | 247.4s (`41.2%` recall) | **101.0s** (`16.4%` recall) | **~2.4× faster** on T4; `fp16` lowers Granite recall |
| **Best swap layers** | `L9 (32%) → L9 (22%)` | `L8 (29%) → L10 (25%)` | Both fall in 22–38% depth window |
| **Self-swap limit** | `51.4%` | `44.0%` | Lower on T4 due to `fp16` range loss |
| **Plato's Key test accuracy** | **`47.8%`** | **`37.7%`** | |
| **Retention vs. self-swap** | **`93.0%`** | **`85.7%`** | High retention on both devices |
| **Live Fig. 1 swaps (held-out)** | **3/4 flips** | **3/3 flips** | `Paris`, `Madrid`, `Rome` flip on both |

\* The Colab T4 column and chart reflect an earlier T4 run taken before the short-token (`1–2` char BPE prefix) recall fix; the notebook now includes the updated prefix filter.

**Key Colab T4 fixes in the code:**
- `src/platos_key/device.py` checks `compute_capability >= 8` before it selects `bfloat16`. It uses `float16` on T4 (SM 7.5) and `bfloat16` on M4 Pro, L4, and A100.
- `src/platos_key/maps.py` and `notebooks/platos_key_colab.ipynb` run `torch.linalg.svd` on CUDA when a CUDA GPU exists. This speeds up layer sweeps by ~85× on Colab's 2-vCPU VM.

![Colab T4 Benchmark](artifacts/results/fig_colab_t4_benchmark.png)

---

### 4. Phase 3 — Chaining (`A → B → C`), PCA Compression, and Dark Memories (Figs. 4 & 5)
We add a third ungated model family: **`HuggingFaceTB/SmolLM2-1.7B`** (`d = 2048, 24L`, `33.1%` recall). All three models share `2,184` recalled facts (`1,520` train, `330` val, `334` test; `326` test swaps).

- **PCA Compression (Fig. 4b):**
  - `Qwen → Granite` (full `46.0%`): `k = 16` (`52.0%`), `k = 64` (`86.0%`), `k = 128` (`101.3%`), **`k = 256` (`105.3%`, `48.5%` vs `46.0%` full)**, `k = 512` (`102.0%`), `k = 1024` (`104.0%`).
  - `Granite → Qwen` (full `34.1%`): `k = 16` (`43.2%`), `k = 64` (`79.3%`), **`k = 256` (`93.7%`)**, **`k = 512` (`99.1%`)**, `k = 1024` (`98.2%`).
- **3-Model Chaining (Fig. 4a):**
  - Baseline (`Qwen L9`, `SmolLM2 L11`, `Granite L9`) median across all 6 chains: **`97.5%`** of direct (`SmolLM2 → Qwen → Granite` `105.2%`, `SmolLM2 → Granite → Qwen` `97.4%`, `Qwen → Granite → SmolLM2` `97.5%`, `Granite → Qwen → SmolLM2` `131.6%`).
  - With `SmolLM2` at relay layer `L5` (20.8% depth): **`Qwen → SmolLM2(L5) → Granite` jumps from `58.7%` (`27.0%`) to `156.0%` (`71.8%` vs `46.0%` direct)**.
- **Dark Memories Recovery (Fig. 5, exact multi-token rank-50 scoring):**
  - **`Qwen → Granite`:** Baseline (`310/350` dark) recovers **`34.5%`** (`107/310`) vs `12.3%` shuffled and `12.6%` random. Format-filtered (`307/350` dark) reaches **`35.8%`** (`+23.4 pp` over random `12.4%`, `2.9×`), and strict entity misses (`n = 227`) reach **`36.1%`**. Example unlocks: *Cyril Collard* (`English → French`), *Art Farmer* (`country → Jazz`), *Allan Kardec* (`Port → French`).
  - **`Granite → Qwen`:** Baseline (`274/350` dark) recovers **`17.5%`** (`48/274`) vs `8.4%` shuffled and `6.2%` random. Format-filtered (`249/350` dark) reaches **`19.7%`** (`+14.9 pp` over random `4.8%`, **`4.1×`**), and strict entity misses (`n = 97`) reach **`34.0%`** (`3.7×` random `9.3%`). Example unlocks: *Mehdi Nebbou* (`Arabic → French`), *Danny Barker* (`rock → jazz`), *Zwiefalten* (`Switzerland → Germany`).

---

## Refinements and Notes Beyond the Blog

Original Phase 2 and Phase 3 files stay in `artifacts/results/`. Refined experiments and charts live in `artifacts/results/refinements/`. Read **[`docs/REFINEMENTS.md`](docs/REFINEMENTS.md)** for full tables and details on four extensions:

1. **Uncentered vs. Mean-Centered mKNN and Sample Size (`N`):** At `N = 2000`, uncentered mKNN peaks at `L1 → L2` (**3.6%** test transfer, matching Stanford's 4.5%). At `N = 383`, centered mKNN shifts deep to `L21 → L30` (**22.5%**) and uncentered mKNN peaks at `L11 → L11` (**45.7%** vs **47.8%** optimal `L9 → L9`).
2. **Role-Specific Layers in Chaining:** `SmolLM2-1.7B` shows a sharp shift from `L6` to `L7`. `L5` (20.8%) works best as a **relay** (`Qwen → Smol(L5) → Granite` reaches **`156.0%`** of direct). `L7` (29.2%) works best as a **recipient** (`50.3%` from Qwen). `L10` (41.7%) maximizes 4-direction and 6-way validation means (`33.1%` / `28.8%`).
3. **Dark Memories Format Filter and Mean Ablation:** Removing `"____"` blanks lifts `Granite → Qwen` recovery to **`19.7%`** (`+14.9 pp` net over random `4.8%`; `34.0%` on strict entity misses) and `Qwen → Granite` to **`35.8%`** (`+23.4 pp` net over random `12.4%`). Pure `μ_B` mean ablation (`5.2%` on Qwen, `13.0%` on Granite) matches random rotation (`4.8%`, `12.4%`), isolating `17.7%` and `27.7%` Plato-only hits.
4. **PCA Denoising:** Keeping `256` principal components beats full-rank Procrustes on `Qwen → Granite` (`48.5%` vs `46.0%`, `105.3%` of full) while cutting tail noise.

![Refined Chaining and PCA](artifacts/results/refinements/fig4_chaining_and_pca_refined.png)

---

## Quickstart

### Apple Silicon (Local, `uv`)
Run these commands from the repository root:

```bash
# 1. Install Python 3.12 and packages
uv sync --python 3.12

# 2. Run Phase 2: cache keys, sweep layers, test baselines and mKNN
uv run python scripts/run_phase2.py \
  --donor Qwen/Qwen2.5-1.5B \
  --recipient ibm-granite/granite-3.1-2b-base \
  --max-per-relation 700 --batch-size 64

# 3. Run live Figure 1 France -> Germany demo (precomputed 6.3 MB safetensors map included; works without Step 2)
uv run python scripts/demo_france_germany.py \
  --map-ckpt artifacts/results/platos_key_map__Qwen2.5-1.5B__to__granite-3.1-2b-base.safetensors

# 4. Run Phase 3: 3-model chaining, PCA compression, and Dark Memories
uv run python scripts/run_phase3.py --max-per-relation 700 --batch-size 64

# 5. Run Phase 3 refinements (reuses cached keys, keeps baseline files; add --offline if cached locally)
uv run python scripts/run_phase3_refined.py --max-per-relation 700 --batch-size 64

# 6. Run fast CPU unit tests (no model download required)
uv run python -m unittest discover -s tests -v
```

### Google Colab (Tesla T4 / L4 / A100)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/praneos/plato_key/blob/main/notebooks/platos_key_colab.ipynb)

1. Open [`notebooks/platos_key_colab.ipynb`](notebooks/platos_key_colab.ipynb) in Google Colab.
2. Select a GPU runtime (T4 or higher).
3. Run all cells in order.

---

## Repository Structure

```text
├── src/platos_key/
│   ├── device.py          # Device and dtype rules for MPS, CUDA, and CPU
│   ├── models.py          # Frozen base LM loader and subject token finder
│   ├── data.py            # 16-relation dataset, leakage filter, subject splits
│   ├── maps.py            # Procrustes, Ridge, Whitened, PCA, Chaining, Controls, mKNN
│   ├── swap.py            # Batched key extraction, recall check, and swap hooks
│   ├── cache.py           # Disk cache in safetensors format
│   ├── dark_memories.py   # 3 dark-memory checks and same-subject recovery
│   └── plots.py           # Charts for Phase 2 and Phase 3
├── scripts/
│   ├── run_phase2.py
│   ├── demo_france_germany.py
│   ├── run_phase3.py
│   └── run_phase3_refined.py
├── notebooks/
│   └── platos_key_colab.ipynb
├── tests/
│   └── test_core.py       # Fast CPU unit tests for maps, splits, and filters
├── docs/
│   ├── Tutorial.md        # Beginner guide to LLM interpretability and Plato's Key
│   ├── REFINEMENTS.md     # Notes on refinements beyond the original blog
│   └── diagrams/          # SVG and Mermaid (.mmd) flow diagrams
└── artifacts/results/
    ├── phase2_report__*.json & fig_*.png       # Baseline Phase 2 outputs
    ├── phase3_report.json & fig4/fig5.png      # Baseline Phase 3 outputs
    ├── fig_colab_t4_benchmark.png              # Live Colab T4 chart
    └── refinements/                            # Refined Phase 3 outputs
```

## Credit and License
- Original research: Vivien Cheng, Jerry Liu, Morris Yau, and Chris Ré (Stanford Hazy Research), [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Nov 25, 2026).
- License: MIT License — see [`LICENSE`](LICENSE).
