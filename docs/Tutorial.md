# Beginner's Tutorial: LLM Interpretability and *Plato's Key*

This guide explains the main ideas behind Stanford Hazy Research's [**Plato's Key**](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). It uses plain English and links each concept to our code and to foundational papers.

---

## 1. The Main Idea

Take **two separate LLMs** — for example, **Qwen2.5-1.5B** (Alibaba) and **Granite-3.1-2B** (IBM):
- Different sizes (28 layers × 1536 width vs. 40 layers × 2048 width).
- Different tokenizers and vocabularies.
- Different training datasets and random seeds.

Ask Granite: `"The capital of Germany is"`. It answers **`"Berlin"`**.

Now do three steps:
1. Run Qwen on `"The capital of France is"` and copy **one vector** at the `"France"` token (about 30% deep in the network).
2. **Rotate and scale** that vector into Granite's coordinate space with one closed-form math formula. Do not train a neural network or update any weights.
3. Replace Granite's internal vector at the `"Germany"` token during its forward pass. Change nothing else.

Granite's answer changes from **`"Berlin"`** to **`"Paris"`**.

![Plato's Key Flow](diagrams/platos_key_flow.svg)

**Why this matters:** Separate LLMs learn a similar internal geometry of facts. Their coordinate spaces differ mostly by a rigid rotation and one scale factor.

---

## 2. Tokens and the Residual Stream

An LLM splits text into **tokens** (words or word pieces):

```text
Token index:    0        1          2         3           4
Tokens:       ["The", " capital", " of", " Germany",  " is"]
```

Each token becomes a vector of length `d` (the **hidden dimension**, such as `1536` in Qwen2.5-1.5B or `2048` in Granite-3.1-2B). At any layer `l`, the hidden state tensor has shape:

```text
hidden_states.shape == [batch_size, sequence_length, hidden_dim]
                       # example: [1, 5, 2048]
```

This stream of vectors from Layer 0 to the last layer is the **residual stream**:

```text
Layer 0  -->  [Attention + MLP add updates]  -->  Layer 1  -->  ...  -->  Layer L  -->  Next token
                                                                                        ("Berlin")
```

Every layer reads from the residual stream and adds its output back into the same `d`-dimensional space. Think of the residual stream as a shared whiteboard for the whole network.

- **Read more:**
  - [A Mathematical Framework for Transformer Circuits (Anthropic, 2021)](https://transformer-circuits.pub/2021/framework/index.html)
  - [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)

---

## 3. How LLMs Store Facts: MLPs as Key–Value Memories

Where does a Transformer store `"the capital of France is Paris"`? Interpretability research shows a clear 3-step circuit:

1. **Build the key (early-to-middle layers, ~20–35% depth):**
   Early attention layers combine all tokens of a subject (such as `"New"` + `" Zealand"`) onto the **last token of the subject**. That vector acts as a **lookup key** for the entity.
2. **Read the value from MLPs (middle layers):**
   Transformer MLP layers act like a **key–value memory** (or **Hebbian memory**) inside the model weights. When the `"France"` key enters the MLP, it activates France neurons and writes France's facts (`capital = Paris`, `language = French`) into the residual stream.
3. **Copy the answer (later attention layers):**
   Attention heads at the last prompt token (`" is"`) read the relation (`"The capital of ... is"`), look back at the subject token, and move `"Paris"` to the output position.

This explains the name **Plato's Key**. We do not swap the answer (`"Paris"`). We swap the **key** (`"France"`) early, and the recipient's own MLP weights retrieve `"Paris"`.

- **In our code:** [`src/platos_key/models.py`](../src/platos_key/models.py) (`find_subject_last_token_index`) uses character offsets to find the exact last token of each subject.
- **Read more:**
  - [Transformer Feed-Forward Layers Are Key-Value Memories (Geva et al., 2021)](https://arxiv.org/abs/2012.14913)
  - [Locating and Editing Factual Associations in GPT — ROME (Meng et al., 2022)](https://arxiv.org/abs/2202.05262)
  - [Linearity of Relation Decoding in Transformer LMs (Hernandez et al., 2023)](https://arxiv.org/abs/2304.14767)
  - [MLPs Are Hebbians (Stanford Hazy Research, Jul 2026)](https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians)

---

## 4. Activation Patching and PyTorch Forward Hooks

You can replace one internal vector during inference without changing model code or weights. Attach a **PyTorch forward hook** to one decoder layer:

```python
def swap_hook(module, module_input, module_output):
    hidden = module_output[0].clone()          # shape: [batch, seq_len, d]
    hidden[:, germany_token_idx, :] = y_hat    # replace ONLY the "Germany" vector
    return (hidden,) + module_output[1:]

handle = recipient.model.layers[9].register_forward_hook(swap_hook)
outputs = recipient(**inputs)                  # run normal forward pass
handle.remove()                                # remove hook after the pass
```

Researchers call this method **activation patching**. It tests **cause and effect**. If changing one vector flips `"Berlin"` to `"Paris"`, then that vector directly drives the model's factual recall.

- **In our code:** [`src/platos_key/swap.py`](../src/platos_key/swap.py) (`evaluate_swaps`) and [`scripts/demo_france_germany.py`](../scripts/demo_france_germany.py).
- **Read more:**
  - [Neel Nanda's Mechanistic Interpretability Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary)
  - [Towards Best Practices of Activation Patching in Language Models (Zhang & Nanda, 2024)](https://arxiv.org/abs/2309.16042)

---

## 5. The Platonic Representation Hypothesis (PRH)

Imagine two cameras that photograph the same 3D statue from different angles. The two images look different pixel by pixel, but both show the same 3D shape.

The **Platonic Representation Hypothesis** (Huh et al., ICML 2024) says neural networks behave the same way. When separate models train on large data from the same world, their internal spaces converge toward one shared structure.

Earlier work measured geometric similarity. *Plato's Key* tests **functional** interchange: can Model B run directly on Model A's rotated vectors?

- **Read more:**
  - [The Platonic Representation Hypothesis (Huh et al., 2024)](https://arxiv.org/abs/2405.07987)

---

## 6. Orthogonal Procrustes, Thin SVD, and Global Scale

You cannot paste Qwen's vector directly into Granite for two reasons:
1. **Different widths:** Qwen uses `1536` numbers, while Granite uses `2048`.
2. **Different axes and scale:** Random initialization gives each model its own rotation and vector magnitude.

Collect `N` shared training facts that both models recall. Then compute one rigid map in six steps:

```text
1. Subtract each model's training mean:
     Xc = X_donor - μ_A          # shape [N, d_A]
     Yc = Y_recipient - μ_B      # shape [N, d_B]

2. Compute the cross-covariance matrix:
     C = Xcᵀ @ Yc                # shape [d_A, d_B]

3. Run Thin SVD:
     U, Σ, Vᵀ = svd(C, full_matrices=False)

4. Build the orthogonal (or semi-orthogonal) rotation matrix:
     R = U @ Vᵀ                  # keeps lengths and angles intact

5. Compute one global Frobenius scale factor:
     s = ||Yc||_F / ||Xc||_F

6. Map any new donor key z_A into recipient space:
     z_hat_B = μ_B + s · (z_A - μ_A) @ R
```

### Why Rigid Procrustes (`47.8%`) Beats Least-Squares Scale (`25.3%`) and Ridge (`14.2%`)
1. **Less overfitting when `N ≈ d`:** A free matrix `W` has `1536 × 2048 = 3.1M` parameters. With `1,772` training facts, Ridge overfits noise. An orthogonal matrix `R` cannot stretch or shrink axes, so it generalizes cleanly (`93.0%` of self-swap).
2. **Correct vector magnitude:** Least-squares scaling shrinks predicted vectors toward zero when noise exists. Smaller vectors fail to fire the recipient's MLP memory neurons. Matching the recipient's Frobenius norm (`||Yc||_F / ||Xc||_F`) keeps the injected key at the right scale.

- **In our code:** [`src/platos_key/maps.py`](../src/platos_key/maps.py) (`fit_procrustes`, `fit_ridge`, `fit_whitened_rotation`).
- **Read more:**
  - [Orthogonal Procrustes Problem (Wikipedia)](https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem)
  - [Exploiting Similarities among Languages for Machine Translation (Mikolov et al., 2013)](https://arxiv.org/abs/1309.4168)
  - [VecMap Cross-Lingual Alignment (Artetxe et al.)](https://github.com/artetxem/vecmap)

---

## 7. Geometric Similarity (`mKNN`) vs. Functional Transfer

Many papers measure alignment with **Mutual k-Nearest Neighbors (`mKNN`)**:
1. For each entity, find its `k = 10` closest neighbors in Model A.
2. Find its `k = 10` closest neighbors in Model B.
3. Compute the average overlap between the two neighbor lists.

In *Plato's Key* and our [`docs/REFINEMENTS.md`](REFINEMENTS.md):
- At large scale (`N = 2000`), `mKNN` peaks in the **earliest layers (`L1 → L2`, ~3–5% depth)** because early layers share surface lexical similarity.
- Swapping keys at `L1 → L2` gets only **`3.6%` test transfer**, while **`L9 → L9` (~22–32% depth)** gets **`47.8%`** (`93.0%` of self-swap).
- **Rule for researchers:** Do not rely on similarity scores alone. Always test causal behavior with interventions.

---

## 8. Chaining, PCA Compression, and Dark Memories

1. **Rotation Chaining (`A → B → C`):**
   Multiply map `A → B` and map `B → C` (`W_AC = W_AB @ W_BC`) to get a direct map `A → C`. You never run Model B during inference. High retention shows that all three models share one common geometry.
2. **PCA Compression:**
   Project each model's keys onto the top `k` principal components (for example, `k = 256`) before Procrustes. Just `256` dimensions keep `94–105%` of full transfer accuracy and trim noisy tail singular directions.
3. **Dark Memories:**
   Sometimes a recipient model fails a direct prompt even though its weights store the fact. We check three tests on each miss (passing at least one marks it as a **dark memory**):
   - **3-shot test:** Add 3 examples of the same relation before the prompt.
   - **Paraphrase test:** Reword the prompt (for example, `"The capital of X is"` → `"X's capital city is"`).
   - **Rank-50 test:** Check if the true answer ranks #1 (by exact mean token log-probability) among up to 50 answers in the same relation.
   
   We then inject the **donor's rotated key for the same subject** into the direct prompt with no weight updates. On format-filtered dark memories, this unlocks **`35.8%`** on `Qwen → Granite` (`2.9×` random) and **`19.7%`** on `Granite → Qwen` (`4.1×` random; **`34.0%`** on strict wrong-entity misses). This shows recall can fail from a weak key, not a missing memory.

- **In our code:** [`src/platos_key/dark_memories.py`](../src/platos_key/dark_memories.py), [`scripts/run_phase3.py`](../scripts/run_phase3.py), and [`scripts/run_phase3_refined.py`](../scripts/run_phase3_refined.py).
- **Read more:**
  - [Inside-Out: Hidden Factual Knowledge in LLMs (Gekhman et al., 2025)](https://arxiv.org/abs/2503.15299)

---

## 9. Practical Engineering Tips for LLM Experiments

![System Pipeline Diagram](diagrams/system_pipeline.svg)

1. **Extract once, cache to disk:** Run each model once, save layer keys to `.safetensors` ([`src/platos_key/cache.py`](../src/platos_key/cache.py)), and free GPU memory. All linear algebra tests then run in seconds.
2. **Prevent data leakage:**
   - Split train, validation, and test sets **by subject** so `"France"` never appears in both train and test.
   - Remove facts where the answer appears inside the subject string (such as `"Ferrari F40"` → `"Ferrari"`).
3. **Use right-padding for forward hooks:** Right-padding keeps real token position IDs (`0, 1, 2, ...`) identical to `batch_size = 1`. Causal masking stops right pad tokens from changing earlier tokens. Switch to left-padding only for `.generate()`.
4. **Watch precision (`bfloat16` vs. `float16`):**
   - Apple Silicon and NVIDIA Ampere+ GPUs support native **`bfloat16`**.
   - Free Colab **Tesla T4 (SM 7.5)** uses **`float16`**, which has a smaller exponent range and lowers `granite-3.1-2b-base` recall relative to `bfloat16` on Apple Silicon (`41.2%` on M4 Pro). Always compute SVD and Procrustes math in **`float32`**.
5. **Use base models:** Pretrained base models complete `"The capital of Germany is"` directly. Chat models often add extra filler text.

---

## 10. Reading Order Through This Codebase

Read the files in this order:
1. [`src/platos_key/device.py`](../src/platos_key/device.py) — Device and precision selection for MPS and CUDA.
2. [`src/platos_key/models.py`](../src/platos_key/models.py) — Model loader and subject-token finder.
3. [`src/platos_key/data.py`](../src/platos_key/data.py) — Dataset cleaning, leakage removal, and subject splits.
4. [`src/platos_key/maps.py`](../src/platos_key/maps.py) — Procrustes SVD, baselines, PCA, chaining, and mKNN.
5. [`src/platos_key/swap.py`](../src/platos_key/swap.py) — Extraction hooks and activation-patching swap hooks.
6. [`scripts/demo_france_germany.py`](../scripts/demo_france_germany.py) — Live Figure 1 swap script.
7. [`src/platos_key/dark_memories.py`](../src/platos_key/dark_memories.py) — Three dark-memory checks and recovery test.
8. [`docs/REFINEMENTS.md`](REFINEMENTS.md) — Empirical follow-ups and ablations.

---

## Reference Links

### Core Papers and Blogs
- **Plato's Key (Stanford Hazy Research):** [hazyresearch.stanford.edu/blog/2026-11-25-platos-key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- **MLPs Are Hebbians (Hazy Research):** [hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians](https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians) | [GitHub](https://github.com/HazyResearch/hebbian-mlps)
- **The Platonic Representation Hypothesis (Huh et al., 2024):** [arxiv.org/abs/2405.07987](https://arxiv.org/abs/2405.07987)

### Mechanistic Interpretability Foundations
- **Transformer Feed-Forward Layers Are Key-Value Memories (Geva et al., 2021):** [arxiv.org/abs/2012.14913](https://arxiv.org/abs/2012.14913)
- **ROME: Locating and Editing Factual Associations in GPT (Meng et al., 2022):** [arxiv.org/abs/2202.05262](https://arxiv.org/abs/2202.05262)
- **Linearity of Relation Decoding in Transformer LMs (Hernandez et al., 2023):** [arxiv.org/abs/2304.14767](https://arxiv.org/abs/2304.14767)
- **A Mathematical Framework for Transformer Circuits (Anthropic, 2021):** [transformer-circuits.pub/2021/framework/index.html](https://transformer-circuits.pub/2021/framework/index.html)
- **ARENA Mechanistic Interpretability Course:** [arena-chapter1-transformer-interp.streamlit.app](https://arena-chapter1-transformer-interp.streamlit.app/)
- **TransformerLens Library:** [github.com/TransformerLensOrg/TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

### Math and Datasets
- **Orthogonal Procrustes Problem:** [en.wikipedia.org/wiki/Orthogonal_Procrustes_problem](https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem)
- **Wasserstein Procrustes (Grave et al., 2018):** [arxiv.org/abs/1805.11222](https://arxiv.org/abs/1805.11222)
- **CounterFact Tracing Dataset (Hugging Face):** [huggingface.co/datasets/NeelNanda/counterfact-tracing](https://huggingface.co/datasets/NeelNanda/counterfact-tracing)
