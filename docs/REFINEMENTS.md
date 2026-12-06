# Phase 3 Refinements and Methodological Notes

This document compares our **Baseline Reproduction** ([`phase2_report__Qwen2.5-1.5B__to__granite-3.1-2b-base.json`](../artifacts/results/phase2_report__Qwen2.5-1.5B__to__granite-3.1-2b-base.json), [`phase3_report.json`](../artifacts/results/phase3_report.json)) with our **Refined Reproduction** ([`phase3_refined_report.json`](../artifacts/results/refinements/phase3_refined_report.json)).

[`scripts/run_phase3_refined.py`](../scripts/run_phase3_refined.py) builds these results from cached keys for three models:
- `Qwen/Qwen2.5-1.5B` (28 layers, `d = 1536`)
- `HuggingFaceTB/SmolLM2-1.7B` (24 layers, `d = 2048`)
- `ibm-granite/granite-3.1-2b-base` (40 layers, `d = 2048`)

All baseline Phase 2 and Phase 3 files stay in `artifacts/results/`. All refined files stay in `artifacts/results/refinements/`.

---

## Summary of Refinements

| Area | Baseline Reproduction | Refined Reproduction | Main Finding |
| :--- | :--- | :--- | :--- |
| **1. mKNN vs. Transfer** (`Qwen → Granite`) | Mean-centered mKNN on `val` (`N = 383`) peaked at `L21 → L30` (test `22.5%` vs `47.8%` best) | Tested uncentered and mean-centered mKNN at `N = 383` and `N = 2000`; measured test transfer at all 5 peaks | **Both centering and `N` change where mKNN peaks.** At `N = 2000`, uncentered mKNN peaks at `L1 → L2` (`3.6%` test transfer) and centered mKNN peaks at `L0 → L1` (`11.4%`). At `N = 383`, centered mKNN shifts too deep (`L21 → L30`, `22.5%`) and uncentered mKNN peaks at `L11 → L11` (`45.7%`). |
| **2. Dark Memories** (`Qwen → Granite`, `Granite → Qwen`) | Unfiltered misses held 33.4% `"__"` / `"______"` blanks on Qwen (`17.5%` Plato vs `8.4%` shuf / `6.2%` rand) and 8.5% format misses on Granite (`34.5%` vs `12.3%` / `12.6%`) | Removed blank, underscore, and punctuation misses; tested strict entity misses and pure `μ_B` mean ablation on both pairs | Removing format misses raises `Qwen → Granite` to **`35.8%`** (`+23.4 pp` over random `12.4%`) and `Granite → Qwen` to **`19.7%`** (**`4.1×`** random `4.8%`; **`34.0%`** on strict entity misses). Pure `μ_B` ablation (`13.0%`, `5.2%`) matches random rotation (`12.4%`, `4.8%`), isolating `27.7%` and `17.7%` Plato-only hits. |
| **3. 3-Model Chaining** (`SmolLM2` Hub Tuning) | Fixed `SmolLM2` at `L11` (picked as donor only); median was **`97.5%`**, while `Qwen → Smol → Granite` dropped to **`58.7%`** (`27.0%` vs `46.0%`) | Swept `SmolLM2` `L4..L10` as donor, recipient, and relay; tested `L10` (hub), `L7` (recipient), and `L5` (relay) | `SmolLM2-1.7B` has a sharp shift from `L6` to `L7`. `L5` (20.8%) is the best **relay**: `Qwen → Smol(L5) → Granite` jumps **`58.7% → 156.0%`** (`71.8%` vs `46.0%` direct). `L7` (29.2%) is the best **recipient** (`50.3%` from Qwen). `L10` (41.7%) maximizes 4-dir (`33.1%`) and 6-way (`28.8%`) val means. |
| **4. PCA Compression & Fig. 4b** | Dynamic `ylim(0, max(112, max_val + 10))` keeps `>100%` denoising peaks visible | Callout label marks **`105.3% (k=256)`** on `Qwen → Granite` | Keeping `k = 256` principal components beats full Procrustes on `Qwen → Granite` (`48.5%` vs `46.0%`, `105.3%`) and keeps `93.7%` on `Granite → Qwen` (`99.1%` at `k = 512`). |

---

## 1. Mean-Centered vs. Uncentered mKNN (and Sample Size `N`)

![3-Panel Functional Transfer vs Uncentered and Mean-Centered mKNN](../artifacts/results/refinements/fig_mknn_centered_vs_uncentered.png)

### Difference from Stanford's Blog
Stanford's blog reports that Mutual `k`-Nearest-Neighbor (mKNN, Huh et al. 2024) peaks in the first 5% of layers where transfer fails. In Phase 2 ([`src/platos_key/maps.py`](../src/platos_key/maps.py)), `compute_mknn` defaults to `center=True` and runs on the validation split (`N = 383`). Under those settings, mKNN peaked deep at `L21 → L30` (`0.5316`), which gave only `22.5%` test transfer.

### Empirical Test
We tested both **uncentered PRH mKNN** (`center=False`) and **mean-centered mKNN** (`center=True`, `k = 10`) on `Qwen2.5-1.5B → granite-3.1-2b-base`. We ran both at `N = 383` (validation split) and `N = 2000` (random sample from `9,370` facts). Then we measured held-out test transfer (`387` test swaps, full multi-token decode) at each peak:

| Selection Rule | Donor → Recipient Layer | Depth (%) | Val mKNN (Uncentered) | Val mKNN (Centered) | Held-Out Test Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Best Functional Transfer** (Baseline) | `L9 → L9` | `32.1% → 22.5%` | `0.503` | `0.461` | **`47.8%`** |
| **Uncentered mKNN Peak (`val`, `N=383`)** | `L11 → L11` | `39.3% → 27.5%` | **`0.521`** | `0.501` | **`45.7%`** |
| **Centered mKNN Peak (`val`, `N=383`)** | `L21 → L30` | `75.0% → 75.0%` | `0.516` | **`0.532`** | **`22.5%`** |
| **Centered mKNN Peak (`N=2000`)** | `L0 → L1` | `0.0% → 2.5%` | `0.332` | `0.450` (`0.439` at `N=2000`) | **`11.4%`** |
| **Uncentered PRH mKNN Peak (`N=2000`)** | `L1 → L2` | `3.6% → 5.0%` | `0.392` (`0.376` at `N=2000`) | `0.376` | **`3.6%`** |

### Conclusions
1. **Sample size drives the early-layer peak:** At `N = 383` (~24 facts per relation), `k = 10` spans coarse relation clusters, so mid-to-late semantic clusters dominate. At `N = 2000` (matching Stanford's scale), `k = 10` probes the top 0.5% local neighbors. Early lexical similarity dominates there, so **uncentered mKNN peaks at `L1 → L2`** (`3.6%` transfer) and **centered mKNN peaks at `L0 → L1`** (`11.4%` transfer).
2. **mKNN misses the causal peak at both scales:** Even on the validation split (`N = 383`), mean-centered mKNN overshoots to `L21 → L30` and loses `-25.3 pp` (`22.5%` vs `47.8%`), while uncentered mKNN overshoots to `L11 → L11` (`-2.1 pp`).

---

## 2. Dark Memories: Format Filter and Mean-Ablation Check

![Refined Fig. 5: Formatting-Filtered and Strict Entity-Miss Dark Memories](../artifacts/results/refinements/fig5_dark_memories_refined.png)

### Difference from Stanford's Blog
In baseline Phase 3, many `granite-3.1-2b-base → Qwen2.5-1.5B` misses had original predictions like `"__"` or `"______"`. Base Qwen treated completion prompts like fill-in-the-blank exam questions. Any hidden-state change broke underscore mode and raised control scores (`8.4%` shuffled, `6.2%` random).

### Two-Stage Filter
1. **Format-Miss Filter:** Remove misses where the recipient outputs an empty string, underscores (`"__"`, `"______"`), or pure punctuation. This removes **430 / 1,286 (33.4%)** of raw `Granite → Qwen` misses and **45 / 528 (8.5%)** of `Qwen → Granite` misses.
2. **Strict Entity-Miss Subset:** Also remove filler words (`"the"`, `"a"`, `"which"`, `"in"`, `"called"`). Every remaining miss is a wrong word or entity (for example, `"Arabic"` instead of `"French"`).

### Before vs. After Results

| Pair and Filter | Misses Checked | Dark Memories | Plato's Key | Shuffled Ctrl | Random Ctrl | Gain vs. Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen → Granite` — Baseline (unfiltered)** | 350 | 310 (88.6%) | `34.5%` (107) | `12.3%` | `12.6%` | `+21.9 pp` (2.7×) |
| **`Qwen → Granite` — Format-filtered** | 350 | 307 (87.7%) | **`35.8%`** (110) | `13.4%` (41) | `12.4%` (38) | **`+23.4 pp`** (2.9×) |
| **`Qwen → Granite` — Strict entity-miss** | — | 227 | **`36.1%`** (82) | `13.2%` (30) | `12.3%` (28) | **`+23.8 pp`** (2.9×) |
| **`Granite → Qwen` — Baseline (unfiltered)** | 350 | 274 (78.3%) | `17.5%` (48) | `8.4%` | `6.2%` | `+11.3 pp` (2.8×) |
| **`Granite → Qwen` — Format-filtered** | 350 | 249 (71.1%) | **`19.7%`** (49) | `8.8%` (22) | `4.8%` (12) | **`+14.9 pp`** (**4.1×**) |
| **`Granite → Qwen` — Strict entity-miss** | — | 97 | **`34.0%`** (33) | `14.4%` (14) | `9.3%` (9) | **`+24.7 pp`** (3.7×) |

### Real Entity-to-Entity Unlocks
- `Qwen → Granite`: *"The native language of Cyril Collard is"* (`"English"` → **`"French"`**); *"The native language of Allan Kardec is"* (`"Port"` → **`"French"`**); *"Art Farmer performs music in the genre of"* (`"country"` → **`"Jazz"`**); *"Bobbi Humphrey performs music in the genre of"* (`"pop"` → **`"jazz"`**).
- `Granite → Qwen`: *"The native language of Mehdi Nebbou is"* (`"Arabic"` → **`"French"`**); *"Danny Barker performs music in the genre of"* (`"rock"` → **`"jazz"`**); *"Zwiefalten is located in the country of"* (`"Switzerland"` → **`"Germany"`**); *"Ovada is located in the country of"* (`"Israel"` → **`"Italy"`**).

### Why Controls Stay Above Stanford's `1.1%`
We ran a **mean-ablation check** on both format-filtered pairs by replacing the last subject token at `L9` with the constant training mean `μ_B` (zero donor information):
- **`Granite → Qwen` (`n = 249`):** Pure `μ_B` ablation recovers **`5.2%`**, matching random rotation (**`4.8%`**). Plato's Key recovers **`19.7%`**, with **`44 / 249` (`17.7%`) Plato-only hits** that random rotation misses.
- **`Qwen → Granite` (`n = 307`):** Pure `μ_B` ablation recovers **`13.0%`**, matching random rotation (**`12.4%`**). Plato's Key recovers **`35.8%`**, with **`85 / 307` (`27.7%`) Plato-only hits** that random rotation misses.
- Random hits cluster on common relation priors (`French`, `English`, `jazz`, `India`, `Russian`). Ablating a bad last-token vector lets untouched earlier subject tokens and relation priors fall back to frequent answers.

---

## 3. Hub-Layer Selection in 3-Model Chaining

![Refined Fig. 4: Hub-Tuned Chaining and Dynamic-Y PCA Compression](../artifacts/results/refinements/fig4_chaining_and_pca_refined.png)

### Difference from Stanford's Blog
Stanford used one layer per model across 7B–9B models and reached `95%–107%` retention. In baseline Phase 3, `SmolLM2-1.7B` at `L11` (`45.8%` depth, picked as donor into Granite) reached a **`97.5%`** median across all 6 chains, while chains routing through `SmolLM2` dropped to `58.7%` and `43.2%`.

### Bidirectional Validation Sweep (`SmolLM2-1.7B`, `L4..L10`, 24 Layers)
We fixed `Qwen L9` and `Granite L9` and swept `SmolLM2` `L4..L10` across all roles:

| SmolLM2 Layer (Depth) | `Smol → Gran` (Donor) | `Smol → Qwen` (Donor) | `Qwen → Smol` (Recip) | `Gran → Smol` (Recip) | `Qwen → Smol → Gran` (Relay) | `Gran → Smol → Qwen` (Relay) | 4-Dir Mean | 6-Way Mean |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L4` (16.7%) | `16.5%` | `27.5%` | `4.5%` | `3.5%` | `66.0%` | `12.0%` | `13.0%` | `21.7%` |
| **`L5` (20.8%)** | `11.5%` | `21.5%` | `5.0%` | `4.0%` | **`68.5%`** | `12.0%` | `10.5%` | `20.4%` |
| `L6` (25.0%) | `9.0%` | `21.5%` | `5.0%` | `5.5%` | `68.0%` | **`15.0%`** | `10.2%` | `20.7%` |
| **`L7` (29.2%)** | `27.0%` | `32.0%` | **`48.0%`** | **`14.5%`** | `34.0%` | `10.0%` | `30.4%` | `27.6%` |
| `L8` (33.3%) | `26.5%` | `33.5%` | `41.0%` | `12.5%` | `31.5%` | `9.5%` | `28.4%` | `25.8%` |
| `L9` (37.5%) | `37.0%` | `42.0%` | `36.0%` | `9.5%` | `29.5%` | `10.0%` | `31.1%` | `27.3%` |
| **`L10` (41.7%, hub)** | **`38.0%`** | **`45.0%`** | `39.0%` | `10.5%` | `30.5%` | `9.5%` | **`33.1%`** | **`28.8%`** |

### Held-Out Test Results Across SmolLM2 Layer Roles (326 Test Swaps)

| Chain `A → B → C` | Baseline `L11` (% of direct) | Hub `L10` (% of direct) | Recipient `L7` (% of direct) | Relay `L5` (% of direct) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen → SmolLM2 → Granite`** | `58.7%` (`27.0%` vs `46.0%`) | `54.7%` (`25.2%` vs `46.0%`) | `70.7%` (`32.5%` vs `46.0%`) | **`156.0%`** (**`71.8%`** vs `46.0%`) |
| `SmolLM2 → Qwen → Granite` | **`105.2%`** (`37.4%` vs `35.6%`) | `101.8%` (`35.6%` vs `35.0%`) | `104.8%` (`27.0%` vs `25.8%`) | `95.3%` (`12.6%` vs `13.2%`) |
| `Granite → SmolLM2 → Qwen` | `43.2%` (`14.7%` vs `34.1%`) | `43.2%` (`14.7%` vs `34.1%`) | `46.8%` (`16.0%` vs `34.1%`) | **`47.7%`** (`16.3%` vs `34.1%`) |
| `SmolLM2 → Granite → Qwen` | **`97.4%`** (`46.3%` vs `47.5%`) | `94.6%` (`43.3%` vs `45.7%`) | `91.2%` (`31.6%` vs `34.7%`) | `96.1%` (`22.7%` vs `23.6%`) |
| `Qwen → Granite → SmolLM2` | **`97.5%`** (`36.2%` vs `37.1%`) | `86.3%` (`34.7%` vs `40.2%`) | `86.6%` (**`43.6%`** vs `50.3%`) | `88.2%` (`4.6%` vs `5.2%`) |
| `Granite → Qwen → SmolLM2` | **`131.6%`** (`15.3%` vs `11.7%`) | `112.1%` (`11.3%` vs `10.1%`) | `102.6%` (`12.0%` vs `11.7%`) | `107.7%` (`4.3%` vs `4.0%`) |
| **Median % of direct** | **`97.5%`** | **`90.4%`** | **`88.9%`** | **`95.7%`** |

### Conclusions
Small 1.7B models like `SmolLM2-1.7B` split roles across layers:
- **Relay (`L5`, 20.8%):** Holds a clean entity subspace. `Qwen → SmolLM2(L5) → Granite` jumps **`+44.8 pp`** (`27.0% → 71.8%`), beating direct `Qwen → Granite` (`46.0%`). At `L5`, `SmolLM2` does not yet read patched keys well (`Qwen → Smol = 5.2%`).
- **Recipient (`L7`, 29.2%):** Right after the `L6 → L7` shift, direct `Qwen → Smol` jumps to **`50.3%`**, and chains into `SmolLM2` keep `86.6%` and `102.6%` of direct accuracy.
- **Donor / Global Hub (`L10–L11`, 41.7%–45.8%):** Gives the highest outgoing donor accuracy (`Smol → Qwen = 47.5%`, `Smol → Granite = 35.6%`) and highest bidirectional validation score (`33.1%` at `L10`).

---

## 4. PCA Compression and Denoising

In our 3-way split, `N_train = 1,520` (`d_A = 1536`, `d_B = 2048`). Full-rank Procrustes still fits some noise in low-variance tail directions. Keeping the top `k` principal components (`fit_pca_procrustes`) cuts that tail noise:

| Model Pair | Full Rotation | `k=16` | `k=32` | `k=64` | `k=128` | `k=256` | `k=512` | `k=1024` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B → granite-3.1-2b-base`** | `46.0%` (100%) | `23.9%` (52.0%) | `35.9%` (78.0%) | `39.6%` (86.0%) | `46.6%` (**101.3%**) | **`48.5%` (105.3%)** | `46.9%` (**102.0%**) | `47.9%` (**104.0%**) |
| **`granite-3.1-2b-base → Qwen2.5-1.5B`** | `34.1%` (100%) | `14.7%` (43.2%) | `21.8%` (64.0%) | `27.0%` (79.3%) | `28.2%` (82.9%) | `31.9%` (93.7%) | **`33.7%` (99.1%)** | `33.4%` (98.2%) |

Refined Fig. 4b uses a dynamic y-axis (`ylim(0, max(112, max_val + 10))`) and labels the **`105.3% (k=256)`** peak clearly.

---

## Refined Files

- Script: [`scripts/run_phase3_refined.py`](../scripts/run_phase3_refined.py)
- JSON Report: [`artifacts/results/refinements/phase3_refined_report.json`](../artifacts/results/refinements/phase3_refined_report.json)
- 3-Panel mKNN Chart: [`artifacts/results/refinements/fig_mknn_centered_vs_uncentered.png`](../artifacts/results/refinements/fig_mknn_centered_vs_uncentered.png)
- Refined Fig. 4: [`artifacts/results/refinements/fig4_chaining_and_pca_refined.png`](../artifacts/results/refinements/fig4_chaining_and_pca_refined.png)
- Refined Fig. 5: [`artifacts/results/refinements/fig5_dark_memories_refined.png`](../artifacts/results/refinements/fig5_dark_memories_refined.png)
