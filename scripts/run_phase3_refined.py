"""Run Phase 3 refinements and write all new outputs to `artifacts/results/refinements/`.

Original Phase 2 and Phase 3 files stay untouched.

Refinements:
  1. Sweep SmolLM2-1.7B layers L4..L10 as donor, recipient, and relay, then test all 6 chains.
  2. Remove blank, underscore, and punctuation misses in Dark Memories; run mean ablation check.
  3. Compare uncentered vs. mean-centered mKNN at val N=243 and N=2000; plot 3-panel heatmaps.
  4. Use dynamic y-axis scaling on Fig. 4b so the 114.2% (k=512) peak stays visible.
"""

from __future__ import annotations

from collections import Counter
import os
import sys

# Force Hugging Face offline mode only when explicitly requested via --offline.
if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse
import json
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import torch

from platos_key.cache import (
    ModelExtractionCache,
    has_cache,
    load_extraction_cache,
    save_extraction_cache,
)
from platos_key.dark_memories import (
    evaluate_dark_memory_recovery,
    identify_dark_memories,
)
from platos_key.data import (
    build_within_relation_swap_pairs,
    load_factual_dataset,
    split_facts_by_subject,
)
from platos_key.device import clear_memory, get_device
from platos_key.maps import (
    chain_maps,
    compute_mknn,
    fit_pca_procrustes,
    fit_procrustes,
    fit_random_rotation,
    fit_shuffled_procrustes,
)
from platos_key.models import candidate_layer_indices, load_causal_lm
from platos_key.swap import (
    Fact,
    evaluate_direct_recall_and_extract_keys,
    evaluate_swaps,
)


# Lowercase generic filler/function tokens used for the secondary strict entity-only breakdown
FILLER_TOKENS: set[str] = {
    "the", "a", "an", "which", "what", "who", "where", "when", "why", "how",
    "in", "on", "of", "to", "for", "at", "by", "from", "with", "as",
    "is", "was", "are", "were", "be", "been", "being", "has", "have", "had",
    "called", "known", "named", "not", "also", "one", "very", "most", "more",
    "some", "that", "this", "it", "its", "they", "their", "he", "she", "his", "her",
    "and", "or", "but", "if", "no", "yes", "unknown", "none",
}


def is_formatting_miss(pred: str) -> bool:
    """Return True if a recipient miss is a blank, underscore fill-in-the-blank, or pure punctuation."""
    s = pred.strip()
    if not s:
        return True
    if not any(ch.isalnum() for ch in s):
        return True
    if "_" in s:
        return True
    return False


def is_strict_entity_miss(pred: str) -> bool:
    """Return True if a miss is neither a formatting quirk nor a generic function/filler token."""
    if is_formatting_miss(pred):
        return False
    return pred.strip().lower() not in FILLER_TOKENS


def extract_or_load_cache(
    model_id: str,
    facts: list[Fact],
    dataset_tag: str,
    cache_root: Path,
    device: torch.device,
    batch_size: int = 64,
) -> ModelExtractionCache:
    """Load cached keys from disk, or extract and save them if missing."""
    if has_cache(cache_root, model_id, dataset_tag):
        print(f"[cache hit] {model_id}")
        return load_extraction_cache(cache_root, model_id, dataset_tag)

    t0 = time.time()
    print(f"\n[cache miss -> extracting] {model_id} on {device} ...")
    loaded = load_causal_lm(model_id, device)
    layers = candidate_layer_indices(loaded.num_layers, include_early_for_mknn=True)
    recalled, preds, keys = evaluate_direct_recall_and_extract_keys(
        loaded, facts, layers, batch_size=batch_size, show_progress=True
    )
    print(
        f"  direct recall: {sum(recalled)}/{len(facts)} "
        f"({100.0 * sum(recalled) / len(facts):.1f}%) in {time.time() - t0:.1f}s"
    )
    cache = ModelExtractionCache(
        model_id=model_id,
        num_layers=loaded.num_layers,
        hidden_size=loaded.hidden_size,
        layer_indices=layers,
        fact_ids=[f.fact_id for f in facts],
        recalled=recalled,
        predictions=preds,
        keys_by_layer=keys,
    )
    save_extraction_cache(cache_root, dataset_tag, cache)
    del loaded
    clear_memory(device)
    return cache


def plot_mknn_three_panel(
    donor_layers: list[int],
    recipient_layers: list[int],
    donor_num_layers: int,
    recipient_num_layers: int,
    transfer_grid: np.ndarray,
    uncentered_mknn_grid: np.ndarray,
    centered_mknn_grid: np.ndarray,
    donor_name: str,
    recipient_name: str,
    test_accs: dict[str, float],
    uncentered_large_peak: tuple[int, int, float],
    centered_large_peak: tuple[int, int, float],
    val_n: int,
    out_path: Path,
) -> Path:
    """3-panel heatmap comparing Functional Transfer vs. Uncentered mKNN vs. Mean-Centered mKNN."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(20.6, 5.8), dpi=160)

    d_labels = [f"L{l}\n({int(100 * l / donor_num_layers)}%)" for l in donor_layers]
    r_labels = [f"L{l}\n({int(100 * l / recipient_num_layers)}%)" for l in recipient_layers]
    u_la_lg, u_lb_lg = uncentered_large_peak[0], uncentered_large_peak[1]
    c_la_lg, c_lb_lg = centered_large_peak[0], centered_large_peak[1]

    # Panel 1: Functional Transfer Accuracy
    ax = axes[0]
    im0 = ax.imshow(transfer_grid * 100.0, cmap="viridis", aspect="auto")
    bi, bj = np.unravel_index(np.argmax(transfer_grid), transfer_grid.shape)
    ax.set_title(
        f"Validation Transfer Accuracy (%)\nPeak: L{donor_layers[bi]} → L{recipient_layers[bj]} "
        f"(Test: {100 * test_accs['optimal_transfer']:.1f}%)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel(f"Recipient Layer ({recipient_name})", fontsize=9.5)
    ax.set_ylabel(f"Donor Layer ({donor_name})", fontsize=9.5)
    ax.set_xticks(range(len(r_labels)), r_labels, fontsize=6.4)
    ax.set_yticks(range(len(d_labels)), d_labels, fontsize=7.2)
    for i in range(transfer_grid.shape[0]):
        for j in range(transfer_grid.shape[1]):
            val = transfer_grid[i, j] * 100.0
            color = "white" if val < (transfer_grid.max() * 65.0) else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.8, color=color)
    ax.add_patch(
        plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor="#ff4d4f", lw=2.3)
    )
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03, label="Val Transfer Acc (%)")

    # Panel 2: Uncentered PRH-style mKNN
    ax = axes[1]
    im1 = ax.imshow(uncentered_mknn_grid, cmap="magma", aspect="auto")
    ui, uj = np.unravel_index(np.argmax(uncentered_mknn_grid), uncentered_mknn_grid.shape)
    ax.set_title(
        f"Uncentered mKNN (PRH-style, k=10, val N={val_n})\n"
        f"Val peak L{donor_layers[ui]}→L{recipient_layers[uj]} (Test: {100 * test_accs['uncentered_val_peak']:.1f}%) | "
        f"Large-N peak L{u_la_lg}→L{u_lb_lg} (Test: {100 * test_accs['uncentered_large_peak']:.1f}%)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax.set_xlabel(f"Recipient Layer ({recipient_name})", fontsize=9.5)
    ax.set_ylabel(f"Donor Layer ({donor_name})", fontsize=9.5)
    ax.set_xticks(range(len(r_labels)), r_labels, fontsize=6.4)
    ax.set_yticks(range(len(d_labels)), d_labels, fontsize=7.2)
    for i in range(uncentered_mknn_grid.shape[0]):
        for j in range(uncentered_mknn_grid.shape[1]):
            val = uncentered_mknn_grid[i, j]
            color = "white" if val < (uncentered_mknn_grid.max() * 0.65) else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.9, color=color)
    ax.add_patch(
        plt.Rectangle(
            (uj - 0.5, ui - 0.5), 1, 1, fill=False, edgecolor="#00e5ff", lw=2.3,
            label=f"Val peak L{donor_layers[ui]}→L{recipient_layers[uj]}",
        )
    )
    if u_la_lg in donor_layers and u_lb_lg in recipient_layers:
        e_i, e_j = donor_layers.index(u_la_lg), recipient_layers.index(u_lb_lg)
        ax.add_patch(
            plt.Rectangle(
                (e_j - 0.5, e_i - 0.5), 1, 1, fill=False, edgecolor="#ffd166", lw=2.1,
                linestyle="--", label=f"Large-N peak L{u_la_lg}→L{u_lb_lg}",
            )
        )
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03, label="Uncentered mKNN")

    # Panel 3: Mean-Centered mKNN
    ax = axes[2]
    im2 = ax.imshow(centered_mknn_grid, cmap="magma", aspect="auto")
    ci, cj = np.unravel_index(np.argmax(centered_mknn_grid), centered_mknn_grid.shape)
    ax.set_title(
        f"Mean-Centered mKNN (k=10, val N={val_n})\n"
        f"Val peak L{donor_layers[ci]}→L{recipient_layers[cj]} (Test: {100 * test_accs['centered_val_peak']:.1f}%) | "
        f"Large-N peak L{c_la_lg}→L{c_lb_lg} (Test: {100 * test_accs['centered_large_peak']:.1f}%)",
        fontsize=9.2,
        fontweight="bold",
    )
    ax.set_xlabel(f"Recipient Layer ({recipient_name})", fontsize=9.5)
    ax.set_ylabel(f"Donor Layer ({donor_name})", fontsize=9.5)
    ax.set_xticks(range(len(r_labels)), r_labels, fontsize=6.4)
    ax.set_yticks(range(len(d_labels)), d_labels, fontsize=7.2)
    for i in range(centered_mknn_grid.shape[0]):
        for j in range(centered_mknn_grid.shape[1]):
            val = centered_mknn_grid[i, j]
            color = "white" if val < (centered_mknn_grid.max() * 0.65) else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=5.9, color=color)
    ax.add_patch(
        plt.Rectangle(
            (cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor="#00e5ff", lw=2.3,
            label=f"Val peak L{donor_layers[ci]}→L{recipient_layers[cj]}",
        )
    )
    if c_la_lg in donor_layers and c_lb_lg in recipient_layers:
        e0_i, e0_j = donor_layers.index(c_la_lg), recipient_layers.index(c_lb_lg)
        ax.add_patch(
            plt.Rectangle(
                (e0_j - 0.5, e0_i - 0.5), 1, 1, fill=False, edgecolor="#ffd166", lw=2.1,
                linestyle="--", label=f"Large-N peak L{c_la_lg}→L{c_lb_lg}",
            )
        )
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03, label="Mean-Centered mKNN")

    fig.suptitle(
        f"Functional Transfer vs. Uncentered & Mean-Centered mKNN ({donor_name} → {recipient_name})",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pca_and_chaining_refined(
    pca_components: list[int],
    pca_rel_accs: dict[str, list[float]],
    chain_labels: list[str],
    chain_pct_of_direct: list[float],
    chain_direct_accs: list[float],
    chain_chained_accs: list[float],
    smol_layer: int,
    smol_num_layers: int,
    out_path: Path,
    baseline_smol_layer: int | None = None,
    baseline_pct_of_direct: list[float] | None = None,
    relay_l5_pct_of_direct: list[float] | None = None,
    relay_layer: int = 5,
    relay_top_direct_acc: float | None = None,
    relay_top_chained_acc: float | None = None,
    model_b_name: str = "SmolLM2",
) -> Path:
    """Refined Fig. 4a (hub-tuned vs baseline chaining + relay markers) & Fig. 4b (dynamic ylim PCA)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.6), dpi=160)

    # Panel A: Hub-tuned Chaining A -> B -> C vs Direct A -> C
    ax = axes[0]
    y = np.arange(len(chain_labels))[::-1]
    all_x = list(chain_pct_of_direct)
    if baseline_pct_of_direct:
        all_x.extend(baseline_pct_of_direct)
    if relay_l5_pct_of_direct:
        all_x.extend(relay_l5_pct_of_direct)
    max_pct = max(all_x) if all_x else 100.0

    ax.axvspan(95.0, max(110.0, max_pct + 8.0), color="#d8f3dc", alpha=0.50, label="≥95% retention")
    ax.axvline(100.0, color="#1b4332", linestyle="--", linewidth=1.2)

    base_tag = f"L{baseline_smol_layer}" if baseline_smol_layer is not None else "Base"
    if baseline_pct_of_direct is not None and len(baseline_pct_of_direct) == len(chain_labels):
        h = 0.34
        ax.barh(
            y + h / 2, baseline_pct_of_direct, height=h, color="#adb5bd",
            edgecolor="#333333", linewidth=0.6, label=f"Baseline ({model_b_name} {base_tag})",
        )
        bars = ax.barh(
            y - h / 2, chain_pct_of_direct, height=h, color="#2b9348",
            edgecolor="#1b4332", linewidth=0.7,
            label=f"Global Hub ({model_b_name} L{smol_layer})",
        )
        for bar, pct, d_acc, c_acc in zip(bars, chain_pct_of_direct, chain_direct_accs, chain_chained_accs):
            ax.text(
                pct + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}% ({100 * c_acc:.1f}% vs {100 * d_acc:.1f}%)",
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color="#1b4332",
            )
    else:
        colors = ["#2b9348" if p >= 95.0 else ("#52b788" if p >= 80.0 else "#95d5b2") for p in chain_pct_of_direct]
        bars = ax.barh(y, chain_pct_of_direct, color=colors, edgecolor="#222222", linewidth=0.7, height=0.55)
        for bar, pct, d_acc, c_acc in zip(bars, chain_pct_of_direct, chain_direct_accs, chain_chained_accs):
            ax.text(
                pct + 1.4,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}% ({100 * c_acc:.1f}% vs {100 * d_acc:.1f}%)",
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold",
            )

    if relay_l5_pct_of_direct is not None:
        # Place relay markers on the upper (baseline) row so they never overlap lower bar labels
        marker_y = y + 0.17 if baseline_pct_of_direct is not None else y
        ax.scatter(
            relay_l5_pct_of_direct,
            marker_y,
            marker="D",
            s=44,
            color="#e63946",
            edgecolor="#222222",
            linewidth=0.7,
            zorder=5,
            label=f"Relay-Optimal ({model_b_name} L{relay_layer})",
        )
        # Annotate the relay jump on index 0 (A -> B -> C)
        detail = ""
        if relay_top_chained_acc is not None and relay_top_direct_acc is not None:
            detail = f" ({100 * relay_top_chained_acc:.1f}% vs {100 * relay_top_direct_acc:.1f}%)"
        ax.annotate(
            f"L{relay_layer} relay: {relay_l5_pct_of_direct[0]:.1f}%{detail}",
            xy=(relay_l5_pct_of_direct[0], marker_y[0]),
            xytext=(relay_l5_pct_of_direct[0] + 6.0, marker_y[0]),
            fontsize=7.6,
            fontweight="bold",
            color="#c1121f",
            va="center",
        )

    ax.set_yticks(y, chain_labels, fontsize=8.4)
    ax.set_xlabel("Chained Accuracy as % of Direct Rotation", fontsize=10)
    ax.set_title(
        f"Refined Fig. 4a: Rotation Chaining ({base_tag} Baseline vs. L{smol_layer} Hub vs. L{relay_layer} Relay)",
        fontsize=10.3,
        fontweight="bold",
    )
    ax.set_xlim(0, max(180.0, max_pct + 58.0))
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.0,
        framealpha=0.95,
    )

    # Panel B: PCA compression with dynamic y-axis scaling (never clips >100% denoising peaks!)
    ax = axes[1]
    x_pos = np.arange(len(pca_components))
    palette = ["#2b9348", "#3a86ff", "#ff006e", "#fb5607"]
    all_vals: list[float] = []
    for idx, (pair_label, rels) in enumerate(pca_rel_accs.items()):
        all_vals.extend(rels)
        ax.plot(
            x_pos,
            rels,
            marker="o",
            linewidth=2.2,
            markersize=6.5,
            color=palette[idx % len(palette)],
            label=pair_label,
        )
        peak_i = int(np.argmax(rels))
        if rels[peak_i] > 102.0:
            ax.annotate(
                f"{rels[peak_i]:.1f}% (k={pca_components[peak_i]})",
                xy=(x_pos[peak_i], rels[peak_i]),
                xytext=(x_pos[peak_i] - 1.05, rels[peak_i] + 3.4),
                fontsize=8.3,
                fontweight="bold",
                color=palette[idx % len(palette)],
                arrowprops={"arrowstyle": "->", "color": palette[idx % len(palette)], "lw": 1.0},
            )
    ax.axhline(100.0, color="#495057", linestyle="--", linewidth=1.1, label="Full rotation (100%)")
    ax.set_xticks(x_pos, [str(k) for k in pca_components], fontsize=9)
    ax.set_xlabel("Top Principal Components Kept per Model", fontsize=10)
    ax.set_ylabel("Transfer Accuracy (% of Full Rotation)", fontsize=10)
    ax.set_title("Refined Fig. 4b: Low-Rank PCA Compression (Dynamic Y-Axis)", fontsize=10.5, fontweight="bold")
    max_val = max(all_vals) if all_vals else 100.0
    ax.set_ylim(0, max(112.0, max_val + 10.0))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dark_memories_refined(
    dark_records: list[dict],
    out_path: Path,
) -> Path:
    """Two-panel Fig. 5: (left) Formatting-filtered misses, (right) Strict entity-only misses."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=160)

    panels = [
        (
            axes[0],
            "Refined Fig. 5a: Formatting-Filtered Dark Memories\n(Excludes blank, underscores '__'/'______', punctuation)",
            "plato_recovery_pct",
            "shuffled_ctrl_pct",
            "random_ctrl_pct",
            lambda r: f"{r['pair']}\n({r['n_dark_memories']}/{r['n_misses_checked']} filtered misses = dark)",
        ),
        (
            axes[1],
            "Refined Fig. 5b: Strict Entity-Miss Subset\n(Also excludes filler words like 'the', 'a', 'which')",
            "strict_entity_subset.plato_recovery_pct",
            "strict_entity_subset.shuffled_ctrl_pct",
            "strict_entity_subset.random_ctrl_pct",
            lambda r: (
                f"{r['pair']}\n"
                f"(n={r['strict_entity_subset']['n_dark_memories']} entity-miss dark memories)"
            ),
        ),
    ]

    def _get(rec: dict, dotted: str) -> float:
        cur = rec
        for part in dotted.split("."):
            cur = cur[part]
        return float(cur)

    for ax, title, k_plato, k_shuf, k_rand, tick_fn in panels:
        x = np.arange(len(dark_records))
        w = 0.25
        p_vals = [_get(r, k_plato) for r in dark_records]
        s_vals = [_get(r, k_shuf) for r in dark_records]
        r_vals = [_get(r, k_rand) for r in dark_records]

        b1 = ax.bar(x - w, p_vals, width=w, label="Rotated donor key (Plato's Key)", color="#2b9348", edgecolor="#222")
        b2 = ax.bar(x, s_vals, width=w, label="Control: shuffled Procrustes", color="#adb5bd", edgecolor="#222")
        b3 = ax.bar(x + w, r_vals, width=w, label="Control: random rotation", color="#dee2e6", edgecolor="#222")

        ax.axhline(1.1, color="#d62828", linestyle=":", linewidth=1.2, label="Stanford control ceiling (1.1%)")
        ax.set_xticks(x, [tick_fn(r) for r in dark_records], fontsize=8.5)
        ax.set_ylabel("Dark Memories Recovered (%)", fontsize=10)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        top_val = max(p_vals + s_vals + r_vals + [10.0])
        ax.set_ylim(0, top_val * 1.32)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8.2, loc="upper right")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + top_val * 0.025,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold" if bars is b1 else "normal",
                )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato's Key Phase 3 Refinements")
    parser.add_argument("--model-a", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--model-b", default="HuggingFaceTB/SmolLM2-1.7B")
    parser.add_argument("--model-c", default="ibm-granite/granite-3.1-2b-base")
    parser.add_argument("--max-per-relation", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-swaps-p2", type=int, default=250)
    parser.add_argument("--test-swaps-p2", type=int, default=500)
    parser.add_argument("--test-swaps-p3", type=int, default=400)
    parser.add_argument("--max-dark-misses", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face offline mode using local caches only.",
    )
    args = parser.parse_args()

    t_start = time.time()
    device = get_device("auto")
    print(f"Using device: {device}")

    dataset_tag = f"cf16_m{args.max_per_relation}_s{args.seed}"
    cache_root = args.artifacts_dir / "cache"
    results_dir = args.artifacts_dir / "results"
    ref_dir = results_dir / "refinements"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & cached hidden states for all 3 models (extracting if missing)
    facts = load_factual_dataset(max_per_relation=args.max_per_relation, seed=args.seed)
    fact_id_to_idx = {f.fact_id: i for i, f in enumerate(facts)}

    caches: dict[str, ModelExtractionCache] = {
        mid: extract_or_load_cache(mid, facts, dataset_tag, cache_root, device, args.batch_size)
        for mid in [args.model_a, args.model_b, args.model_c]
    }
    short = {mid: mid.split("/")[-1] for mid in caches}

    # Load baseline reports read-only for before/after comparison when present
    p2_report_path = results_dir / f"phase2_report__{short[args.model_a]}__to__{short[args.model_c]}.json"
    p3_report_path = results_dir / "phase3_report.json"
    baseline_p2 = json.loads(p2_report_path.read_text()) if p2_report_path.exists() else {}
    baseline_p3 = json.loads(p3_report_path.read_text()) if p3_report_path.exists() else {}

    layer_a = int(
        baseline_p2.get(
            "best_donor_layer",
            min(caches[args.model_a].layer_indices, key=lambda l: abs(l / caches[args.model_a].num_layers - 0.30)),
        )
    )
    layer_c = int(
        baseline_p2.get(
            "best_recipient_layer",
            min(caches[args.model_c].layer_indices, key=lambda l: abs(l / caches[args.model_c].num_layers - 0.25)),
        )
    )
    baseline_smol_layer = baseline_p3.get("selected_layers", {}).get(short[args.model_b])
    smol_candidates = [l for l in range(4, 11) if l in caches[args.model_b].layer_indices]
    if not smol_candidates:
        smol_candidates = [
            l for l in caches[args.model_b].layer_indices
            if 0.15 <= l / caches[args.model_b].num_layers <= 0.45
        ]
    print(
        f"Canonical anchors: {short[args.model_a]}=L{layer_a}, {short[args.model_c]}=L{layer_c} | "
        f"{short[args.model_b]} hub candidates: {smol_candidates}"
    )

    # Build Phase 2 exact splits for Qwen -> Granite mKNN analysis
    shared_ac = [
        f for i, f in enumerate(facts)
        if caches[args.model_a].recalled[i] and caches[args.model_c].recalled[i]
    ]
    splits_ac = split_facts_by_subject(
        shared_ac,
        train_frac=0.70,
        val_frac=0.15,
        seed=args.seed,
        force_test_subjects={"France", "Germany", "Italy", "Japan", "Spain"},
    )
    p2_tr_idxs = [fact_id_to_idx[f.fact_id] for f in splits_ac.train]
    p2_val_idxs = [fact_id_to_idx[f.fact_id] for f in splits_ac.val]
    p2_val_pairs = build_within_relation_swap_pairs(splits_ac.val, max_pairs=args.val_swaps_p2, seed=args.seed)
    p2_test_pairs = build_within_relation_swap_pairs(splits_ac.test, max_pairs=args.test_swaps_p2, seed=args.seed + 1)
    p2_val_d_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in p2_val_pairs]
    p2_test_d_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in p2_test_pairs]

    # Build 3-way exact splits matching Phase 3
    shared_3 = [
        f for i, f in enumerate(facts)
        if all(caches[mid].recalled[i] for mid in [args.model_a, args.model_b, args.model_c])
    ]
    splits_3 = split_facts_by_subject(
        shared_3,
        train_frac=0.70,
        val_frac=0.15,
        seed=args.seed,
        force_test_subjects={"France", "Germany", "Italy", "Japan", "Spain"},
    )
    tr3_idxs = [fact_id_to_idx[f.fact_id] for f in splits_3.train]
    val3_pairs = build_within_relation_swap_pairs(splits_3.val, max_pairs=200, seed=args.seed)
    te3_pairs = build_within_relation_swap_pairs(splits_3.test, max_pairs=args.test_swaps_p3, seed=args.seed + 1)
    val3_d_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in val3_pairs]
    te3_d_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in te3_pairs]

    # =========================================================================
    # STEP 1 (CPU): Compute Uncentered vs Mean-Centered mKNN grids
    # =========================================================================
    print("\n" + "=" * 72)
    print("REFINEMENT (c): Computing Uncentered vs. Mean-Centered mKNN grids (CPU)")
    print("=" * 72)
    d_layers = caches[args.model_a].layer_indices
    r_layers = caches[args.model_c].layer_indices

    mknn_val_centered = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)
    mknn_val_uncentered = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)
    for i, la in enumerate(d_layers):
        xa_v = caches[args.model_a].keys_by_layer[la][p2_val_idxs]
        for j, lb in enumerate(r_layers):
            yb_v = caches[args.model_c].keys_by_layer[lb][p2_val_idxs]
            mknn_val_centered[i, j] = compute_mknn(xa_v, yb_v, k=10, center=True)
            mknn_val_uncentered[i, j] = compute_mknn(xa_v, yb_v, k=10, center=False)

    ci_v, cj_v = np.unravel_index(np.argmax(mknn_val_centered), mknn_val_centered.shape)
    ui_v, uj_v = np.unravel_index(np.argmax(mknn_val_uncentered), mknn_val_uncentered.shape)
    centered_val_peak = (d_layers[ci_v], r_layers[cj_v], float(mknn_val_centered[ci_v, cj_v]))
    uncentered_val_peak = (d_layers[ui_v], r_layers[uj_v], float(mknn_val_uncentered[ui_v, uj_v]))

    # Also compute large-N (up to N=2000 random facts from full benchmark) mKNN peaks
    rng_mknn = np.random.default_rng(args.seed)
    large_n_size = min(2000, len(facts))
    large_n_idxs = rng_mknn.choice(len(facts), size=large_n_size, replace=False).tolist()
    mknn_large_centered = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)
    mknn_large_uncentered = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)
    for i, la in enumerate(d_layers):
        xa_l = caches[args.model_a].keys_by_layer[la][large_n_idxs]
        for j, lb in enumerate(r_layers):
            yb_l = caches[args.model_c].keys_by_layer[lb][large_n_idxs]
            mknn_large_centered[i, j] = compute_mknn(xa_l, yb_l, k=10, center=True)
            mknn_large_uncentered[i, j] = compute_mknn(xa_l, yb_l, k=10, center=False)

    ci_l, cj_l = np.unravel_index(np.argmax(mknn_large_centered), mknn_large_centered.shape)
    ui_l, uj_l = np.unravel_index(np.argmax(mknn_large_uncentered), mknn_large_uncentered.shape)
    centered_large_peak = (d_layers[ci_l], r_layers[cj_l], float(mknn_large_centered[ci_l, cj_l]))
    uncentered_large_peak = (d_layers[ui_l], r_layers[uj_l], float(mknn_large_uncentered[ui_l, uj_l]))

    print(
        f"  Val (N={len(p2_val_idxs)}) Mean-Centered mKNN peak: L{centered_val_peak[0]} -> L{centered_val_peak[1]} "
        f"(score={centered_val_peak[2]:.4f})"
    )
    print(
        f"  Val (N={len(p2_val_idxs)}) Uncentered mKNN peak:    L{uncentered_val_peak[0]} -> L{uncentered_val_peak[1]} "
        f"(score={uncentered_val_peak[2]:.4f})"
    )
    print(
        f"  Large-N (N=2000) Mean-Centered mKNN peak: L{centered_large_peak[0]} -> L{centered_large_peak[1]} "
        f"(score={centered_large_peak[2]:.4f})"
    )
    print(
        f"  Large-N (N=2000) Uncentered mKNN peak:    L{uncentered_large_peak[0]} -> L{uncentered_large_peak[1]} "
        f"(score={uncentered_large_peak[2]:.4f})"
    )

    # Same sweep grid as Phase 2 (ensuring all peak layers are present)
    sweep_d_layers = [
        l for k, l in enumerate(d_layers)
        if l in {0, 1} or k % 2 == 0 or (0.20 <= l / caches[args.model_a].num_layers <= 0.42)
    ]
    sweep_r_layers = [
        l for k, l in enumerate(r_layers)
        if l in {0, 1} or k % 2 == 0 or (0.20 <= l / caches[args.model_c].num_layers <= 0.42)
    ]
    for la in {centered_val_peak[0], uncentered_val_peak[0], centered_large_peak[0], uncentered_large_peak[0]}:
        if la not in sweep_d_layers:
            sweep_d_layers = sorted(set(sweep_d_layers) | {la})
    for lb in {centered_val_peak[1], uncentered_val_peak[1], centered_large_peak[1], uncentered_large_peak[1]}:
        if lb not in sweep_r_layers:
            sweep_r_layers = sorted(set(sweep_r_layers) | {lb})

    sweep_mknn_u = np.zeros((len(sweep_d_layers), len(sweep_r_layers)), dtype=np.float32)
    sweep_mknn_c = np.zeros((len(sweep_d_layers), len(sweep_r_layers)), dtype=np.float32)
    sweep_transfer = np.zeros((len(sweep_d_layers), len(sweep_r_layers)), dtype=np.float32)
    for i, la in enumerate(sweep_d_layers):
        ii = d_layers.index(la)
        for j, lb in enumerate(sweep_r_layers):
            jj = r_layers.index(lb)
            sweep_mknn_u[i, j] = mknn_val_uncentered[ii, jj]
            sweep_mknn_c[i, j] = mknn_val_centered[ii, jj]

    # Storage for hub sweep, dark memories, PCA, and mKNN test evaluations
    hub_val_table: dict[int, dict[str, float]] = {l: {} for l in smol_candidates}
    dark_records: list[dict] = []
    pca_ks = [16, 32, 64, 128, 256, 512, 1024]
    pca_results: dict[str, dict[str, float]] = {}
    pca_rel_for_plot: dict[str, list[float]] = {}
    mknn_test_accs: dict[str, float] = {}

    def run_refined_dark_memories(
        src_id: str,
        recip_id: str,
        recip_loaded,
        l_s: int,
        l_r: int,
    ) -> dict:
        pair_lbl = f"{short[src_id]} → {short[recip_id]}"
        pair_shared = [
            f for i, f in enumerate(facts)
            if caches[src_id].recalled[i] and caches[recip_id].recalled[i]
        ]
        pair_splits = split_facts_by_subject(pair_shared, train_frac=0.80, val_frac=0.10, seed=args.seed)
        train_subjects = {f.subject.lower() for f in pair_splits.train}
        pair_tr_idxs = [fact_id_to_idx[f.fact_id] for f in pair_splits.train]

        raw_misses = []
        filtered_misses = []
        filtered_orig_preds = []
        n_fmt_dropped = 0
        for i, f in enumerate(facts):
            if (
                caches[src_id].recalled[i]
                and (not caches[recip_id].recalled[i])
                and (f.subject.lower() not in train_subjects)
            ):
                orig = caches[recip_id].predictions[i]
                raw_misses.append((f, orig))
                if is_formatting_miss(orig):
                    n_fmt_dropped += 1
                else:
                    filtered_misses.append(f)
                    filtered_orig_preds.append(orig)

        rng = np.random.default_rng(args.seed)
        if len(filtered_misses) > args.max_dark_misses:
            sel = sorted(
                rng.choice(len(filtered_misses), size=args.max_dark_misses, replace=False).tolist()
            )
            filtered_misses = [filtered_misses[idx] for idx in sel]
            filtered_orig_preds = [filtered_orig_preds[idx] for idx in sel]

        print(
            f"\n  [Refined Dark Memories] {pair_lbl}: total raw held-out misses={len(raw_misses)}, "
            f"formatting dropped={n_fmt_dropped} ({100.0 * n_fmt_dropped / max(1, len(raw_misses)):.1f}%), "
            f"checking {len(filtered_misses)} substantive misses..."
        )
        dm_items = identify_dark_memories(
            recipient=recip_loaded,
            miss_facts=filtered_misses,
            original_preds=filtered_orig_preds,
            train_facts=pair_splits.train,
            all_facts=facts,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        dark_only = [d for d in dm_items if d.is_dark_memory]
        n_3shot = sum(d.passed_3shot for d in dm_items)
        n_para = sum(d.passed_paraphrase for d in dm_items)
        n_r50 = sum(d.passed_rank50 for d in dm_items)

        xs_pair_tr = caches[src_id].keys_by_layer[l_s][pair_tr_idxs]
        yr_pair_tr = caches[recip_id].keys_by_layer[l_r][pair_tr_idxs]
        dark_idxs = [fact_id_to_idx[d.fact.fact_id] for d in dark_only]
        xs_dark = caches[src_id].keys_by_layer[l_s][dark_idxs]

        plato_map = fit_procrustes(xs_pair_tr, yr_pair_tr, scale_mode="frobenius")
        shuf_map = fit_shuffled_procrustes(xs_pair_tr, yr_pair_tr, seed=args.seed)
        rand_map = fit_random_rotation(xs_pair_tr, yr_pair_tr, seed=args.seed)

        rec_plato, preds_plato, hits_plato = evaluate_dark_memory_recovery(
            recip_loaded, dark_only, plato_map.transform(xs_dark), l_r, args.batch_size
        )
        rec_shuf, _, hits_shuf = evaluate_dark_memory_recovery(
            recip_loaded, dark_only, shuf_map.transform(xs_dark), l_r, args.batch_size
        )
        rec_rand, _, hits_rand = evaluate_dark_memory_recovery(
            recip_loaded, dark_only, rand_map.transform(xs_dark), l_r, args.batch_size
        )

        # Pure recipient-mean ablation (mu_B only, zero donor signal)
        mean_keys = plato_map.mu_b.unsqueeze(0).expand(len(dark_only), -1).contiguous()
        rec_mean, _, _ = evaluate_dark_memory_recovery(
            recip_loaded, dark_only, mean_keys, l_r, args.batch_size
        )
        plato_only_count = sum(1 for hp, hr in zip(hits_plato, hits_rand) if hp and not hr)
        rand_rel_counts = Counter(
            item.fact.relation_name for item, hr in zip(dark_only, hits_rand) if hr
        )
        rand_ans_counts = Counter(
            item.fact.answer for item, hr in zip(dark_only, hits_rand) if hr
        )
        ablation_diagnostic = {
            "mean_ablation_mu_b_pct": round(100.0 * rec_mean, 1),
            "random_rotation_pct": round(100.0 * rec_rand, 1),
            "plato_only_not_random_count": int(plato_only_count),
            "plato_only_not_random_pct": round(
                100.0 * plato_only_count / max(1, len(dark_only)), 1
            ),
            "random_hits_by_relation": dict(rand_rel_counts.most_common()),
            "random_hits_by_answer": dict(rand_ans_counts.most_common()),
        }

        # Secondary breakdown: strict entity-only misses (excluding generic function/filler words)
        strict_indices = [
            idx for idx, item in enumerate(dark_only) if is_strict_entity_miss(item.original_recipient_pred)
        ]
        n_strict = len(strict_indices)
        strict_plato = sum(hits_plato[i] for i in strict_indices)
        strict_shuf = sum(hits_shuf[i] for i in strict_indices)
        strict_rand = sum(hits_rand[i] for i in strict_indices)

        unlocked_examples = [
            {
                "prompt": item.fact.prompt,
                "subject": item.fact.subject,
                "true_answer": item.fact.answer,
                "recipient_original": item.original_recipient_pred.strip(),
                "recipient_after_donor_key": pred.strip(),
                "is_strict_entity_miss": is_strict_entity_miss(item.original_recipient_pred),
            }
            for item, pred, hit in zip(dark_only, preds_plato, hits_plato)
            if hit
        ]

        print(
            f"    Qualified dark memories (formatting-filtered): {len(dark_only)}/{len(dm_items)} "
            f"({100 * len(dark_only) / max(1, len(dm_items)):.1f}%) "
            f"[3-shot={n_3shot}, paraphrase={n_para}, rank50={n_r50}]"
        )
        print(
            f"    Recovery (formatting-filtered) -> Plato: {sum(hits_plato)}/{len(dark_only)} "
            f"({100 * rec_plato:.1f}%) | Shuffled: {100 * rec_shuf:.1f}% | Random: {100 * rec_rand:.1f}%"
        )
        if n_strict > 0:
            print(
                f"    Recovery (strict entity-only, n={n_strict}) -> Plato: {strict_plato}/{n_strict} "
                f"({100 * strict_plato / n_strict:.1f}%) | "
                f"Shuffled: {100 * strict_shuf / n_strict:.1f}% | "
                f"Random: {100 * strict_rand / n_strict:.1f}%"
            )

        return {
            "pair": pair_lbl,
            "total_raw_heldout_misses": len(raw_misses),
            "n_formatting_misses_dropped": n_fmt_dropped,
            "pct_formatting_misses_dropped": round(100.0 * n_fmt_dropped / max(1, len(raw_misses)), 1),
            "n_misses_checked": len(dm_items),
            "n_dark_memories": len(dark_only),
            "dark_pct_of_misses": round(100.0 * len(dark_only) / max(1, len(dm_items)), 1),
            "check_counts": {"3shot": n_3shot, "paraphrase": n_para, "rank50": n_r50},
            "plato_recovered_count": int(sum(hits_plato)),
            "plato_recovery_pct": round(100.0 * rec_plato, 1),
            "shuffled_ctrl_count": int(sum(hits_shuf)),
            "shuffled_ctrl_pct": round(100.0 * rec_shuf, 1),
            "random_ctrl_count": int(sum(hits_rand)),
            "random_ctrl_pct": round(100.0 * rec_rand, 1),
            "strict_entity_subset": {
                "n_dark_memories": n_strict,
                "plato_recovered_count": int(strict_plato),
                "plato_recovery_pct": round(100.0 * strict_plato / max(1, n_strict), 1),
                "shuffled_ctrl_count": int(strict_shuf),
                "shuffled_ctrl_pct": round(100.0 * strict_shuf / max(1, n_strict), 1),
                "random_ctrl_count": int(strict_rand),
                "random_ctrl_pct": round(100.0 * strict_rand / max(1, n_strict), 1),
            },
            "sample_unlocked": unlocked_examples[:20],
            "control_ablation_diagnostic": ablation_diagnostic,
        }

    # =========================================================================
    # STEP 2 (MPS): Load Granite (Model C)
    #   - Validation transfer sweep for 3-panel mKNN plot + held-out test at all mKNN peaks
    #   - Validation hub sweep: SmolLM2(l_B) -> Granite(L10) and Qwen -> SmolLM2(l_B) -> Granite
    #   - PCA compression Qwen -> Granite
    #   - Refined Dark Memories Qwen -> Granite
    # =========================================================================
    dev_tag = device.type.upper()
    print(f"\n{'=' * 72}\n[{dev_tag} Pass 1/5] Loading {short[args.model_c]}...\n{'=' * 72}")
    granite_loaded = load_causal_lm(args.model_c, device)

    # 2A. Validation transfer heatmap for 3-panel mKNN figure
    print(
        f"Running Phase 2 validation transfer grid ({len(sweep_d_layers)} x {len(sweep_r_layers)} pairs) "
        f"for 3-panel mKNN comparison..."
    )
    for i, la in enumerate(sweep_d_layers):
        xa_tr = caches[args.model_a].keys_by_layer[la][p2_tr_idxs]
        xa_va = caches[args.model_a].keys_by_layer[la][p2_val_d_idxs]
        for j, lb in enumerate(sweep_r_layers):
            yb_tr = caches[args.model_c].keys_by_layer[lb][p2_tr_idxs]
            m = fit_procrustes(xa_tr, yb_tr, scale_mode="frobenius")
            acc, _, _ = evaluate_swaps(
                granite_loaded, p2_val_pairs, m.transform(xa_va), lb,
                batch_size=args.batch_size, full_generation=False,
            )
            sweep_transfer[i, j] = acc

    # 2B. Held-out TEST transfer accuracy at every mKNN peak vs optimal transfer peak
    eval_points = {
        "optimal_transfer": (layer_a, layer_c),
        "centered_val_peak": (centered_val_peak[0], centered_val_peak[1]),
        "uncentered_val_peak": (uncentered_val_peak[0], uncentered_val_peak[1]),
        "uncentered_large_peak": (uncentered_large_peak[0], uncentered_large_peak[1]),
        "centered_large_peak": (centered_large_peak[0], centered_large_peak[1]),
    }
    print("\nHeld-out TEST transfer accuracy at mKNN peaks vs. optimal transfer peak (full generation):")
    for tag, (la, lb) in eval_points.items():
        m = fit_procrustes(
            caches[args.model_a].keys_by_layer[la][p2_tr_idxs],
            caches[args.model_c].keys_by_layer[lb][p2_tr_idxs],
            scale_mode="frobenius",
        )
        xa_te = caches[args.model_a].keys_by_layer[la][p2_test_d_idxs]
        acc, _, _ = evaluate_swaps(
            granite_loaded, p2_test_pairs, m.transform(xa_te), lb,
            batch_size=args.batch_size, full_generation=True,
        )
        mknn_test_accs[tag] = round(float(acc), 4)
        print(
            f"  {tag:22s} (L{la:2d}->{lb:2d}): test_acc={100 * acc:5.1f}% | "
            f"val_mknn_u={mknn_val_uncentered[d_layers.index(la), r_layers.index(lb)]:.3f}, "
            f"val_mknn_c={mknn_val_centered[d_layers.index(la), r_layers.index(lb)]:.3f}"
        )

    # 2C. SmolLM2 hub validation sweep into Granite (both direct Smol->Granite and chained Qwen->Smol->Granite)
    print(f"\n{short[args.model_b]} hub validation sweep into {short[args.model_c]} (L{layer_c}):")
    yc_tr3 = caches[args.model_c].keys_by_layer[layer_c][tr3_idxs]
    xa_tr3 = caches[args.model_a].keys_by_layer[layer_a][tr3_idxs]
    xa_va3 = caches[args.model_a].keys_by_layer[layer_a][val3_d_idxs]
    for lb_smol in smol_candidates:
        xb_tr3 = caches[args.model_b].keys_by_layer[lb_smol][tr3_idxs]
        xb_va3 = caches[args.model_b].keys_by_layer[lb_smol][val3_d_idxs]

        map_bc = fit_procrustes(xb_tr3, yc_tr3, scale_mode="frobenius")
        acc_bc, _, _ = evaluate_swaps(
            granite_loaded, val3_pairs, map_bc.transform(xb_va3), layer_c,
            batch_size=args.batch_size, full_generation=False,
        )
        map_ab = fit_procrustes(xa_tr3, xb_tr3, scale_mode="frobenius")
        map_abc = chain_maps(map_ab, map_bc)
        acc_abc, _, _ = evaluate_swaps(
            granite_loaded, val3_pairs, map_abc.transform(xa_va3), layer_c,
            batch_size=args.batch_size, full_generation=False,
        )
        hub_val_table[lb_smol]["smol_to_granite"] = round(float(acc_bc), 4)
        hub_val_table[lb_smol]["chain_qwen_smol_granite"] = round(float(acc_abc), 4)
        print(
            f"  SmolLM2 L{lb_smol:2d} ({100 * lb_smol / caches[args.model_b].num_layers:4.1f}%): "
            f"Smol→Granite={100 * acc_bc:5.1f}% | Qwen→Smol→Granite={100 * acc_abc:5.1f}%"
        )

    # 2D. PCA Compression (Qwen -> Granite) for refined Fig. 4b
    pair_ac_lbl = f"{short[args.model_a]} → {short[args.model_c]}"
    xa_te3 = caches[args.model_a].keys_by_layer[layer_a][te3_d_idxs]
    full_ac = fit_procrustes(xa_tr3, yc_tr3, scale_mode="frobenius")
    acc_full_ac, _, _ = evaluate_swaps(
        granite_loaded, te3_pairs, full_ac.transform(xa_te3), layer_c,
        batch_size=args.batch_size, full_generation=True,
    )
    pca_results[pair_ac_lbl] = {"full": round(float(acc_full_ac), 4)}
    rel_ac = []
    for k in pca_ks:
        m_k = fit_pca_procrustes(xa_tr3, yc_tr3, n_components=k)
        acc_k, _, _ = evaluate_swaps(
            granite_loaded, te3_pairs, m_k.transform(xa_te3), layer_c,
            batch_size=args.batch_size, full_generation=True,
        )
        pca_results[pair_ac_lbl][str(k)] = round(float(acc_k), 4)
        rel_ac.append(100.0 * acc_k / acc_full_ac if acc_full_ac > 0 else 0.0)
    pca_rel_for_plot[pair_ac_lbl] = rel_ac

    # 2E. Refined Dark Memories (Qwen -> Granite)
    dark_records.append(
        run_refined_dark_memories(args.model_a, args.model_c, granite_loaded, layer_a, layer_c)
    )

    del granite_loaded
    clear_memory(device)

    # =========================================================================
    # STEP 3 (MPS): Load Qwen (Model A)
    #   - Validation hub sweep: SmolLM2(l_B) -> Qwen(L8) and Granite -> SmolLM2(l_B) -> Qwen
    #   - PCA compression Granite -> Qwen
    #   - Refined Dark Memories Granite -> Qwen
    # =========================================================================
    print(f"\n{'=' * 72}\n[{dev_tag} Pass 2/5] Loading {short[args.model_a]}...\n{'=' * 72}")
    qwen_loaded = load_causal_lm(args.model_a, device)

    print(f"{short[args.model_b]} hub validation sweep into {short[args.model_a]} (L{layer_a}):")
    xc_va3 = caches[args.model_c].keys_by_layer[layer_c][val3_d_idxs]
    for lb_smol in smol_candidates:
        xb_tr3 = caches[args.model_b].keys_by_layer[lb_smol][tr3_idxs]
        xb_va3 = caches[args.model_b].keys_by_layer[lb_smol][val3_d_idxs]

        map_ba = fit_procrustes(xb_tr3, xa_tr3, scale_mode="frobenius")
        acc_ba, _, _ = evaluate_swaps(
            qwen_loaded, val3_pairs, map_ba.transform(xb_va3), layer_a,
            batch_size=args.batch_size, full_generation=False,
        )
        map_cb = fit_procrustes(yc_tr3, xb_tr3, scale_mode="frobenius")
        map_cba = chain_maps(map_cb, map_ba)
        acc_cba, _, _ = evaluate_swaps(
            qwen_loaded, val3_pairs, map_cba.transform(xc_va3), layer_a,
            batch_size=args.batch_size, full_generation=False,
        )
        hub_val_table[lb_smol]["smol_to_qwen"] = round(float(acc_ba), 4)
        hub_val_table[lb_smol]["chain_granite_smol_qwen"] = round(float(acc_cba), 4)
        print(
            f"  SmolLM2 L{lb_smol:2d} ({100 * lb_smol / caches[args.model_b].num_layers:4.1f}%): "
            f"Smol→Qwen={100 * acc_ba:5.1f}% | Granite→Smol→Qwen={100 * acc_cba:5.1f}%"
        )

    # 3B. PCA Compression (Granite -> Qwen)
    pair_ca_lbl = f"{short[args.model_c]} → {short[args.model_a]}"
    xc_te3 = caches[args.model_c].keys_by_layer[layer_c][te3_d_idxs]
    full_ca = fit_procrustes(yc_tr3, xa_tr3, scale_mode="frobenius")
    acc_full_ca, _, _ = evaluate_swaps(
        qwen_loaded, te3_pairs, full_ca.transform(xc_te3), layer_a,
        batch_size=args.batch_size, full_generation=True,
    )
    pca_results[pair_ca_lbl] = {"full": round(float(acc_full_ca), 4)}
    rel_ca = []
    for k in pca_ks:
        m_k = fit_pca_procrustes(yc_tr3, xa_tr3, n_components=k)
        acc_k, _, _ = evaluate_swaps(
            qwen_loaded, te3_pairs, m_k.transform(xc_te3), layer_a,
            batch_size=args.batch_size, full_generation=True,
        )
        pca_results[pair_ca_lbl][str(k)] = round(float(acc_k), 4)
        rel_ca.append(100.0 * acc_k / acc_full_ca if acc_full_ca > 0 else 0.0)
    pca_rel_for_plot[pair_ca_lbl] = rel_ca

    # 3C. Refined Dark Memories (Granite -> Qwen)
    dark_records.append(
        run_refined_dark_memories(args.model_c, args.model_a, qwen_loaded, layer_c, layer_a)
    )

    del qwen_loaded
    clear_memory(device)

    # =========================================================================
    # STEP 4 (MPS): Load SmolLM2 (Model B)
    #   - Validation hub sweep: Qwen(L8) -> SmolLM2(l_B) and Granite(L10) -> SmolLM2(l_B)
    #   - Select optimal bidirectional hub layer l_B* strictly from validation!
    #   - Immediately evaluate held-out test chains into SmolLM2(l_B*)!
    # =========================================================================
    print(f"\n{'=' * 72}\n[{dev_tag} Pass 3/5] Loading {short[args.model_b]}...\n{'=' * 72}")
    smol_loaded = load_causal_lm(args.model_b, device)

    print("SmolLM2 hub validation sweep as RECIPIENT (Qwen→Smol, Granite→Smol):")
    for lb_smol in smol_candidates:
        xb_tr3 = caches[args.model_b].keys_by_layer[lb_smol][tr3_idxs]

        map_ab = fit_procrustes(xa_tr3, xb_tr3, scale_mode="frobenius")
        acc_ab, _, _ = evaluate_swaps(
            smol_loaded, val3_pairs, map_ab.transform(xa_va3), lb_smol,
            batch_size=args.batch_size, full_generation=False,
        )
        map_cb = fit_procrustes(yc_tr3, xb_tr3, scale_mode="frobenius")
        acc_cb, _, _ = evaluate_swaps(
            smol_loaded, val3_pairs, map_cb.transform(xc_va3), lb_smol,
            batch_size=args.batch_size, full_generation=False,
        )
        hub_val_table[lb_smol]["qwen_to_smol"] = round(float(acc_ab), 4)
        hub_val_table[lb_smol]["granite_to_smol"] = round(float(acc_cb), 4)

        # Joint bidirectional hub score: mean across all 4 SmolLM2-involved direct pairs + 2 through-Smol chains
        four_dir_mean = float(
            np.mean([
                hub_val_table[lb_smol]["smol_to_granite"],
                hub_val_table[lb_smol]["smol_to_qwen"],
                hub_val_table[lb_smol]["qwen_to_smol"],
                hub_val_table[lb_smol]["granite_to_smol"],
            ])
        )
        hub_6_mean = float(
            np.mean([
                hub_val_table[lb_smol]["smol_to_granite"],
                hub_val_table[lb_smol]["smol_to_qwen"],
                hub_val_table[lb_smol]["qwen_to_smol"],
                hub_val_table[lb_smol]["granite_to_smol"],
                hub_val_table[lb_smol]["chain_qwen_smol_granite"],
                hub_val_table[lb_smol]["chain_granite_smol_qwen"],
            ])
        )
        hub_val_table[lb_smol]["mean_4dir_bidirectional"] = round(four_dir_mean, 4)
        hub_val_table[lb_smol]["mean_6way_hub_score"] = round(hub_6_mean, 4)
        print(
            f"  SmolLM2 L{lb_smol:2d} ({100 * lb_smol / caches[args.model_b].num_layers:4.1f}%): "
            f"Qwen→Smol={100 * acc_ab:5.1f}% | Granite→Smol={100 * acc_cb:5.1f}% | "
            f"4-dir mean={100 * four_dir_mean:5.1f}% | 6-way hub={100 * hub_6_mean:5.1f}%"
        )

    best_smol_layer = max(
        smol_candidates,
        key=lambda l: (hub_val_table[l]["mean_6way_hub_score"], hub_val_table[l]["mean_4dir_bidirectional"]),
    )
    best_relay_smol_layer = max(
        smol_candidates,
        key=lambda l: (hub_val_table[l]["chain_qwen_smol_granite"], hub_val_table[l]["chain_granite_smol_qwen"]),
    )
    best_recip_smol_layer = max(
        smol_candidates,
        key=lambda l: (hub_val_table[l]["qwen_to_smol"] + hub_val_table[l]["granite_to_smol"]),
    )
    print(
        f"\n>>> Selected {short[args.model_b]} layers: global hub=L{best_smol_layer}, "
        f"relay=L{best_relay_smol_layer}, recipient=L{best_recip_smol_layer} "
        f"(out of {caches[args.model_b].num_layers} layers; baseline was L{baseline_smol_layer})"
    )

    refined_layers = {
        args.model_a: layer_a,
        args.model_b: best_smol_layer,
        args.model_c: layer_c,
    }
    relay_layers = {
        args.model_a: layer_a,
        args.model_b: best_relay_smol_layer,
        args.model_c: layer_c,
    }
    recip_layers = {
        args.model_a: layer_a,
        args.model_b: best_recip_smol_layer,
        args.model_c: layer_c,
    }

    def eval_chains_for_recipient(
        recip_id: str,
        recip_loaded,
        specs: list[tuple[str, str]],
        layer_map: dict[str, int],
        tag: str = "Refined Chain",
    ) -> list[dict]:
        l_r = layer_map[recip_id]
        yr_tr = caches[recip_id].keys_by_layer[l_r][tr3_idxs]
        out = []
        for src_id, mid_id in specs:
            l_s = layer_map[src_id]
            l_m = layer_map[mid_id]
            xs_tr = caches[src_id].keys_by_layer[l_s][tr3_idxs]
            xm_tr = caches[mid_id].keys_by_layer[l_m][tr3_idxs]
            xs_te = caches[src_id].keys_by_layer[l_s][te3_d_idxs]

            map_direct = fit_procrustes(xs_tr, yr_tr, scale_mode="frobenius")
            map_chained = chain_maps(
                fit_procrustes(xs_tr, xm_tr, scale_mode="frobenius"),
                fit_procrustes(xm_tr, yr_tr, scale_mode="frobenius"),
            )
            acc_direct, _, _ = evaluate_swaps(
                recip_loaded, te3_pairs, map_direct.transform(xs_te), l_r,
                batch_size=args.batch_size, full_generation=True,
            )
            acc_chained, _, _ = evaluate_swaps(
                recip_loaded, te3_pairs, map_chained.transform(xs_te), l_r,
                batch_size=args.batch_size, full_generation=True,
            )
            pct = 100.0 * acc_chained / acc_direct if acc_direct > 0 else 0.0
            label = f"{short[src_id]} → {short[mid_id]} → {short[recip_id]}"
            print(
                f"  [{tag}] {label:48s} | chained={100 * acc_chained:5.1f}% vs "
                f"direct={100 * acc_direct:5.1f}% ({pct:5.1f}% of direct)"
            )
            out.append(
                {
                    "chain": label,
                    "source": src_id,
                    "middle": mid_id,
                    "recipient": recip_id,
                    "layers": [l_s, l_m, l_r],
                    "direct_acc": round(float(acc_direct), 4),
                    "chained_acc": round(float(acc_chained), 4),
                    "pct_of_direct": round(float(pct), 1),
                }
            )
        return out

    # Chains into SmolLM2 (while SmolLM2 is loaded)
    chains_into_b = eval_chains_for_recipient(
        args.model_b, smol_loaded, [(args.model_a, args.model_c), (args.model_c, args.model_a)],
        refined_layers, tag=f"Hub L{best_smol_layer}",
    )
    relay_into_b = eval_chains_for_recipient(
        args.model_b, smol_loaded, [(args.model_a, args.model_c), (args.model_c, args.model_a)],
        relay_layers, tag=f"Relay L{best_relay_smol_layer}",
    )
    recip_into_b = eval_chains_for_recipient(
        args.model_b, smol_loaded, [(args.model_a, args.model_c), (args.model_c, args.model_a)],
        recip_layers, tag=f"Recip L{best_recip_smol_layer}",
    )
    del smol_loaded
    clear_memory(device)

    # =========================================================================
    # STEP 5 (MPS): Reload Granite & Qwen briefly for the remaining 4 held-out chains
    # =========================================================================
    print(f"\n{'=' * 72}\n[{dev_tag} Pass 4/5] Reloading {short[args.model_c]} for hub/role-tuned chains...\n{'=' * 72}")
    granite_loaded = load_causal_lm(args.model_c, device)
    chains_into_c = eval_chains_for_recipient(
        args.model_c, granite_loaded, [(args.model_a, args.model_b), (args.model_b, args.model_a)],
        refined_layers, tag=f"Hub L{best_smol_layer}",
    )
    relay_into_c = eval_chains_for_recipient(
        args.model_c, granite_loaded, [(args.model_a, args.model_b), (args.model_b, args.model_a)],
        relay_layers, tag=f"Relay L{best_relay_smol_layer}",
    )
    recip_into_c = eval_chains_for_recipient(
        args.model_c, granite_loaded, [(args.model_a, args.model_b), (args.model_b, args.model_a)],
        recip_layers, tag=f"Recip L{best_recip_smol_layer}",
    )
    del granite_loaded
    clear_memory(device)

    print(f"\n{'=' * 72}\n[{dev_tag} Pass 5/5] Reloading {short[args.model_a]} for hub/role-tuned chains...\n{'=' * 72}")
    qwen_loaded = load_causal_lm(args.model_a, device)
    chains_into_a = eval_chains_for_recipient(
        args.model_a, qwen_loaded, [(args.model_c, args.model_b), (args.model_b, args.model_c)],
        refined_layers, tag=f"Hub L{best_smol_layer}",
    )
    relay_into_a = eval_chains_for_recipient(
        args.model_a, qwen_loaded, [(args.model_c, args.model_b), (args.model_b, args.model_c)],
        relay_layers, tag=f"Relay L{best_relay_smol_layer}",
    )
    recip_into_a = eval_chains_for_recipient(
        args.model_a, qwen_loaded, [(args.model_c, args.model_b), (args.model_b, args.model_c)],
        recip_layers, tag=f"Recip L{best_recip_smol_layer}",
    )
    del qwen_loaded
    clear_memory(device)

    # Keep exact same ordering as baseline phase3_report.json
    chaining_records = chains_into_c + chains_into_a + chains_into_b
    relay_records = relay_into_c + relay_into_a + relay_into_b
    recip_records = recip_into_c + recip_into_a + recip_into_b
    median_pct = round(float(np.median([r["pct_of_direct"] for r in chaining_records])), 1)
    mean_pct = round(float(np.mean([r["pct_of_direct"] for r in chaining_records])), 1)
    relay_median_pct = round(float(np.median([r["pct_of_direct"] for r in relay_records])), 1)
    recip_median_pct = round(float(np.median([r["pct_of_direct"] for r in recip_records])), 1)

    # Attach before-vs-after deltas against baseline Phase 3 (when present)
    baseline_chain_by_label = {r["chain"]: r for r in baseline_p3.get("chaining", [])}
    for r in chaining_records:
        b = baseline_chain_by_label.get(r["chain"])
        if b:
            r["baseline_layers"] = b["layers"]
            r["baseline_direct_acc"] = b["direct_acc"]
            r["baseline_chained_acc"] = b["chained_acc"]
            r["baseline_pct_of_direct"] = b["pct_of_direct"]
            r["delta_pct_of_direct"] = round(r["pct_of_direct"] - b["pct_of_direct"], 1)

    baseline_dark_by_pair = {r["pair"]: r for r in baseline_p3.get("dark_memories", [])}
    for r in dark_records:
        b = baseline_dark_by_pair.get(r["pair"])
        if b:
            r["baseline_plato_recovery_pct"] = b["plato_recovery_pct"]
            r["baseline_shuffled_ctrl_pct"] = b["shuffled_ctrl_pct"]
            r["baseline_random_ctrl_pct"] = b["random_ctrl_pct"]

    # =========================================================================
    # STEP 6: Save refined report and all 3 refined figures under refinements/
    # =========================================================================
    mknn_fig_path = plot_mknn_three_panel(
        donor_layers=sweep_d_layers,
        recipient_layers=sweep_r_layers,
        donor_num_layers=caches[args.model_a].num_layers,
        recipient_num_layers=caches[args.model_c].num_layers,
        transfer_grid=sweep_transfer,
        uncentered_mknn_grid=sweep_mknn_u,
        centered_mknn_grid=sweep_mknn_c,
        donor_name=short[args.model_a],
        recipient_name=short[args.model_c],
        test_accs=mknn_test_accs,
        uncentered_large_peak=uncentered_large_peak,
        centered_large_peak=centered_large_peak,
        val_n=len(p2_val_idxs),
        out_path=ref_dir / "fig_mknn_centered_vs_uncentered.png",
    )

    matched_baseline_pcts = [
        r["baseline_pct_of_direct"] for r in chaining_records if "baseline_pct_of_direct" in r
    ]
    fig4_path = plot_pca_and_chaining_refined(
        pca_components=pca_ks,
        pca_rel_accs=pca_rel_for_plot,
        chain_labels=[r["chain"] for r in chaining_records],
        chain_pct_of_direct=[r["pct_of_direct"] for r in chaining_records],
        chain_direct_accs=[r["direct_acc"] for r in chaining_records],
        chain_chained_accs=[r["chained_acc"] for r in chaining_records],
        smol_layer=best_smol_layer,
        smol_num_layers=caches[args.model_b].num_layers,
        out_path=ref_dir / "fig4_chaining_and_pca_refined.png",
        baseline_smol_layer=int(baseline_smol_layer) if baseline_smol_layer is not None else None,
        baseline_pct_of_direct=matched_baseline_pcts if len(matched_baseline_pcts) == len(chaining_records) else None,
        relay_l5_pct_of_direct=[r["pct_of_direct"] for r in relay_records],
        relay_layer=best_relay_smol_layer,
        relay_top_direct_acc=relay_records[0]["direct_acc"],
        relay_top_chained_acc=relay_records[0]["chained_acc"],
        model_b_name=short[args.model_b].split("-")[0],
    )

    fig5_path = plot_dark_memories_refined(
        dark_records=dark_records,
        out_path=ref_dir / "fig5_dark_memories_refined.png",
    )

    baseline_chains = baseline_p3.get("chaining", [])
    report = {
        "runtime_seconds": round(time.time() - t_start, 1),
        "models": [args.model_a, args.model_b, args.model_c],
        "baseline_layers": baseline_p3.get("selected_layers", {}),
        "refined_layers": {short[k]: int(v) for k, v in refined_layers.items()},
        "smollm2_hub_sweep_val": {str(k): v for k, v in hub_val_table.items()},
        "chaining": chaining_records,
        "chaining_summary": {
            "baseline_median_pct_of_direct": baseline_p3.get("chaining_median_pct_of_direct"),
            "refined_median_pct_of_direct": median_pct,
            "baseline_mean_pct_of_direct": (
                round(float(np.mean([r["pct_of_direct"] for r in baseline_chains])), 1)
                if baseline_chains
                else None
            ),
            "refined_mean_pct_of_direct": mean_pct,
        },
        "pca_components": pca_ks,
        "pca_results": pca_results,
        "pca_rel_pct_of_full": {
            pair: [round(x, 1) for x in rels] for pair, rels in pca_rel_for_plot.items()
        },
        "dark_memories_refined": dark_records,
        "mknn_comparison": {
            "pair": f"{short[args.model_a]} → {short[args.model_c]}",
            "val_n": len(p2_val_idxs),
            "large_n": len(large_n_idxs),
            "test_swaps": len(p2_test_pairs),
            "val_centered_peak": {
                "donor_layer": int(centered_val_peak[0]),
                "recipient_layer": int(centered_val_peak[1]),
                "mknn_score": round(centered_val_peak[2], 4),
            },
            "val_uncentered_peak": {
                "donor_layer": int(uncentered_val_peak[0]),
                "recipient_layer": int(uncentered_val_peak[1]),
                "mknn_score": round(uncentered_val_peak[2], 4),
            },
            "large_n_centered_peak": {
                "donor_layer": int(centered_large_peak[0]),
                "recipient_layer": int(centered_large_peak[1]),
                "mknn_score": round(centered_large_peak[2], 4),
            },
            "large_n_uncentered_peak": {
                "donor_layer": int(uncentered_large_peak[0]),
                "recipient_layer": int(uncentered_large_peak[1]),
                "mknn_score": round(uncentered_large_peak[2], 4),
            },
            "heldout_test_accuracy": mknn_test_accs,
        },
        "outputs": {
            "mknn_plot": str(mknn_fig_path),
            "fig4_refined": str(fig4_path),
            "fig5_refined": str(fig5_path),
        },
        "chaining_role_specialization": {
            f"relay_optimal_L{best_relay_smol_layer}": {
                "smollm2_layer": int(best_relay_smol_layer),
                "depth_pct": round(100.0 * best_relay_smol_layer / caches[args.model_b].num_layers, 1),
                "median_pct_of_direct": relay_median_pct,
                "chains": relay_records,
            },
            f"recipient_optimal_L{best_recip_smol_layer}": {
                "smollm2_layer": int(best_recip_smol_layer),
                "depth_pct": round(100.0 * best_recip_smol_layer / caches[args.model_b].num_layers, 1),
                "median_pct_of_direct": recip_median_pct,
                "chains": recip_records,
            },
        },
    }

    report_path = ref_dir / "phase3_refined_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 72)
    print(f"PHASE 3 REFINEMENTS COMPLETE in {report['runtime_seconds']:.1f}s!")
    print(f"  Report -> {report_path}")
    print(f"  mKNN   -> {mknn_fig_path}")
    print(f"  Fig 4  -> {fig4_path}")
    print(f"  Fig 5  -> {fig5_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
