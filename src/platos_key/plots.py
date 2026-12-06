"""Build charts for Figs. 2a, 2b, 4a, 4b, 5, and layer/mKNN sweeps."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_layer_sweep_vs_mknn(
    donor_layers: list[int],
    recipient_layers: list[int],
    donor_num_layers: int,
    recipient_num_layers: int,
    transfer_grid: np.ndarray,  # [len(donor_layers), len(recipient_layers)]
    mknn_grid: np.ndarray,      # [len(donor_layers), len(recipient_layers)]
    donor_name: str,
    recipient_name: str,
    out_path: Path,
) -> Path:
    """Side-by-side heatmaps showing functional transfer peaks at ~22-38% depth while mKNN peaks early."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    d_labels = [f"L{l}\n({int(100 * l / donor_num_layers)}%)" for l in donor_layers]
    r_labels = [f"L{l}\n({int(100 * l / recipient_num_layers)}%)" for l in recipient_layers]

    # Panel 1: Functional transfer accuracy
    ax = axes[0]
    im0 = ax.imshow(transfer_grid * 100.0, cmap="viridis", aspect="auto")
    ax.set_title(
        f"Validation Transfer Accuracy (%)\n{donor_name} → {recipient_name}",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel(f"Recipient Layer ({recipient_name})")
    ax.set_ylabel(f"Donor Layer ({donor_name})")
    ax.set_xticks(range(len(r_labels)), r_labels, fontsize=6.5)
    ax.set_yticks(range(len(d_labels)), d_labels, fontsize=7.5)
    for i in range(transfer_grid.shape[0]):
        for j in range(transfer_grid.shape[1]):
            val = transfer_grid[i, j] * 100.0
            color = "white" if val < (transfer_grid.max() * 65.0) else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.2, color=color)
    best_i, best_j = np.unravel_index(np.argmax(transfer_grid), transfer_grid.shape)
    ax.add_patch(plt.Rectangle((best_j - 0.5, best_i - 0.5), 1, 1, fill=False, edgecolor="#ff4d4f", lw=2.2))
    fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04, label="Transfer Acc (%)")

    # Panel 2: mKNN geometric similarity
    ax = axes[1]
    im1 = ax.imshow(mknn_grid, cmap="magma", aspect="auto")
    mknn_i, mknn_j = np.unravel_index(np.argmax(mknn_grid), mknn_grid.shape)
    ax.set_title(
        f"mKNN Geometric Similarity (k=10)\n"
        f"Peak: L{donor_layers[mknn_i]} → L{recipient_layers[mknn_j]} ({mknn_grid[mknn_i, mknn_j]:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel(f"Recipient Layer ({recipient_name})")
    ax.set_ylabel(f"Donor Layer ({donor_name})")
    ax.set_xticks(range(len(r_labels)), r_labels, fontsize=6.5)
    ax.set_yticks(range(len(d_labels)), d_labels, fontsize=7.5)
    for i in range(mknn_grid.shape[0]):
        for j in range(mknn_grid.shape[1]):
            val = mknn_grid[i, j]
            color = "white" if val < (mknn_grid.max() * 0.65) else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.2, color=color)
    ax.add_patch(plt.Rectangle((mknn_j - 0.5, mknn_i - 0.5), 1, 1, fill=False, edgecolor="#00e5ff", lw=2.2))
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04, label="mKNN")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_map_comparison(
    results: dict[str, float],
    donor_name: str,
    recipient_name: str,
    subtitle: str,
    out_path: Path,
) -> Path:
    """Horizontal bar chart comparing self-swap, Plato's Key, baselines, and controls (Fig. 2a/2b)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = [
        ("self_swap", "Self-swap (recipient own key)", "#5b8ff9"),
        ("procrustes_frobenius", "Plato's Key (Procrustes + Frobenius s)", "#2b9348"),
        ("ridge_rescaled", "Ridge regression (rescaled)", "#74c69d"),
        ("whitened_rotation", "Whitened rotation (VecMap-style)", "#95d5b2"),
        ("procrustes_ls_scale", "Procrustes + least-squares s", "#f4a261"),
        ("ridge", "Ridge regression (unrescaled)", "#e9c46a"),
        ("mknn_selected_procrustes", "Procrustes @ mKNN-selected layers", "#e76f51"),
        ("control_shuffled_procrustes", "Control: shuffled Procrustes", "#adb5bd"),
        ("control_random_rotation", "Control: random rotation", "#ced4da"),
    ]

    labels, vals, colors = [], [], []
    for key, label, color in order:
        if key in results:
            labels.append(label)
            vals.append(results[key] * 100.0)
            colors.append(color)

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=160)
    y = np.arange(len(labels))[::-1]
    bars = ax.barh(y, vals, color=colors, edgecolor="#222222", linewidth=0.6, height=0.65)
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_xlabel("Test Transfer Accuracy (%)", fontsize=10.5)
    ax.set_title(
        f"Plato's Key Reproduction: {donor_name} → {recipient_name}\n{subtitle}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlim(0, max(vals + [10.0]) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, vals):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if val >= max(vals) * 0.6 else "normal",
        )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pca_and_chaining(
    pca_components: list[int],
    pca_rel_accs: dict[str, list[float]],  # pair_label -> list of (% of full rotation)
    chain_labels: list[str],
    chain_pct_of_direct: list[float],
    chain_direct_accs: list[float],
    chain_chained_accs: list[float],
    out_path: Path,
) -> Path:
    """Two-panel figure mirroring Fig. 4a (Chaining) and Fig. 4b (PCA Compression)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)

    # Panel A: Chaining A -> B -> C vs direct A -> C
    ax = axes[0]
    y = np.arange(len(chain_labels))[::-1]
    colors = ["#2b9348" if p >= 95.0 else "#52b788" for p in chain_pct_of_direct]
    ax.axvspan(95.0, max(108.0, max(chain_pct_of_direct) + 5.0), color="#d8f3dc", alpha=0.55, label="≥95% retention")
    ax.axvline(100.0, color="#1b4332", linestyle="--", linewidth=1.2)
    bars = ax.barh(y, chain_pct_of_direct, color=colors, edgecolor="#222222", linewidth=0.7, height=0.55)
    ax.set_yticks(y, chain_labels, fontsize=8.5)
    ax.set_xlabel("Chained Accuracy as % of Direct Rotation", fontsize=10)
    ax.set_title("Fig. 4a Reproduction: Rotation Chaining (A → B → C)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(160.0, max(chain_pct_of_direct) + 52.0))
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for bar, pct, d_acc, c_acc in zip(bars, chain_pct_of_direct, chain_direct_accs, chain_chained_accs):
        ax.text(
            pct + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({100*c_acc:.1f}% vs {100*d_acc:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: PCA compression
    ax = axes[1]
    x_pos = np.arange(len(pca_components))
    palette = ["#2b9348", "#3a86ff", "#ff006e", "#fb5607"]
    all_pca_vals: list[float] = []
    for idx, (pair_label, rels) in enumerate(pca_rel_accs.items()):
        all_pca_vals.extend(rels)
        ax.plot(
            x_pos,
            rels,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=palette[idx % len(palette)],
            label=pair_label,
        )
    ax.axhline(100.0, color="#495057", linestyle="--", linewidth=1.1, label="Full rotation (100%)")
    ax.set_xticks(x_pos, [str(k) for k in pca_components], fontsize=9)
    ax.set_xlabel("Top Principal Components Kept per Model", fontsize=10)
    ax.set_ylabel("Transfer Accuracy (% of Full Rotation)", fontsize=10)
    ax.set_title("Fig. 4b Reproduction: Low-Rank PCA Compression", fontsize=11, fontweight="bold")
    max_pca = max(all_pca_vals) if all_pca_vals else 100.0
    ax.set_ylim(0, max(112.0, max_pca + 10.0))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dark_memories(
    pair_labels: list[str],
    plato_recovery_pcts: list[float],
    shuffled_ctrl_pcts: list[float],
    random_ctrl_pcts: list[float],
    dark_counts: list[tuple[int, int]],  # (n_dark, n_total_misses)
    out_path: Path,
) -> Path:
    """Bar chart reproducing Fig. 5 (Dark Memories recovery vs controls)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=160)

    x = np.arange(len(pair_labels))
    w = 0.25
    b1 = ax.bar(x - w, plato_recovery_pcts, width=w, label="Rotated donor key (Plato's Key)", color="#2b9348", edgecolor="#222")
    b2 = ax.bar(x, shuffled_ctrl_pcts, width=w, label="Control: shuffled Procrustes", color="#adb5bd", edgecolor="#222")
    b3 = ax.bar(x + w, random_ctrl_pcts, width=w, label="Control: random rotation", color="#dee2e6", edgecolor="#222")

    x_tick_labels = [
        f"{lbl}\n({n_dark}/{n_miss} misses = dark)"
        for lbl, (n_dark, n_miss) in zip(pair_labels, dark_counts)
    ]
    ax.set_xticks(x, x_tick_labels, fontsize=9)
    ax.set_ylabel("Dark Memories Recovered (%)", fontsize=10.5)
    ax.set_title(
        "Fig. 5 Reproduction: Unlocking Dark Memories Without Weight Updates",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_ylim(0, max(plato_recovery_pcts + [20.0]) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if bars is b1 else "normal",
            )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
