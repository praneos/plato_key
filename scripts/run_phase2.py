"""Run Phase 1 and Phase 2 reproduction of Stanford Hazy Research's Plato's Key.

Steps:
  1. Load 16 single-hop factual relations (CounterFact and world capitals).
  2. Load Donor and Recipient one at a time, check recall, and cache layer keys.
  3. Keep shared recalled facts and split strictly by subject (train, val, test).
  4. Sweep (l_A, l_B) on validation swaps and compute mKNN across layer pairs.
  5. Evaluate held-out test swaps with full multi-token greedy decode across
     self-swap, Plato's Key, baselines, mKNN layers, and controls.
  6. Save JSON metrics and charts in artifacts/results/.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np
import torch

from platos_key.cache import (
    ModelExtractionCache,
    has_cache,
    load_extraction_cache,
    save_extraction_cache,
)
from platos_key.data import (
    build_within_relation_swap_pairs,
    load_factual_dataset,
    split_facts_by_subject,
)
from platos_key.device import clear_memory, get_device
from platos_key.maps import (
    compute_mknn,
    fit_procrustes,
    fit_random_rotation,
    fit_ridge,
    fit_shuffled_procrustes,
    fit_whitened_rotation,
    save_linear_map,
)
from platos_key.models import candidate_layer_indices, load_causal_lm
from platos_key.plots import plot_layer_sweep_vs_mknn, plot_map_comparison
from platos_key.swap import (
    Fact,
    evaluate_direct_recall_and_extract_keys,
    evaluate_swaps,
)


def extract_or_load_model_cache(
    model_id: str,
    facts: list[Fact],
    dataset_tag: str,
    cache_root: Path,
    device: torch.device,
    batch_size: int = 32,
) -> ModelExtractionCache:
    if has_cache(cache_root, model_id, dataset_tag):
        print(f"[cache hit] Loading cached hidden states for {model_id}")
        return load_extraction_cache(cache_root, model_id, dataset_tag)

    t0 = time.time()
    print(f"\n[loading] {model_id} on {device} ...")
    loaded = load_causal_lm(model_id, device)
    layers = candidate_layer_indices(loaded.num_layers, include_early_for_mknn=True)
    print(
        f"  num_layers={loaded.num_layers}, hidden_size={loaded.hidden_size}, "
        f"extracting {len(layers)} layers: {layers}"
    )

    recalled, predictions, keys_by_layer = evaluate_direct_recall_and_extract_keys(
        loaded=loaded,
        facts=facts,
        layer_indices=layers,
        batch_size=batch_size,
        show_progress=True,
    )
    n_ok = sum(recalled)
    print(
        f"  direct recall: {n_ok}/{len(facts)} ({100.0 * n_ok / len(facts):.1f}%) "
        f"in {time.time() - t0:.1f}s"
    )

    cache = ModelExtractionCache(
        model_id=model_id,
        num_layers=loaded.num_layers,
        hidden_size=loaded.hidden_size,
        layer_indices=layers,
        fact_ids=[f.fact_id for f in facts],
        recalled=recalled,
        predictions=predictions,
        keys_by_layer=keys_by_layer,
    )
    saved_dir = save_extraction_cache(cache_root, dataset_tag, cache)
    print(f"  saved cache -> {saved_dir}")

    # Free accelerator memory before loading the next model
    del loaded
    clear_memory(device)
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato's Key Phase 1 & 2 Reproduction")
    parser.add_argument("--donor", default="Qwen/Qwen2.5-1.5B", help="Donor HF base model ID")
    parser.add_argument(
        "--recipient",
        default="ibm-granite/granite-3.1-2b-base",
        help="Recipient HF base model ID",
    )
    parser.add_argument("--max-per-relation", type=int, default=700, help="Max facts per relation")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--val-swaps", type=int, default=250, help="Validation swap pairs for layer sweep")
    parser.add_argument("--test-swaps", type=int, default=500, help="Held-out test swap pairs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face offline mode using local caches only.",
    )
    args = parser.parse_args()

    device = get_device("auto")
    print(f"Using device: {device}")

    dataset_tag = f"cf16_m{args.max_per_relation}_s{args.seed}"
    cache_root = args.artifacts_dir / "cache"
    results_dir = args.artifacts_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load clean factual dataset
    facts = load_factual_dataset(max_per_relation=args.max_per_relation, seed=args.seed)
    fact_id_to_idx = {f.fact_id: i for i, f in enumerate(facts)}
    print(f"Loaded {len(facts)} leakage-filtered facts across 16 relations (tag={dataset_tag})")

    # 2. Extract / load hidden states sequentially (only ONE model in memory at a time)
    donor_cache = extract_or_load_model_cache(
        args.donor, facts, dataset_tag, cache_root, device, batch_size=args.batch_size
    )
    recip_cache = extract_or_load_model_cache(
        args.recipient, facts, dataset_tag, cache_root, device, batch_size=args.batch_size
    )

    assert donor_cache.fact_ids == recip_cache.fact_ids == [f.fact_id for f in facts]

    # 3. Filter to shared recalled facts + subject-disjoint splits
    shared_facts = [
        f
        for i, f in enumerate(facts)
        if donor_cache.recalled[i] and recip_cache.recalled[i]
    ]
    donor_only_misses = sum(
        1 for i in range(len(facts)) if donor_cache.recalled[i] and not recip_cache.recalled[i]
    )
    print(
        f"\nShared recalled facts: {len(shared_facts)} / {len(facts)} "
        f"(donor-known & recipient-missed for Phase 3 Dark Memories: {donor_only_misses})"
    )

    # Hold out France and Germany in test so Fig. 1 demo is strictly out-of-sample!
    splits = split_facts_by_subject(
        shared_facts,
        train_frac=0.70,
        val_frac=0.15,
        seed=args.seed,
        force_test_subjects={"France", "Germany", "Italy", "Japan", "Spain"},
    )
    print(
        f"Subject-disjoint splits -> train={len(splits.train)}, "
        f"val={len(splits.val)}, test={len(splits.test)}"
    )

    train_idxs = [fact_id_to_idx[f.fact_id] for f in splits.train]
    val_idxs = [fact_id_to_idx[f.fact_id] for f in splits.val]

    val_pairs = build_within_relation_swap_pairs(splits.val, max_pairs=args.val_swaps, seed=args.seed)
    test_pairs = build_within_relation_swap_pairs(
        splits.test, max_pairs=args.test_swaps, seed=args.seed + 1
    )
    val_donor_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in val_pairs]
    test_donor_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in test_pairs]
    print(f"Built swap pairs -> val={len(val_pairs)}, test={len(test_pairs)}")

    # 4. Compute mKNN grid purely on CPU from cached validation keys (takes ~1 second!)
    d_layers = donor_cache.layer_indices
    r_layers = recip_cache.layer_indices
    mknn_grid = np.zeros((len(d_layers), len(r_layers)), dtype=np.float32)

    t_mknn = time.time()
    for i, la in enumerate(d_layers):
        xa_val = donor_cache.keys_by_layer[la][val_idxs]
        for j, lb in enumerate(r_layers):
            yb_val = recip_cache.keys_by_layer[lb][val_idxs]
            mknn_grid[i, j] = compute_mknn(xa_val, yb_val, k=10)
    mknn_best_i, mknn_best_j = np.unravel_index(np.argmax(mknn_grid), mknn_grid.shape)
    mknn_la, mknn_lb = d_layers[mknn_best_i], r_layers[mknn_best_j]
    print(
        f"\nmKNN grid computed in {time.time() - t_mknn:.1f}s | "
        f"mKNN peak: donor L{mknn_la} ({100*mknn_la/donor_cache.num_layers:.0f}%) -> "
        f"recip L{mknn_lb} ({100*mknn_lb/recip_cache.num_layers:.0f}%), mKNN={mknn_grid[mknn_best_i, mknn_best_j]:.3f}"
    )

    # 5. Load ONLY recipient model for validation layer sweep + test evaluation!
    print(f"\n[loading recipient for swap evaluations] {args.recipient} on {device} ...")
    recip_loaded = load_causal_lm(args.recipient, device)

    # Sweep a clean subset of layers (every 2nd layer if grid is big, keeping early + 20-45% dense)
    sweep_d_layers = [l for k, l in enumerate(d_layers) if l in {0, 1} or k % 2 == 0 or (0.20 <= l / donor_cache.num_layers <= 0.42)]
    sweep_r_layers = [l for k, l in enumerate(r_layers) if l in {0, 1} or k % 2 == 0 or (0.20 <= l / recip_cache.num_layers <= 0.42)]
    # Ensure mKNN peak layers are included in the sweep grid
    if mknn_la not in sweep_d_layers:
        sweep_d_layers = sorted(set(sweep_d_layers) | {mknn_la})
    if mknn_lb not in sweep_r_layers:
        sweep_r_layers = sorted(set(sweep_r_layers) | {mknn_lb})

    # Recompute matching mKNN subgrid for plotting
    sweep_mknn = np.zeros((len(sweep_d_layers), len(sweep_r_layers)), dtype=np.float32)
    sweep_transfer = np.zeros((len(sweep_d_layers), len(sweep_r_layers)), dtype=np.float32)

    print(
        f"\nRunning validation layer sweep over {len(sweep_d_layers)} x {len(sweep_r_layers)} "
        f"= {len(sweep_d_layers) * len(sweep_r_layers)} layer pairs ({len(val_pairs)} val swaps each)..."
    )
    t_sweep = time.time()
    for i, la in enumerate(sweep_d_layers):
        xa_train = donor_cache.keys_by_layer[la][train_idxs]
        xa_val_swaps = donor_cache.keys_by_layer[la][val_donor_idxs]
        la_full_i = d_layers.index(la)
        for j, lb in enumerate(sweep_r_layers):
            lb_full_j = r_layers.index(lb)
            sweep_mknn[i, j] = mknn_grid[la_full_i, lb_full_j]

            yb_train = recip_cache.keys_by_layer[lb][train_idxs]
            rot_map = fit_procrustes(xa_train, yb_train, scale_mode="frobenius")
            mapped_val = rot_map.transform(xa_val_swaps)

            acc, _, _ = evaluate_swaps(
                recipient=recip_loaded,
                swap_pairs=val_pairs,
                mapped_donor_keys=mapped_val,
                layer_idx=lb,
                batch_size=args.batch_size,
                full_generation=False,
            )
            sweep_transfer[i, j] = acc
        best_j_row = int(np.argmax(sweep_transfer[i]))
        print(
            f"  donor L{la:2d} ({100*la/donor_cache.num_layers:4.1f}%) -> "
            f"best recip L{sweep_r_layers[best_j_row]:2d} "
            f"({100*sweep_r_layers[best_j_row]/recip_cache.num_layers:4.1f}%): "
            f"val_acc={100*sweep_transfer[i, best_j_row]:5.1f}%"
        )

    best_i, best_j = np.unravel_index(np.argmax(sweep_transfer), sweep_transfer.shape)
    best_la, best_lb = sweep_d_layers[best_i], sweep_r_layers[best_j]
    print(
        f"\nLayer sweep finished in {time.time() - t_sweep:.1f}s!\n"
        f"  Best transfer layers: donor L{best_la} ({100*best_la/donor_cache.num_layers:.1f}% depth) -> "
        f"recip L{best_lb} ({100*best_lb/recip_cache.num_layers:.1f}% depth), "
        f"val_acc={100*sweep_transfer[best_i, best_j]:.1f}%"
    )

    # 6. Held-out TEST evaluation across Plato's Key, self-swap, baselines, mKNN layers, and controls!
    print(
        f"\nRunning held-out TEST evaluation ({len(test_pairs)} swaps, full multi-token generation) "
        f"at L{best_la} -> L{best_lb}..."
    )
    xa_tr = donor_cache.keys_by_layer[best_la][train_idxs]
    yb_tr = recip_cache.keys_by_layer[best_lb][train_idxs]
    xa_te = donor_cache.keys_by_layer[best_la][test_donor_idxs]
    yb_te_self = recip_cache.keys_by_layer[best_lb][test_donor_idxs]

    test_results: dict[str, float] = {}

    # (a) Self-swap reference ceiling
    acc_self, _, _ = evaluate_swaps(
        recip_loaded, test_pairs, yb_te_self.float(), best_lb,
        batch_size=args.batch_size, full_generation=True,
    )
    test_results["self_swap"] = acc_self

    # (b) All linear/orthogonal maps at (best_la, best_lb)
    maps_to_eval = [
        fit_procrustes(xa_tr, yb_tr, scale_mode="frobenius"),
        fit_procrustes(xa_tr, yb_tr, scale_mode="least_squares"),
        fit_ridge(xa_tr, yb_tr, rescale=False),
        fit_ridge(xa_tr, yb_tr, rescale=True),
        fit_whitened_rotation(xa_tr, yb_tr),
        fit_shuffled_procrustes(xa_tr, yb_tr, seed=args.seed),
        fit_random_rotation(xa_tr, yb_tr, seed=args.seed),
    ]
    for m in maps_to_eval:
        mapped_te = m.transform(xa_te)
        acc, _, _ = evaluate_swaps(
            recip_loaded, test_pairs, mapped_te, best_lb,
            batch_size=args.batch_size, full_generation=True,
        )
        test_results[m.name] = acc

    # (c) Plato's Key evaluated at mKNN-selected layers
    mknn_map = fit_procrustes(
        donor_cache.keys_by_layer[mknn_la][train_idxs],
        recip_cache.keys_by_layer[mknn_lb][train_idxs],
        scale_mode="frobenius",
    )
    mapped_mknn_te = mknn_map.transform(donor_cache.keys_by_layer[mknn_la][test_donor_idxs])
    acc_mknn, _, _ = evaluate_swaps(
        recip_loaded, test_pairs, mapped_mknn_te, mknn_lb,
        batch_size=args.batch_size, full_generation=True,
    )
    test_results["mknn_selected_procrustes"] = acc_mknn

    # Save fitted Plato's Key rotation map in safe .safetensors format for the Fig. 1 interactive demo!
    plato_map = maps_to_eval[0]
    pair_slug = f"{args.donor.split('/')[-1]}__to__{args.recipient.split('/')[-1]}"
    map_path = results_dir / f"platos_key_map__{pair_slug}.safetensors"
    save_linear_map(
        map_path,
        plato_map,
        metadata={
            "donor_id": args.donor,
            "recipient_id": args.recipient,
            "donor_layer": best_la,
            "recipient_layer": best_lb,
        },
        weight_dtype=torch.float16,
    )

    retention = (
        100.0 * test_results["procrustes_frobenius"] / test_results["self_swap"]
        if test_results["self_swap"] > 0
        else 0.0
    )

    print("\n" + "=" * 68)
    print(f"TEST RESULTS: {args.donor} -> {args.recipient}")
    print(
        f"Selected layers: donor L{best_la}/{donor_cache.num_layers} "
        f"({100*best_la/donor_cache.num_layers:.0f}%) -> "
        f"recip L{best_lb}/{recip_cache.num_layers} "
        f"({100*best_lb/recip_cache.num_layers:.0f}%)"
    )
    print("-" * 68)
    for k, v in test_results.items():
        print(f"  {k:32s}: {100.0 * v:5.1f}%")
    print(f"  {'Retention vs self-swap':32s}: {retention:5.1f}%")
    print("=" * 68)

    # 7. Save JSON report & plots
    summary = {
        "donor": args.donor,
        "recipient": args.recipient,
        "dataset_tag": dataset_tag,
        "n_total_facts": len(facts),
        "n_donor_recalled": sum(donor_cache.recalled),
        "n_recipient_recalled": sum(recip_cache.recalled),
        "n_shared_recalled": len(shared_facts),
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "n_val_swaps": len(val_pairs),
        "n_test_swaps": len(test_pairs),
        "donor_num_layers": donor_cache.num_layers,
        "recipient_num_layers": recip_cache.num_layers,
        "donor_hidden_size": donor_cache.hidden_size,
        "recipient_hidden_size": recip_cache.hidden_size,
        "best_donor_layer": int(best_la),
        "best_recipient_layer": int(best_lb),
        "best_donor_depth_pct": round(100.0 * best_la / donor_cache.num_layers, 1),
        "best_recipient_depth_pct": round(100.0 * best_lb / recip_cache.num_layers, 1),
        "mknn_donor_layer": int(mknn_la),
        "mknn_recipient_layer": int(mknn_lb),
        "mknn_peak_score": float(mknn_grid[mknn_best_i, mknn_best_j]),
        "retention_pct_of_self_swap": round(retention, 1),
        "test_accuracy": {k: round(float(v), 4) for k, v in test_results.items()},
        "map_checkpoint": str(map_path),
    }
    report_path = results_dir / f"phase2_report__{pair_slug}.json"
    report_path.write_text(json.dumps(summary, indent=2))

    donor_short = args.donor.split("/")[-1]
    recip_short = args.recipient.split("/")[-1]
    sweep_plot = plot_layer_sweep_vs_mknn(
        donor_layers=sweep_d_layers,
        recipient_layers=sweep_r_layers,
        donor_num_layers=donor_cache.num_layers,
        recipient_num_layers=recip_cache.num_layers,
        transfer_grid=sweep_transfer,
        mknn_grid=sweep_mknn,
        donor_name=donor_short,
        recipient_name=recip_short,
        out_path=results_dir / f"fig_layer_sweep_vs_mknn__{pair_slug}.png",
    )
    comp_plot = plot_map_comparison(
        results=test_results,
        donor_name=donor_short,
        recipient_name=recip_short,
        subtitle=(
            f"Best layers L{best_la} ({summary['best_donor_depth_pct']}%) → "
            f"L{best_lb} ({summary['best_recipient_depth_pct']}%) | "
            f"{len(splits.train)} train facts, {len(test_pairs)} held-out swaps"
        ),
        out_path=results_dir / f"fig_map_comparison__{pair_slug}.png",
    )
    print(f"\nSaved report -> {report_path}")
    print(f"Saved plots  -> {sweep_plot}, {comp_plot}")

    del recip_loaded
    clear_memory(device)


if __name__ == "__main__":
    main()
