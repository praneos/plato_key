"""Run Phase 3 reproduction: 3-model chaining (Fig. 4a), PCA (Fig. 4b), and Dark Memories (Fig. 5).

Reuses cached Phase 2 keys and adds HuggingFaceTB/SmolLM2-1.7B as the third model family.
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
    fit_pca_procrustes,
    fit_procrustes,
    fit_random_rotation,
    fit_shuffled_procrustes,
)
from platos_key.models import candidate_layer_indices, load_causal_lm
from platos_key.plots import plot_dark_memories, plot_pca_and_chaining
from platos_key.swap import (
    Fact,
    evaluate_direct_recall_and_extract_keys,
    evaluate_swaps,
)


def extract_or_load(
    model_id: str,
    facts: list[Fact],
    dataset_tag: str,
    cache_root: Path,
    device: torch.device,
    batch_size: int = 64,
) -> ModelExtractionCache:
    if has_cache(cache_root, model_id, dataset_tag):
        print(f"[cache hit] {model_id}")
        return load_extraction_cache(cache_root, model_id, dataset_tag)

    t0 = time.time()
    print(f"\n[loading] {model_id} on {device} ...")
    loaded = load_causal_lm(model_id, device)
    layers = candidate_layer_indices(loaded.num_layers, include_early_for_mknn=True)
    print(f"  num_layers={loaded.num_layers}, hidden_size={loaded.hidden_size}, layers={layers}")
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


def find_best_layer_pair(
    donor_cache: ModelExtractionCache,
    recip_cache: ModelExtractionCache,
    recip_loaded,
    train_idxs: list[int],
    val_pairs,
    val_donor_idxs: list[int],
    batch_size: int = 64,
) -> tuple[int, int, float]:
    """Quick validation sweep over the 20%-45% peak depth window to pick (l_A, l_B)."""
    d_cand = [
        l for l in donor_cache.layer_indices
        if 0.18 <= l / donor_cache.num_layers <= 0.46
    ]
    r_cand = [
        l for l in recip_cache.layer_indices
        if 0.18 <= l / recip_cache.num_layers <= 0.46
    ]
    # Subsample every 2nd layer if >6 candidates so sweep runs in ~15 seconds
    if len(d_cand) > 6:
        d_cand = d_cand[::2]
    if len(r_cand) > 6:
        r_cand = r_cand[::2]

    best_acc, best_la, best_lb = -1.0, d_cand[0], r_cand[0]
    for la in d_cand:
        xa_tr = donor_cache.keys_by_layer[la][train_idxs]
        xa_va = donor_cache.keys_by_layer[la][val_donor_idxs]
        for lb in r_cand:
            yb_tr = recip_cache.keys_by_layer[lb][train_idxs]
            m = fit_procrustes(xa_tr, yb_tr, scale_mode="frobenius")
            acc, _, _ = evaluate_swaps(
                recip_loaded, val_pairs, m.transform(xa_va), lb,
                batch_size=batch_size, full_generation=False,
            )
            if acc > best_acc:
                best_acc, best_la, best_lb = acc, la, lb
    return best_la, best_lb, best_acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Plato's Key Phase 3: Chaining, PCA & Dark Memories")
    parser.add_argument("--model-a", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--model-b", default="HuggingFaceTB/SmolLM2-1.7B")
    parser.add_argument("--model-c", default="ibm-granite/granite-3.1-2b-base")
    parser.add_argument("--max-per-relation", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-swaps", type=int, default=400)
    parser.add_argument("--max-dark-misses", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face offline mode using local caches only.",
    )
    args = parser.parse_args()

    device = get_device("auto")
    dataset_tag = f"cf16_m{args.max_per_relation}_s{args.seed}"
    cache_root = args.artifacts_dir / "cache"
    results_dir = args.artifacts_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    facts = load_factual_dataset(max_per_relation=args.max_per_relation, seed=args.seed)
    fact_id_to_idx = {f.fact_id: i for i, f in enumerate(facts)}

    # 1. Load or extract caches for all 3 distinct model families
    caches: dict[str, ModelExtractionCache] = {}
    for mid in [args.model_a, args.model_b, args.model_c]:
        caches[mid] = extract_or_load(mid, facts, dataset_tag, cache_root, device, args.batch_size)

    short = {mid: mid.split("/")[-1] for mid in caches}

    # Shared facts across ALL THREE models (for clean apple-to-apples chaining A->B->C vs A->C)
    shared_3 = [
        f for i, f in enumerate(facts)
        if all(caches[mid].recalled[i] for mid in [args.model_a, args.model_b, args.model_c])
    ]
    print(f"\n3-way shared recalled facts across {list(short.values())}: {len(shared_3)}")
    splits_3 = split_facts_by_subject(
        shared_3, train_frac=0.70, val_frac=0.15, seed=args.seed,
        force_test_subjects={"France", "Germany", "Italy", "Japan", "Spain"},
    )
    print(
        f"3-way splits -> train={len(splits_3.train)}, val={len(splits_3.val)}, test={len(splits_3.test)}"
    )
    tr3_idxs = [fact_id_to_idx[f.fact_id] for f in splits_3.train]
    val3_pairs = build_within_relation_swap_pairs(splits_3.val, max_pairs=200, seed=args.seed)
    te3_pairs = build_within_relation_swap_pairs(splits_3.test, max_pairs=args.test_swaps, seed=args.seed + 1)
    val3_d_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in val3_pairs]
    te3_d_idxs = [fact_id_to_idx[p.donor_fact.fact_id] for p in te3_pairs]

    # Pick each model's canonical ~32% depth layer, or optimize per recipient cleanly!
    # For chaining A -> B -> C to share the exact intermediate representation space at B,
    # each model uses a single consistent key layer l_M (chosen around its optimal ~30-35% depth).
    # Let's pick each model's optimal key layer using validation transfer!
    best_layer: dict[str, int] = {}
    print("\nSelecting optimal key layer per model...")
    # Load C (Granite) first to find best layers for A->C and B->C, then run PCA & chaining into C!
    pca_ks = [16, 32, 64, 128, 256, 512, 1024]
    pca_results: dict[str, dict[str, float]] = {}
    pca_rel_for_plot: dict[str, list[float]] = {}
    chaining_records: list[dict] = []
    dark_records: list[dict] = []

    # Define 3-model chains grouped by recipient so each recipient model is loaded ONLY ONCE!
    # Recipient C (Granite): chains A->B->C and B->A->C, PCA on A->C, Dark Memories A->C
    # Recipient A (Qwen):    chains C->B->A and B->C->A, PCA on C->A, Dark Memories C->A
    # Recipient B (SmolLM2): chains A->C->B and C->A->B
    recipient_plans = [
        (args.model_c, [(args.model_a, args.model_b), (args.model_b, args.model_a)], args.model_a),
        (args.model_a, [(args.model_c, args.model_b), (args.model_b, args.model_c)], args.model_c),
        (args.model_b, [(args.model_a, args.model_c), (args.model_c, args.model_a)], None),
    ]

    # Pre-select one canonical key layer per model (~32% depth, refined by Phase 2 report if present)
    for mid, c in caches.items():
        best_layer[mid] = min(c.layer_indices, key=lambda l: abs(l / c.num_layers - 0.32))
    # If Phase 2 saved exact optimal layers for A->C, reuse them!
    p2_report = results_dir / f"phase2_report__{short[args.model_a]}__to__{short[args.model_c]}.json"
    if p2_report.exists():
        p2 = json.loads(p2_report.read_text())
        best_layer[args.model_a] = int(p2["best_donor_layer"])
        best_layer[args.model_c] = int(p2["best_recipient_layer"])
        print(
            f"Reusing Phase 2 optimal layers: {short[args.model_a]}=L{best_layer[args.model_a]}, "
            f"{short[args.model_c]}=L{best_layer[args.model_c]}"
        )

    # Also refine model B's layer quickly against C if needed
    for recip_id, chain_specs, dark_donor_id in recipient_plans:
        print(f"\n{'='*70}\nLoading recipient {short[recip_id]} for Phase 3 experiments...\n{'='*70}")
        recip_loaded = load_causal_lm(recip_id, device)

        # Refine model B layer on first pass (when recip is C)
        if recip_id == args.model_c:
            la_b, lb_c, val_acc_bc = find_best_layer_pair(
                caches[args.model_b], caches[args.model_c], recip_loaded,
                tr3_idxs, val3_pairs, val3_d_idxs, batch_size=args.batch_size,
            )
            best_layer[args.model_b] = la_b
            print(
                f"Selected {short[args.model_b]} key layer: L{la_b}/{caches[args.model_b].num_layers} "
                f"({100*la_b/caches[args.model_b].num_layers:.0f}% depth, val_acc={100*val_acc_bc:.1f}%)"
            )

        l_r = best_layer[recip_id]
        yr_tr = caches[recip_id].keys_by_layer[l_r][tr3_idxs]

        # ---- Experiment 3A: Chaining (A -> B -> C vs Direct A -> C) ----
        for src_id, mid_id in chain_specs:
            l_s = best_layer[src_id]
            l_m = best_layer[mid_id]

            xs_tr = caches[src_id].keys_by_layer[l_s][tr3_idxs]
            xm_tr = caches[mid_id].keys_by_layer[l_m][tr3_idxs]
            xs_te = caches[src_id].keys_by_layer[l_s][te3_d_idxs]

            map_direct = fit_procrustes(xs_tr, yr_tr, scale_mode="frobenius")
            map_sm = fit_procrustes(xs_tr, xm_tr, scale_mode="frobenius")
            map_mr = fit_procrustes(xm_tr, yr_tr, scale_mode="frobenius")
            map_chained = chain_maps(map_sm, map_mr)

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
                f"  [Chain] {label:48s} | chained={100*acc_chained:5.1f}% vs direct={100*acc_direct:5.1f}% "
                f"({pct:5.1f}% of direct)"
            )
            chaining_records.append(
                {
                    "chain": label,
                    "source": src_id,
                    "middle": mid_id,
                    "recipient": recip_id,
                    "layers": [l_s, l_m, l_r],
                    "direct_acc": round(acc_direct, 4),
                    "chained_acc": round(acc_chained, 4),
                    "pct_of_direct": round(pct, 1),
                }
            )

        # ---- Experiment 3B: PCA Compression (Fig. 4b) for primary pairs ----
        if dark_donor_id is not None:
            src_id = dark_donor_id
            l_s = best_layer[src_id]
            xs_tr = caches[src_id].keys_by_layer[l_s][tr3_idxs]
            xs_te = caches[src_id].keys_by_layer[l_s][te3_d_idxs]

            full_map = fit_procrustes(xs_tr, yr_tr, scale_mode="frobenius")
            acc_full, _, _ = evaluate_swaps(
                recip_loaded, te3_pairs, full_map.transform(xs_te), l_r,
                batch_size=args.batch_size, full_generation=True,
            )
            pair_lbl = f"{short[src_id]} → {short[recip_id]}"
            pca_results[pair_lbl] = {"full": round(acc_full, 4)}
            rel_list = []
            print(f"\n  [PCA Compression] {pair_lbl} (full rotation = {100*acc_full:.1f}%)")
            for k in pca_ks:
                pca_map = fit_pca_procrustes(xs_tr, yr_tr, n_components=k)
                acc_k, _, _ = evaluate_swaps(
                    recip_loaded, te3_pairs, pca_map.transform(xs_te), l_r,
                    batch_size=args.batch_size, full_generation=True,
                )
                rel = 100.0 * acc_k / acc_full if acc_full > 0 else 0.0
                pca_results[pair_lbl][str(k)] = round(acc_k, 4)
                rel_list.append(rel)
                print(f"    k={k:4d} PCs -> acc={100*acc_k:5.1f}% ({rel:5.1f}% of full)")
            pca_rel_for_plot[pair_lbl] = rel_list

            # ---- Experiment 3C: Dark Memories Recovery (Fig. 5) ----
            # Use full pairwise shared facts (between src_id and recip_id) to fit the best map,
            # then test on held-out subjects that donor recalls and recipient misses!
            pair_shared = [
                f for i, f in enumerate(facts)
                if caches[src_id].recalled[i] and caches[recip_id].recalled[i]
            ]
            pair_splits = split_facts_by_subject(pair_shared, train_frac=0.80, val_frac=0.10, seed=args.seed)
            train_subjects = {f.subject.lower() for f in pair_splits.train}
            pair_tr_idxs = [fact_id_to_idx[f.fact_id] for f in pair_splits.train]

            miss_facts = []
            miss_orig_preds = []
            for i, f in enumerate(facts):
                if (
                    caches[src_id].recalled[i]
                    and (not caches[recip_id].recalled[i])
                    and (f.subject.lower() not in train_subjects)
                ):
                    miss_facts.append(f)
                    miss_orig_preds.append(caches[recip_id].predictions[i])

            # Deterministically cap misses for fast MPS runtime
            rng = np.random.default_rng(args.seed)
            if len(miss_facts) > args.max_dark_misses:
                sel = sorted(rng.choice(len(miss_facts), size=args.max_dark_misses, replace=False).tolist())
                miss_facts = [miss_facts[idx] for idx in sel]
                miss_orig_preds = [miss_orig_preds[idx] for idx in sel]

            print(
                f"\n  [Dark Memories] {pair_lbl}: checking {len(miss_facts)} donor-known / recipient-missed facts..."
            )
            dm_items = identify_dark_memories(
                recipient=recip_loaded,
                miss_facts=miss_facts,
                original_preds=miss_orig_preds,
                train_facts=pair_splits.train,
                all_facts=facts,
                batch_size=args.batch_size,
                seed=args.seed,
            )
            dark_only = [d for d in dm_items if d.is_dark_memory]
            n_3shot = sum(d.passed_3shot for d in dm_items)
            n_para = sum(d.passed_paraphrase for d in dm_items)
            n_r50 = sum(d.passed_rank50 for d in dm_items)
            print(
                f"    Qualified dark memories: {len(dark_only)}/{len(dm_items)} "
                f"({100*len(dark_only)/max(1, len(dm_items)):.1f}%) "
                f"[3-shot={n_3shot}, paraphrase={n_para}, rank50={n_r50}]"
            )

            xs_pair_tr = caches[src_id].keys_by_layer[l_s][pair_tr_idxs]
            yr_pair_tr = caches[recip_id].keys_by_layer[l_r][pair_tr_idxs]
            dark_idxs = [fact_id_to_idx[d.fact.fact_id] for d in dark_only]
            xs_dark = caches[src_id].keys_by_layer[l_s][dark_idxs]

            plato_dm_map = fit_procrustes(xs_pair_tr, yr_pair_tr, scale_mode="frobenius")
            shuf_dm_map = fit_shuffled_procrustes(xs_pair_tr, yr_pair_tr, seed=args.seed)
            rand_dm_map = fit_random_rotation(xs_pair_tr, yr_pair_tr, seed=args.seed)

            rec_plato, preds_plato, hits_plato = evaluate_dark_memory_recovery(
                recip_loaded, dark_only, plato_dm_map.transform(xs_dark), l_r, args.batch_size
            )
            rec_shuf, _, _ = evaluate_dark_memory_recovery(
                recip_loaded, dark_only, shuf_dm_map.transform(xs_dark), l_r, args.batch_size
            )
            rec_rand, _, _ = evaluate_dark_memory_recovery(
                recip_loaded, dark_only, rand_dm_map.transform(xs_dark), l_r, args.batch_size
            )

            unlocked_examples = [
                {
                    "prompt": item.fact.prompt,
                    "subject": item.fact.subject,
                    "true_answer": item.fact.answer,
                    "recipient_original": item.original_recipient_pred.strip(),
                    "recipient_after_donor_key": pred.strip(),
                }
                for item, pred, hit in zip(dark_only, preds_plato, hits_plato)
                if hit
            ]
            print(
                f"    Recovery on dark memories -> Plato's Key: {sum(hits_plato)}/{len(dark_only)} "
                f"({100*rec_plato:.1f}%) | shuffled ctrl: {100*rec_shuf:.1f}% | random ctrl: {100*rec_rand:.1f}%"
            )
            for ex in unlocked_examples[:5]:
                print(
                    f"      UNLOCKED: {ex['prompt']!r} | orig={ex['recipient_original']!r} "
                    f"-> swapped={ex['recipient_after_donor_key']!r} (true={ex['true_answer']!r})"
                )

            dark_records.append(
                {
                    "pair": pair_lbl,
                    "n_misses_checked": len(dm_items),
                    "n_dark_memories": len(dark_only),
                    "dark_pct_of_misses": round(100.0 * len(dark_only) / max(1, len(dm_items)), 1),
                    "check_counts": {"3shot": n_3shot, "paraphrase": n_para, "rank50": n_r50},
                    "plato_recovered_count": int(sum(hits_plato)),
                    "plato_recovery_pct": round(100.0 * rec_plato, 1),
                    "shuffled_ctrl_pct": round(100.0 * rec_shuf, 1),
                    "random_ctrl_pct": round(100.0 * rec_rand, 1),
                    "sample_unlocked": unlocked_examples[:15],
                }
            )

        del recip_loaded
        clear_memory(device)

    # Save Phase 3 report and plots
    summary = {
        "models": [args.model_a, args.model_b, args.model_c],
        "selected_layers": {short[k]: int(v) for k, v in best_layer.items()},
        "n_3way_shared": len(shared_3),
        "chaining": chaining_records,
        "chaining_median_pct_of_direct": round(
            float(np.median([r["pct_of_direct"] for r in chaining_records])), 1
        ),
        "pca_components": pca_ks,
        "pca_results": pca_results,
        "dark_memories": dark_records,
    }
    report_path = results_dir / "phase3_report.json"
    report_path.write_text(json.dumps(summary, indent=2))

    fig4_path = plot_pca_and_chaining(
        pca_components=pca_ks,
        pca_rel_accs=pca_rel_for_plot,
        chain_labels=[r["chain"] for r in chaining_records],
        chain_pct_of_direct=[r["pct_of_direct"] for r in chaining_records],
        chain_direct_accs=[r["direct_acc"] for r in chaining_records],
        chain_chained_accs=[r["chained_acc"] for r in chaining_records],
        out_path=results_dir / "fig4_chaining_and_pca.png",
    )
    fig5_path = plot_dark_memories(
        pair_labels=[r["pair"] for r in dark_records],
        plato_recovery_pcts=[r["plato_recovery_pct"] for r in dark_records],
        shuffled_ctrl_pcts=[r["shuffled_ctrl_pct"] for r in dark_records],
        random_ctrl_pcts=[r["random_ctrl_pct"] for r in dark_records],
        dark_counts=[(r["n_dark_memories"], r["n_misses_checked"]) for r in dark_records],
        out_path=results_dir / "fig5_dark_memories.png",
    )
    print(f"\nPhase 3 complete!")
    print(f"  Report -> {report_path}")
    print(f"  Fig 4  -> {fig4_path}")
    print(f"  Fig 5  -> {fig5_path}")


if __name__ == "__main__":
    main()
