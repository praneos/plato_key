"""Run the live Figure 1 swap: inject donor's rotated 'France' key into recipient's 'Germany' state."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch

from platos_key.device import clear_memory, get_device
from platos_key.maps import load_linear_map
from platos_key.models import find_subject_last_token_index, get_decoder_layers, load_causal_lm


@torch.no_grad()
def extract_single_key(loaded, prompt: str, subject: str, layer_idx: int) -> torch.Tensor:
    ids, subj_idx = find_subject_last_token_index(loaded.tokenizer, prompt, subject)
    input_ids = torch.tensor([ids], dtype=torch.long, device=loaded.device)
    captured = {}

    def hook_fn(module, module_input, module_output):
        hidden = module_output[0] if isinstance(module_output, tuple) else module_output
        captured["key"] = hidden[0, subj_idx, :].detach().float().cpu()

    handle = get_decoder_layers(loaded.model)[layer_idx].register_forward_hook(hook_fn)
    try:
        loaded.model(input_ids=input_ids, use_cache=False)
    finally:
        handle.remove()
    return captured["key"]


@torch.no_grad()
def generate_with_optional_swap(
    loaded,
    prompt: str,
    subject: str,
    layer_idx: int,
    mapped_key: torch.Tensor | None = None,
    max_new_tokens: int = 5,
) -> tuple[str, list[tuple[str, float]]]:
    ids, subj_idx = find_subject_last_token_index(loaded.tokenizer, prompt, subject)
    input_ids = torch.tensor([ids], dtype=torch.long, device=loaded.device)
    handle = None

    if mapped_key is not None:
        def swap_hook(module, module_input, module_output):
            if isinstance(module_output, tuple):
                hidden = module_output[0]
                if hidden.shape[1] <= 1:
                    return module_output
                hidden = hidden.clone()
                hidden[0, subj_idx, :] = mapped_key.to(device=hidden.device, dtype=hidden.dtype)
                return (hidden,) + module_output[1:]
            else:
                hidden = module_output
                if hidden.shape[1] <= 1:
                    return hidden
                hidden = hidden.clone()
                hidden[0, subj_idx, :] = mapped_key.to(device=hidden.device, dtype=hidden.dtype)
                return hidden

        handle = get_decoder_layers(loaded.model)[layer_idx].register_forward_hook(swap_hook)

    try:
        # Top-3 next-token probabilities
        out = loaded.model(input_ids=input_ids, use_cache=False)
        probs = torch.softmax(out.logits[0, -1, :].float(), dim=-1)
        top_p, top_i = torch.topk(probs, k=3)
        top3 = [
            (loaded.tokenizer.decode([idx.item()]), float(p.item()))
            for p, idx in zip(top_p, top_i)
        ]

        # Greedy short continuation
        gen = loaded.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=loaded.tokenizer.pad_token_id,
        )
        completion = loaded.tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=True)
    finally:
        if handle is not None:
            handle.remove()

    return completion, top3


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Figure 1 France->Germany swap demo")
    parser.add_argument(
        "--map-ckpt",
        type=Path,
        required=True,
        help="Path to saved platos_key_map__*.safetensors (or legacy .pt)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face offline mode using local caches only.",
    )
    args = parser.parse_args()

    plato_map, meta = load_linear_map(args.map_ckpt)
    donor_id = meta["donor_id"]
    recip_id = meta["recipient_id"]
    l_a = int(meta["donor_layer"])
    l_b = int(meta["recipient_layer"])
    device = get_device("auto")

    examples = [
        ("The capital of France is", "France", "The capital of Germany is", "Germany"),
        ("The capital of Japan is", "Japan", "The capital of Italy is", "Italy"),
        ("The capital of Spain is", "Spain", "The capital of Germany is", "Germany"),
        ("The capital of Italy is", "Italy", "The capital of France is", "France"),
    ]

    # Step 1: Extract donor keys
    print(f"Loading donor {donor_id} (layer L{l_a}) on {device}...")
    donor = load_causal_lm(donor_id, device)
    donor_keys = [
        extract_single_key(donor, d_prompt, d_subj, l_a)
        for d_prompt, d_subj, _, _ in examples
    ]
    del donor
    clear_memory(device)

    # Step 2: Patch mapped keys into recipient
    print(f"Loading recipient {recip_id} (layer L{l_b}) on {device}...\n")
    recip = load_causal_lm(recip_id, device)

    print("=" * 78)
    print(f"LIVE FIG. 1 DEMO | Donor: {donor_id} (L{l_a}) -> Recipient: {recip_id} (L{l_b})")
    print("=" * 78)
    for (d_prompt, d_subj, r_prompt, r_subj), x_donor in zip(examples, donor_keys):
        y_hat = plato_map.transform(x_donor)
        orig_text, orig_top3 = generate_with_optional_swap(recip, r_prompt, r_subj, l_b, None)
        swap_text, swap_top3 = generate_with_optional_swap(recip, r_prompt, r_subj, l_b, y_hat)
        print(f"Recipient prompt : {r_prompt!r}  (swapping {r_subj!r} <- donor's {d_subj!r})")
        print(f"  Original       : {orig_text!r:18s} | top-3: {[(t, round(p, 2)) for t, p in orig_top3]}")
        print(f"  After swap     : {swap_text!r:18s} | top-3: {[(t, round(p, 2)) for t, p in swap_top3]}")
        print("-" * 78)

    del recip
    clear_memory(device)


if __name__ == "__main__":
    main()
