"""Load frozen causal LMs, find decoder layers, and find subject tokens."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from .device import get_model_dtype


@dataclass
class LoadedModel:
    model_id: str
    model: nn.Module
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    num_layers: int
    hidden_size: int


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of transformer decoder layers for common HF models."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise ValueError(f"Unsupported model architecture for layer lookup: {type(model).__name__}")


def load_causal_lm(model_id: str, device: torch.device) -> LoadedModel:
    """Load a frozen causal LM and fast tokenizer onto `device`."""
    dtype = get_model_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Right-padding keeps RoPE position IDs equal to batch_size=1.
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_decoder_layers(model)
    hidden_size = int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))
    return LoadedModel(
        model_id=model_id,
        model=model,
        tokenizer=tokenizer,
        device=device,
        num_layers=len(layers),
        hidden_size=hidden_size,
    )


def find_subject_last_token_index(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    subject: str,
) -> tuple[list[int], int]:
    """Tokenize `prompt` and find the index of the last character of `subject`.

    Uses fast-tokenizer character offsets to handle multi-token subjects and BOS tokens.
    """
    char_start = prompt.find(subject)
    if char_start == -1:
        raise ValueError(f"Subject {subject!r} not found inside prompt {prompt!r}")
    char_end = char_start + len(subject)  # exclusive

    encoded = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
    input_ids: list[int] = encoded["input_ids"]
    offsets: list[tuple[int, int]] = encoded["offset_mapping"]

    target_char = char_end - 1
    subj_last_idx: int | None = None
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == tok_end:
            # Skip special tokens such as BOS.
            continue
        if tok_start <= target_char < tok_end:
            subj_last_idx = idx
            break
        if tok_end <= char_end:
            subj_last_idx = idx

    if subj_last_idx is None:
        raise RuntimeError(
            f"Failed to locate last token of subject {subject!r} in prompt {prompt!r} (offsets={offsets})"
        )
    return input_ids, subj_last_idx


def candidate_layer_indices(num_layers: int, include_early_for_mknn: bool = True) -> list[int]:
    """Return candidate layer indices for early mKNN checks and mid-layer transfer.

    mKNN peaks in the first 5-10% of depth.
    Functional transfer peaks at 22-38% of depth.
    """
    # Include every layer from 15% to 50% depth around the transfer peak.
    lo = max(0, int(0.15 * num_layers))
    hi = min(num_layers - 1, int(0.50 * num_layers))
    layers = set(range(lo, hi + 1))

    if include_early_for_mknn:
        # Add early layers (0, 1, 5%, 10%) and two later reference layers (60%, 75%).
        layers.update([0, 1, max(1, int(0.05 * num_layers)), max(2, int(0.10 * num_layers))])
        layers.add(min(num_layers - 1, int(0.60 * num_layers)))
        layers.add(min(num_layers - 1, int(0.75 * num_layers)))

    return sorted(l for l in layers if 0 <= l < num_layers)
