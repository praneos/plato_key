"""Extract keys in batches, check direct recall, and evaluate swap hooks."""

from __future__ import annotations

from dataclasses import dataclass
import torch
from tqdm import tqdm

from .models import LoadedModel, find_subject_last_token_index, get_decoder_layers


@dataclass(frozen=True)
class Fact:
    fact_id: str
    relation_id: str
    relation_name: str
    template: str
    subject: str
    answer: str
    prompt: str


@dataclass(frozen=True)
class SwapPair:
    """Swap donor_fact's subject key into recipient_fact's prompt."""

    donor_fact: Fact
    recipient_fact: Fact


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().lower().split())


def answer_matches(prediction: str, target: str) -> bool:
    """Return True if `prediction` starts with `target` at a word boundary."""
    pred_norm = normalize_answer(prediction)
    targ_norm = normalize_answer(target)
    if not pred_norm or not targ_norm:
        return False
    if pred_norm == targ_norm:
        return True
    if pred_norm.startswith(targ_norm):
        next_ch = pred_norm[len(targ_norm)]
        return not next_ch.isalnum()
    return False


def is_answer_prefix_token(
    tokenizer,
    next_token_id: int,
    target_answer: str,
) -> bool:
    """Return True if `next_token_id` could start `target_answer` (triggers full decode).

    Accepts 1-2 character BPE subword prefixes such as `' R'` for `'Rome'` or `' D'` for `'Dutch'`.
    """
    decoded = tokenizer.decode([next_token_id]).strip().lower()
    target = normalize_answer(target_answer)
    if not decoded or not target:
        return False
    if target.startswith(decoded):
        return True
    if decoded.startswith(target):
        rest = decoded[len(target):]
        return (not rest) or (not rest[0].isalnum())
    return False


def _expected_first_token_ids(tokenizer, target_answer: str) -> set[int]:
    """Return the tokenizer's first token IDs for `target_answer` with and without a leading space."""
    ans = target_answer.strip()
    if not ans:
        return set()
    ids: set[int] = set()
    for variant in (" " + ans, ans):
        toks = tokenizer.encode(variant, add_special_tokens=False)
        if toks:
            ids.add(int(toks[0]))
    return ids


def first_token_matches(
    tokenizer,
    next_token_id: int,
    target_answer: str,
    expected_ids: set[int] | None = None,
) -> bool:
    """Fast 1-token proxy for validation layer sweeps (`full_generation=False`).

    Matches either the tokenizer's exact first token ID for `target_answer` (handling
    short BPE subwords like `' R'` for `'Rome'`) or a safe >=3-char prefix / word-boundary match.
    """
    if expected_ids is None:
        expected_ids = _expected_first_token_ids(tokenizer, target_answer)
    if int(next_token_id) in expected_ids:
        return True
    decoded = tokenizer.decode([next_token_id]).strip().lower()
    target = normalize_answer(target_answer)
    if not decoded or not target:
        return False
    if target.startswith(decoded) and len(decoded) >= min(3, len(target)):
        return True
    if decoded.startswith(target):
        rest = decoded[len(target):]
        return (not rest) or (not rest[0].isalnum())
    return False


def _prepare_batch(
    loaded: LoadedModel,
    prompts: list[str],
    subjects: list[str],
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Right-pad a batch of prompts and return (input_ids, attention_mask, subj_idxs, last_idxs)."""
    pad_id = loaded.tokenizer.pad_token_id
    all_ids: list[list[int]] = []
    subj_idxs: list[int] = []
    last_idxs: list[int] = []

    for prompt, subj in zip(prompts, subjects):
        ids, s_idx = find_subject_last_token_index(loaded.tokenizer, prompt, subj)
        all_ids.append(ids)
        subj_idxs.append(s_idx)
        last_idxs.append(len(ids) - 1)

    max_len = max(len(ids) for ids in all_ids)
    batch_ids = torch.full((len(all_ids), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(all_ids), max_len), dtype=torch.long)
    for i, ids in enumerate(all_ids):
        batch_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, : len(ids)] = 1

    return (
        batch_ids.to(loaded.device),
        attn_mask.to(loaded.device),
        subj_idxs,
        last_idxs,
    )


@torch.no_grad()
def evaluate_direct_recall_and_extract_keys(
    loaded: LoadedModel,
    facts: list[Fact],
    layer_indices: list[int],
    batch_size: int = 32,
    max_new_tokens: int = 6,
    check_multitoken_recall: bool = True,
    show_progress: bool = True,
) -> tuple[list[bool], list[str], dict[int, torch.Tensor]]:
    """Single batched pass to BOTH check direct recall AND extract subject keys across `layer_indices`.

    Returns:
        recalled: list[bool] of length len(facts)
        predictions: list[str] of length len(facts)
        keys_by_layer: dict[layer_idx -> Tensor[len(facts), hidden_size] in float16 on CPU]
    """
    layers = get_decoder_layers(loaded.model)
    n = len(facts)
    keys_by_layer = {
        l_idx: torch.empty((n, loaded.hidden_size), dtype=torch.float16)
        for l_idx in layer_indices
    }
    recalled: list[bool] = [False] * n
    predictions: list[str] = [""] * n

    current_subj_idxs: list[int] = []
    current_start: int = 0

    def make_capture_hook(l_idx: int):
        def hook_fn(module, module_input, module_output):
            hidden = module_output[0] if isinstance(module_output, tuple) else module_output
            # Only capture on the prefill forward pass (seq_len > 1)
            if hidden.shape[1] <= 1:
                return
            bsz = hidden.shape[0]
            batch_arange = torch.arange(bsz, device=hidden.device)
            subj_t = torch.tensor(current_subj_idxs, device=hidden.device, dtype=torch.long)
            vecs = hidden[batch_arange, subj_t, :].detach().to(dtype=torch.float16, device="cpu")
            keys_by_layer[l_idx][current_start : current_start + bsz] = vecs
        return hook_fn

    handles = [layers[l_idx].register_forward_hook(make_capture_hook(l_idx)) for l_idx in layer_indices]

    try:
        iterator = range(0, n, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Extract+Recall ({loaded.model_id.split('/')[-1]})")

        for start in iterator:
            end = min(n, start + batch_size)
            batch_facts = facts[start:end]
            prompts = [f.prompt for f in batch_facts]
            subjects = [f.subject for f in batch_facts]

            input_ids, attn_mask, subj_idxs, last_idxs = _prepare_batch(loaded, prompts, subjects)
            current_subj_idxs = subj_idxs
            current_start = start

            # Prefill forward pass: captures all layer keys AND gives next-token logits
            outputs = loaded.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits = outputs.logits  # [B, T, V]
            bsz = logits.shape[0]
            batch_arange = torch.arange(bsz, device=logits.device)
            last_t = torch.tensor(last_idxs, device=logits.device, dtype=torch.long)
            first_next_ids = logits[batch_arange, last_t, :].argmax(dim=-1).tolist()

            # Fast first-token filter: only run short greedy generation on items whose first token
            # looks promising (or multi-token targets) to verify full-string accuracy cleanly!
            need_gen_local: list[int] = []
            for local_i, (fact, tok_id) in enumerate(zip(batch_facts, first_next_ids)):
                tok_str = loaded.tokenizer.decode([tok_id])
                predictions[start + local_i] = tok_str
                if answer_matches(tok_str, fact.answer):
                    recalled[start + local_i] = True
                elif check_multitoken_recall and is_answer_prefix_token(
                    loaded.tokenizer, tok_id, fact.answer
                ):
                    need_gen_local.append(local_i)

            if need_gen_local:
                # Temporarily disable capture hooks during multi-token verification
                for h in handles:
                    h.remove()
                handles = []
                # Left-pad the subset for clean batched greedy generation
                old_side = loaded.tokenizer.padding_side
                loaded.tokenizer.padding_side = "left"
                try:
                    sub_prompts = [batch_facts[i].prompt for i in need_gen_local]
                    enc = loaded.tokenizer(sub_prompts, return_tensors="pt", padding=True).to(loaded.device)
                    gen_ids = loaded.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=loaded.tokenizer.pad_token_id,
                    )
                    prompt_len = enc["input_ids"].shape[1]
                    for j, local_i in enumerate(need_gen_local):
                        gen_text = loaded.tokenizer.decode(
                            gen_ids[j, prompt_len:], skip_special_tokens=True
                        )
                        predictions[start + local_i] = gen_text
                        recalled[start + local_i] = answer_matches(gen_text, batch_facts[local_i].answer)
                finally:
                    loaded.tokenizer.padding_side = old_side
                    handles = [
                        layers[l_idx].register_forward_hook(make_capture_hook(l_idx))
                        for l_idx in layer_indices
                    ]
    finally:
        for h in handles:
            h.remove()

    return recalled, predictions, keys_by_layer


@torch.no_grad()
def evaluate_swaps(
    recipient: LoadedModel,
    swap_pairs: list[SwapPair],
    mapped_donor_keys: torch.Tensor,  # [len(swap_pairs), hidden_size]
    layer_idx: int,
    batch_size: int = 32,
    full_generation: bool = False,
    max_new_tokens: int = 6,
    show_progress: bool = False,
) -> tuple[float, list[str], list[bool]]:
    """Patch `mapped_donor_keys` into `recipient` at `layer_idx` and measure transfer accuracy.

    Transfer accuracy = % of swaps where the recipient generates `donor_fact.answer`.
    """
    n = len(swap_pairs)
    if n == 0:
        return 0.0, [], []

    layers = get_decoder_layers(recipient.model)
    preds: list[str] = [""] * n
    hits: list[bool] = [False] * n
    expected_ids_cache: dict[str, set[int]] = {}
    if not full_generation:
        for p in swap_pairs:
            ans = p.donor_fact.answer
            if ans not in expected_ids_cache:
                expected_ids_cache[ans] = _expected_first_token_ids(recipient.tokenizer, ans)

    current_subj_idxs: list[int] = []
    current_patch_vecs: torch.Tensor | None = None

    def swap_hook(module, module_input, module_output):
        nonlocal current_patch_vecs
        if isinstance(module_output, tuple):
            hidden = module_output[0]
            if hidden.shape[1] <= 1:
                return module_output
            hidden = hidden.clone()
            bsz = hidden.shape[0]
            batch_arange = torch.arange(bsz, device=hidden.device)
            subj_t = torch.tensor(current_subj_idxs, device=hidden.device, dtype=torch.long)
            hidden[batch_arange, subj_t, :] = current_patch_vecs.to(
                device=hidden.device, dtype=hidden.dtype
            )
            return (hidden,) + module_output[1:]
        else:
            hidden = module_output
            if hidden.shape[1] <= 1:
                return hidden
            hidden = hidden.clone()
            bsz = hidden.shape[0]
            batch_arange = torch.arange(bsz, device=hidden.device)
            subj_t = torch.tensor(current_subj_idxs, device=hidden.device, dtype=torch.long)
            hidden[batch_arange, subj_t, :] = current_patch_vecs.to(
                device=hidden.device, dtype=hidden.dtype
            )
            return hidden

    handle = layers[layer_idx].register_forward_hook(swap_hook)

    try:
        iterator = range(0, n, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=f"Swap eval (layer {layer_idx})")

        for start in iterator:
            end = min(n, start + batch_size)
            batch_pairs = swap_pairs[start:end]
            prompts = [p.recipient_fact.prompt for p in batch_pairs]
            subjects = [p.recipient_fact.subject for p in batch_pairs]

            input_ids, attn_mask, subj_idxs, last_idxs = _prepare_batch(recipient, prompts, subjects)
            current_subj_idxs = subj_idxs
            current_patch_vecs = mapped_donor_keys[start:end]

            outputs = recipient.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits = outputs.logits
            bsz = logits.shape[0]
            batch_arange = torch.arange(bsz, device=logits.device)
            last_t = torch.tensor(last_idxs, device=logits.device, dtype=torch.long)
            first_next_ids = logits[batch_arange, last_t, :].argmax(dim=-1).tolist()

            verify_local: list[int] = []
            for local_i, (pair, tok_id) in enumerate(zip(batch_pairs, first_next_ids)):
                tok_str = recipient.tokenizer.decode([tok_id])
                preds[start + local_i] = tok_str
                if answer_matches(tok_str, pair.donor_fact.answer):
                    hits[start + local_i] = True
                elif full_generation and is_answer_prefix_token(
                    recipient.tokenizer, tok_id, pair.donor_fact.answer
                ):
                    verify_local.append(local_i)
                elif (not full_generation) and first_token_matches(
                    recipient.tokenizer,
                    tok_id,
                    pair.donor_fact.answer,
                    expected_ids=expected_ids_cache.get(pair.donor_fact.answer),
                ):
                    hits[start + local_i] = True

            # Optional multi-token verification with left-padded greedy decode for exactness
            if full_generation and verify_local:
                old_side = recipient.tokenizer.padding_side
                recipient.tokenizer.padding_side = "left"
                try:
                    sub_pairs = [batch_pairs[i] for i in verify_local]
                    sub_prompts = [p.recipient_fact.prompt for p in sub_pairs]
                    enc = recipient.tokenizer(sub_prompts, return_tensors="pt", padding=True)
                    pad_id = recipient.tokenizer.pad_token_id
                    # Compute left-padded subject token indices
                    lp_subj_idxs = []
                    for j, pair in enumerate(sub_pairs):
                        ids_raw, s_raw = find_subject_last_token_index(
                            recipient.tokenizer,
                            pair.recipient_fact.prompt,
                            pair.recipient_fact.subject,
                        )
                        # Compute offset from raw prompt length (safe even when pad_id == eos_id)
                        pad_offset = enc["input_ids"].shape[1] - len(ids_raw)
                        lp_subj_idxs.append(pad_offset + s_raw)

                    current_subj_idxs = lp_subj_idxs
                    current_patch_vecs = mapped_donor_keys[[start + i for i in verify_local]]
                    enc = enc.to(recipient.device)
                    gen_ids = recipient.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                    prompt_len = enc["input_ids"].shape[1]
                    for j, local_i in enumerate(verify_local):
                        gen_text = recipient.tokenizer.decode(
                            gen_ids[j, prompt_len:], skip_special_tokens=True
                        )
                        preds[start + local_i] = gen_text
                        hits[start + local_i] = answer_matches(
                            gen_text, batch_pairs[local_i].donor_fact.answer
                        )
                finally:
                    recipient.tokenizer.padding_side = old_side
    finally:
        handle.remove()

    accuracy = sum(hits) / n
    return accuracy, preds, hits
