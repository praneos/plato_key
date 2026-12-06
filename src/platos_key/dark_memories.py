"""Find dark memories and test same-subject donor key recovery (Fig. 5).

A donor-known, recipient-missed fact is a dark memory if the recipient passes
at least one of three checks:
  1. Correct answer with 3 in-context examples from the same relation.
  2. Correct answer with a paraphrased prompt for the same relation.
  3. True answer ranks #1 among up to 50 answers in the same relation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
import torch
from tqdm import tqdm

from .models import LoadedModel
from .swap import Fact, SwapPair, answer_matches, evaluate_swaps


PARAPHRASE_TEMPLATES: dict[str, str] = {
    "P36": "{subject}'s capital city is",
    "P30": "Which continent is {subject} in? It is in",
    "P17": "In which country is {subject} located? It is located in",
    "P37": "People in {subject} officially speak",
    "P103": "The first language of {subject} is",
    "P1412": "{subject} speaks the language of",
    "P27": "The nationality of {subject} is from",
    "P19": "The birthplace of {subject} is",
    "P20": "{subject} passed away in",
    "P159": "{subject} is headquartered in",
    "P176": "The company that makes {subject} is",
    "P178": "The creator and developer of {subject} is",
    "P495": "The country of origin of {subject} is",
    "P449": "The television network that first broadcast {subject} was",
    "P641": "The sport played professionally by {subject} is",
    "P136": "The musical genre of {subject} is",
}


@dataclass
class DarkMemoryItem:
    fact: Fact
    original_recipient_pred: str
    passed_3shot: bool
    passed_paraphrase: bool
    passed_rank50: bool

    @property
    def is_dark_memory(self) -> bool:
        return self.passed_3shot or self.passed_paraphrase or self.passed_rank50


@torch.no_grad()
def _batch_greedy_check(
    loaded: LoadedModel,
    prompts: list[str],
    targets: list[str],
    batch_size: int = 32,
    max_new_tokens: int = 6,
    desc: str = "DarkMem check",
) -> list[bool]:
    """Run batched left-padded greedy generation and check normalized answer match."""
    old_side = loaded.tokenizer.padding_side
    loaded.tokenizer.padding_side = "left"
    results: list[bool] = [False] * len(prompts)
    try:
        for start in tqdm(range(0, len(prompts), batch_size), desc=desc, leave=False):
            end = min(len(prompts), start + batch_size)
            sub_prompts = prompts[start:end]
            enc = loaded.tokenizer(sub_prompts, return_tensors="pt", padding=True).to(loaded.device)
            gen_ids = loaded.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=loaded.tokenizer.pad_token_id,
            )
            p_len = enc["input_ids"].shape[1]
            for j in range(end - start):
                txt = loaded.tokenizer.decode(gen_ids[j, p_len:], skip_special_tokens=True)
                results[start + j] = answer_matches(txt, targets[start + j])
    finally:
        loaded.tokenizer.padding_side = old_side
    return results


@torch.no_grad()
def _score_multitoken_candidates(
    loaded: LoadedModel,
    items: list[tuple[list[int], list[int]]],  # (prompt_ids, cand_tok_ids)
    batch_size: int = 64,
) -> list[float]:
    """Compute exact teacher-forced mean log-probability for each `(prompt_ids, cand_tok_ids)`."""
    if not items:
        return []
    pad_id = loaded.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0
    scores: list[float] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        seqs = [p_ids + c_ids for p_ids, c_ids in chunk]
        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, : len(seq)] = 1

        logits = loaded.model(
            input_ids=input_ids.to(loaded.device),
            attention_mask=attn_mask.to(loaded.device),
            use_cache=False,
        ).logits  # [B, T, V]
        log_probs = torch.log_softmax(logits.float(), dim=-1).cpu()
        for i, (p_ids, c_ids) in enumerate(chunk):
            p_len = len(p_ids)
            total = 0.0
            for j, tok_id in enumerate(c_ids):
                total += float(log_probs[i, p_len - 1 + j, tok_id].item())
            scores.append(total / max(1, len(c_ids)))
    return scores


@torch.no_grad()
def _check_rank50(
    loaded: LoadedModel,
    miss_facts: list[Fact],
    all_facts: list[Fact],
    max_candidates: int = 50,
    seed: int = 42,
    batch_size: int = 64,
) -> list[bool]:
    """Check if the correct answer strictly ranks #1 among up to 50 answers in the same relation.

    Single-token candidates use the prompt's next-token log-probability directly.
    Multi-token candidates use exact batched teacher-forced mean log-probability on the same scale.
    """
    rng = random.Random(seed)
    answers_by_rel: dict[str, list[str]] = defaultdict(list)
    seen_by_rel: dict[str, set[str]] = defaultdict(set)
    for f in all_facts:
        norm = f.answer.strip().lower()
        if norm and norm not in seen_by_rel[f.relation_id]:
            seen_by_rel[f.relation_id].add(norm)
            answers_by_rel[f.relation_id].append(f.answer.strip())

    # Pre-tokenize candidate answers with leading space (matching completion style)
    cand_toks: dict[str, list[int]] = {}
    for ans_list in answers_by_rel.values():
        for ans in ans_list:
            if ans not in cand_toks:
                toks = loaded.tokenizer.encode(" " + ans, add_special_tokens=False)
                cand_toks[ans] = toks if toks else loaded.tokenizer.encode(ans, add_special_tokens=False)

    results: list[bool] = [False] * len(miss_facts)
    if not miss_facts:
        return results

    old_side = loaded.tokenizer.padding_side
    loaded.tokenizer.padding_side = "right"
    try:
        prompt_ids_all: list[list[int]] = [
            loaded.tokenizer.encode(f.prompt, add_special_tokens=True) for f in miss_facts
        ]
        # 1. Single-pass next-token log-probabilities for all single-token candidates
        next_logprobs_all: list[torch.Tensor] = []
        for start in tqdm(range(0, len(miss_facts), batch_size), desc="DarkMem rank-50 (1-tok)", leave=False):
            end = min(len(miss_facts), start + batch_size)
            batch = miss_facts[start:end]
            enc = loaded.tokenizer([f.prompt for f in batch], return_tensors="pt", padding=True)
            attn = enc["attention_mask"]
            last_idxs = (attn.sum(dim=1) - 1).tolist()
            out = loaded.model(
                input_ids=enc["input_ids"].to(loaded.device),
                attention_mask=attn.to(loaded.device),
                use_cache=False,
            )
            b_arange = torch.arange(len(batch), device=loaded.device)
            last_t = torch.tensor(last_idxs, device=loaded.device, dtype=torch.long)
            lps = torch.log_softmax(out.logits[b_arange, last_t, :].float(), dim=-1).cpu()
            for j in range(len(batch)):
                next_logprobs_all.append(lps[j])

        # 2. Assemble per-fact candidates; score 1-token candidates now, queue multi-token ones
        per_fact_scores: list[list[float]] = []
        mt_jobs: list[tuple[list[int], list[int]]] = []
        mt_locs: list[tuple[int, int]] = []  # (fact_idx, cand_idx)

        for fact_idx, fact in enumerate(miss_facts):
            pool = [a for a in answers_by_rel[fact.relation_id] if a.lower() != fact.answer.strip().lower()]
            if len(pool) > max_candidates - 1:
                distractors = rng.sample(pool, max_candidates - 1)
            else:
                distractors = pool
            candidates = [fact.answer.strip()] + distractors

            lp_row = next_logprobs_all[fact_idx]
            p_ids = prompt_ids_all[fact_idx]
            scores = [-1e9] * len(candidates)
            for c_idx, cand in enumerate(candidates):
                toks = cand_toks.get(cand)
                if toks is None:
                    toks = loaded.tokenizer.encode(" " + cand, add_special_tokens=False)
                    if not toks:
                        toks = loaded.tokenizer.encode(cand, add_special_tokens=False)
                    cand_toks[cand] = toks
                if not toks:
                    continue
                if len(toks) == 1:
                    scores[c_idx] = float(lp_row[toks[0]].item())
                else:
                    mt_jobs.append((p_ids, toks))
                    mt_locs.append((fact_idx, c_idx))
            per_fact_scores.append(scores)

        # 3. Exact batched teacher-forced scoring for all multi-token candidates
        if mt_jobs:
            mt_scores: list[float] = []
            for start in tqdm(range(0, len(mt_jobs), batch_size), desc="DarkMem rank-50 (multi-tok)", leave=False):
                mt_scores.extend(
                    _score_multitoken_candidates(loaded, mt_jobs[start : start + batch_size], batch_size=batch_size)
                )
            for (fact_idx, c_idx), val in zip(mt_locs, mt_scores):
                per_fact_scores[fact_idx][c_idx] = val

        # 4. Require strict #1 rank (no index-0 tie bias)
        for fact_idx, scores in enumerate(per_fact_scores):
            if len(scores) <= 1:
                results[fact_idx] = len(scores) == 1
            else:
                results[fact_idx] = scores[0] > max(scores[1:])
    finally:
        loaded.tokenizer.padding_side = old_side
    return results


def identify_dark_memories(
    recipient: LoadedModel,
    miss_facts: list[Fact],
    original_preds: list[str],
    train_facts: list[Fact],
    all_facts: list[Fact],
    batch_size: int = 32,
    seed: int = 42,
) -> list[DarkMemoryItem]:
    """Run all three dark-memory qualification checks from Plato's Key Section 3."""
    if not miss_facts:
        return []

    rng = random.Random(seed)
    train_by_rel: dict[str, list[Fact]] = defaultdict(list)
    for f in train_facts:
        train_by_rel[f.relation_id].append(f)

    # Check 1: 3-shot in-context prompts
    prompts_3shot: list[str] = []
    targets: list[str] = []
    for fact in miss_facts:
        pool = [
            f
            for f in train_by_rel[fact.relation_id]
            if f.subject.lower() != fact.subject.lower()
            and f.answer.lower() != fact.answer.lower()
        ]
        shots = rng.sample(pool, min(3, len(pool))) if pool else []
        prefix = "\n".join(f"{s.prompt} {s.answer}." for s in shots)
        full_p = f"{prefix}\n{fact.prompt}" if prefix else fact.prompt
        prompts_3shot.append(full_p)
        targets.append(fact.answer)

    passed_3shot = _batch_greedy_check(
        recipient, prompts_3shot, targets, batch_size=batch_size, desc="DarkMem 3-shot"
    )

    # Check 2: Paraphrased prompts
    prompts_para = [
        PARAPHRASE_TEMPLATES.get(f.relation_id, f.template).format(subject=f.subject)
        for f in miss_facts
    ]
    passed_para = _batch_greedy_check(
        recipient, prompts_para, targets, batch_size=batch_size, desc="DarkMem paraphrase"
    )

    # Check 3: Rank correct answer #1 among up to 50 answers in the same relation
    passed_rank50 = _check_rank50(
        recipient, miss_facts, all_facts, max_candidates=50, seed=seed, batch_size=batch_size
    )

    return [
        DarkMemoryItem(
            fact=fact,
            original_recipient_pred=orig_pred,
            passed_3shot=p3,
            passed_paraphrase=pp,
            passed_rank50=pr,
        )
        for fact, orig_pred, p3, pp, pr in zip(
            miss_facts, original_preds, passed_3shot, passed_para, passed_rank50
        )
    ]


def evaluate_dark_memory_recovery(
    recipient: LoadedModel,
    dark_items: list[DarkMemoryItem],
    mapped_donor_keys: torch.Tensor,  # [len(dark_items), d_B]
    layer_idx: int,
    batch_size: int = 32,
) -> tuple[float, list[str], list[bool]]:
    """Swap donor's rotated key for the SAME subject into recipient's direct prompt."""
    same_subject_pairs = [
        SwapPair(donor_fact=item.fact, recipient_fact=item.fact) for item in dark_items
    ]
    return evaluate_swaps(
        recipient=recipient,
        swap_pairs=same_subject_pairs,
        mapped_donor_keys=mapped_donor_keys,
        layer_idx=layer_idx,
        batch_size=batch_size,
        full_generation=True,
    )
