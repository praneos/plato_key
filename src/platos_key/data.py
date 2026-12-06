"""Load factual recall data, remove leakage, split by subject, and build swap pairs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import random
from datasets import load_dataset

from .swap import Fact, SwapPair


# 16 single-hop factual relations with direct-completion templates.
CANONICAL_RELATIONS: dict[str, tuple[str, str]] = {
    "P36": ("capital", "The capital of {subject} is"),
    "P30": ("continent", "{subject} is located on the continent of"),
    "P17": ("country", "{subject} is located in the country of"),
    "P37": ("official_language", "The official language of {subject} is"),
    "P103": ("native_language", "The native language of {subject} is"),
    "P1412": ("language_spoken", "The language spoken by {subject} is"),
    "P27": ("citizenship", "{subject} is a citizen of"),
    "P19": ("birthplace", "{subject} was born in"),
    "P20": ("death_place", "{subject} died in"),
    "P159": ("headquarters", "The headquarters of {subject} is in"),
    "P176": ("manufacturer", "{subject} is manufactured by"),
    "P178": ("developer", "{subject} was developed by"),
    "P495": ("country_of_origin", "{subject} originated in"),
    "P449": ("network", "{subject} originally aired on"),
    "P641": ("sport", "{subject} plays the sport of"),
    "P136": ("music_genre", "{subject} performs music in the genre of"),
}

# Common world capitals added to P36 so France/Paris and Germany/Berlin always exist.
WORLD_CAPITALS: list[tuple[str, str]] = [
    ("France", "Paris"),
    ("Germany", "Berlin"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Japan", "Tokyo"),
    ("China", "Beijing"),
    ("Russia", "Moscow"),
    ("Brazil", "Brasília"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("India", "New Delhi"),
    ("Egypt", "Cairo"),
    ("Greece", "Athens"),
    ("Turkey", "Ankara"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"),
    ("Poland", "Warsaw"),
    ("Portugal", "Lisbon"),
    ("Austria", "Vienna"),
    ("Hungary", "Budapest"),
    ("Czech Republic", "Prague"),
    ("Netherlands", "Amsterdam"),
    ("Belgium", "Brussels"),
    ("Switzerland", "Bern"),
    ("Ireland", "Dublin"),
    ("United Kingdom", "London"),
    ("Argentina", "Buenos Aires"),
    ("Chile", "Santiago"),
    ("Peru", "Lima"),
    ("Colombia", "Bogotá"),
    ("Mexico", "Mexico City"),
    ("South Korea", "Seoul"),
    ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"),
    ("Malaysia", "Kuala Lumpur"),
    ("Kenya", "Nairobi"),
    ("Nigeria", "Abuja"),
    ("Morocco", "Rabat"),
    ("Iran", "Tehran"),
    ("Iraq", "Baghdad"),
    ("Saudi Arabia", "Riyadh"),
    ("Israel", "Jerusalem"),
    ("Ukraine", "Kyiv"),
    ("Romania", "Bucharest"),
    ("Bulgaria", "Sofia"),
    ("Croatia", "Zagreb"),
    ("Serbia", "Belgrade"),
    ("Iceland", "Reykjavik"),
    ("Cuba", "Havana"),
    ("Venezuela", "Caracas"),
    ("Pakistan", "Islamabad"),
    ("Bangladesh", "Dhaka"),
    ("New Zealand", "Wellington"),
    ("Ethiopia", "Addis Ababa"),
    ("Ghana", "Accra"),
    ("Senegal", "Dakar"),
]


@dataclass
class FactSplits:
    train: list[Fact]
    val: list[Fact]
    test: list[Fact]


def _has_string_leakage(subject: str, answer: str) -> bool:
    """Return True if the answer text appears inside the subject text."""
    s = subject.strip().lower()
    a = answer.strip().lower()
    if not s or not a:
        return True
    if a in s or s in a:
        return True
    return False


def load_factual_dataset(
    max_per_relation: int = 550,
    seed: int = 42,
    relations: list[str] | None = None,
) -> list[Fact]:
    """Load single-hop facts from CounterFact and world capitals without string leakage."""
    selected_rels = set(relations) if relations is not None else set(CANONICAL_RELATIONS.keys())
    ds = load_dataset("NeelNanda/counterfact-tracing", split="train")

    by_rel: dict[str, list[Fact]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()

    # Add curated world capitals first under P36 (apply the same leakage filter)
    if "P36" in selected_rels:
        rel_name, tmpl = CANONICAL_RELATIONS["P36"]
        for subj, ans in WORLD_CAPITALS:
            if _has_string_leakage(subj, ans):
                continue
            key = ("P36", subj.lower())
            seen_pairs.add(key)
            prompt = tmpl.format(subject=subj)
            fid = hashlib.md5(f"P36|{subj}|{ans}".encode()).hexdigest()[:12]
            by_rel["P36"].append(
                Fact(
                    fact_id=f"P36_{fid}",
                    relation_id="P36",
                    relation_name=rel_name,
                    template=tmpl,
                    subject=subj,
                    answer=ans,
                    prompt=prompt,
                )
            )
        curated_p36_count = len(by_rel["P36"])
    else:
        curated_p36_count = 0

    for row in ds:
        rid = row["relation_id"]
        if rid not in selected_rels:
            continue
        subj = row["subject"].strip()
        ans = row["target_true"].strip()
        if _has_string_leakage(subj, ans):
            continue
        key = (rid, subj.lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        rel_name, tmpl = CANONICAL_RELATIONS[rid]
        prompt = tmpl.format(subject=subj)
        fid = hashlib.md5(f"{rid}|{subj}|{ans}".encode()).hexdigest()[:12]
        by_rel[rid].append(
            Fact(
                fact_id=f"{rid}_{fid}",
                relation_id=rid,
                relation_name=rel_name,
                template=tmpl,
                subject=subj,
                answer=ans,
                prompt=prompt,
            )
        )

    rng = random.Random(seed)
    all_facts: list[Fact] = []
    for rid in sorted(by_rel.keys()):
        items = by_rel[rid]
        # Keep curated world capitals in P36 intact while shuffling the rest deterministically
        if rid == "P36":
            head, tail = items[:curated_p36_count], items[curated_p36_count:]
            rng.shuffle(tail)
            items = (head + tail)[:max_per_relation]
        else:
            rng.shuffle(items)
            items = items[:max_per_relation]
        all_facts.extend(items)

    return all_facts


def split_facts_by_subject(
    facts: list[Fact],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    force_test_subjects: set[str] | None = None,
) -> FactSplits:
    """Split facts by subject so no subject appears in two splits."""
    force_test = {s.lower() for s in (force_test_subjects or set())}
    subjects = sorted({f.subject.lower() for f in facts if f.subject.lower() not in force_test})
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_subjs = set(subjects[:n_train])
    val_subjs = set(subjects[n_train : n_train + n_val])
    test_subjs = set(subjects[n_train + n_val :]) | force_test

    train = [f for f in facts if f.subject.lower() in train_subjs]
    val = [f for f in facts if f.subject.lower() in val_subjs]
    test = [f for f in facts if f.subject.lower() in test_subjs]
    return FactSplits(train=train, val=val, test=test)


def build_within_relation_swap_pairs(
    facts: list[Fact],
    max_pairs: int | None = None,
    seed: int = 42,
) -> list[SwapPair]:
    """Make (donor_fact, recipient_fact) swap pairs in the same relation.

    Each pair keeps:
      - the same relation_id and prompt template
      - different subjects
      - different answers
    """
    rng = random.Random(seed)
    by_rel: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        by_rel[f.relation_id].append(f)

    pairs: list[SwapPair] = []
    for rid in sorted(by_rel.keys()):
        rel_facts = list(by_rel[rid])
        if len(rel_facts) < 2:
            continue
        # Pair each fact as recipient with a random valid donor in the same relation
        for recip in rel_facts:
            candidates = [
                d
                for d in rel_facts
                if d.subject.lower() != recip.subject.lower()
                and d.answer.strip().lower() != recip.answer.strip().lower()
            ]
            if not candidates:
                continue
            donor = rng.choice(candidates)
            pairs.append(SwapPair(donor_fact=donor, recipient_fact=recip))

    rng.shuffle(pairs)
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs
