"""Fast CPU unit tests for Plato's Key math, data splits, answer matching, and caching."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import torch

from platos_key.cache import (
    ModelExtractionCache,
    has_cache,
    load_extraction_cache,
    save_extraction_cache,
)
from platos_key.dark_memories import _check_rank50
from platos_key.data import (
    _has_string_leakage,
    build_within_relation_swap_pairs,
    split_facts_by_subject,
)
from platos_key.maps import (
    chain_maps,
    compute_mknn,
    fit_pca_procrustes,
    fit_procrustes,
    fit_random_rotation,
    fit_ridge,
    fit_shuffled_procrustes,
    fit_whitened_rotation,
    load_linear_map,
    save_linear_map,
)
from platos_key.models import LoadedModel
from platos_key.swap import Fact, answer_matches, first_token_matches, is_answer_prefix_token


class _DummyTokenizer:
    """Minimal deterministic tokenizer for CPU unit tests of subword and rank-50 logic."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.inv_vocab = {v: k for k, v in vocab.items()}
        self.pad_token_id = 0
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        # Greedy longest-match over known tokens
        keys = sorted(self.vocab.keys(), key=len, reverse=True)
        while i < len(text):
            matched = None
            for k in keys:
                if text.startswith(k, i):
                    matched = k
                    break
            if matched is None:
                i += 1
            else:
                ids.append(self.vocab[matched])
                i += len(matched)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.inv_vocab.get(int(i), "") for i in ids)

    def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True):
        encoded = [self.encode(p, add_special_tokens=True) for p in prompts]
        max_len = max(len(x) for x in encoded)
        input_ids = torch.full((len(encoded), max_len), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, seq in enumerate(encoded):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[i, : len(seq)] = 1
        return {"input_ids": input_ids, "attention_mask": attn}


class _DummyNextTokModel(torch.nn.Module):
    """Returns fixed logits keyed by the previous token ID for exact rank-50 tests."""

    def __init__(self, vocab_size: int, transitions: dict[int, dict[int, float]]):
        super().__init__()
        self.vocab_size = vocab_size
        self.transitions = transitions

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        bsz, seq_len = input_ids.shape
        logits = torch.full((bsz, seq_len, self.vocab_size), -5.0, dtype=torch.float32)
        for b in range(bsz):
            for t in range(seq_len):
                prev = int(input_ids[b, t].item())
                for nxt, val in self.transitions.get(prev, {}).items():
                    logits[b, t, nxt] = val
        return SimpleNamespace(logits=logits)


def _random_orthogonal(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u, _, vt = torch.linalg.svd(torch.randn(rows, cols, generator=g), full_matrices=False)
    return u @ vt


class PlatosKeyCoreTests(unittest.TestCase):
    def test_fit_procrustes_recovers_exact_rotation_and_scale(self) -> None:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(64, 16, generator=g) + 3.0
        q = _random_orthogonal(16, 16, seed=1)
        true_scale = 2.5
        shift_b = torch.linspace(-2.0, 2.0, 16)
        y = shift_b + true_scale * (x - x.mean(dim=0)) @ q

        m = fit_procrustes(x, y, scale_mode="frobenius")
        pred = m.transform(x)

        self.assertAlmostEqual(m.scale, true_scale, places=4)
        self.assertTrue(torch.allclose(pred, y, atol=1e-4))

    def test_fit_procrustes_rectangular_widths_and_orthogonality(self) -> None:
        g = torch.Generator().manual_seed(2)
        x = torch.randn(48, 12, generator=g)
        q = _random_orthogonal(12, 20, seed=3)
        y = 1.75 * (x - x.mean(dim=0)) @ q + 0.5

        m = fit_procrustes(x, y, scale_mode="frobenius")
        pred = m.transform(x)
        r_unit = m.weight / m.scale

        self.assertEqual(tuple(m.weight.shape), (12, 20))
        self.assertTrue(torch.allclose(r_unit @ r_unit.T, torch.eye(12), atol=1e-4))
        self.assertTrue(torch.allclose(pred, y, atol=1e-4))

    def test_chain_maps_matches_sequential_transforms(self) -> None:
        g = torch.Generator().manual_seed(4)
        x_a = torch.randn(40, 12, generator=g) + 1.0
        x_b = torch.randn(40, 16, generator=g) - 2.0
        x_c = torch.randn(40, 10, generator=g) + 0.5

        map_ab = fit_procrustes(x_a, x_b, scale_mode="frobenius")
        map_bc = fit_procrustes(x_b, x_c, scale_mode="frobenius")
        map_ac = chain_maps(map_ab, map_bc)

        test_x = torch.randn(8, 12, generator=g)
        direct_chained = map_ac.transform(test_x)
        sequential = map_bc.transform(map_ab.transform(test_x))

        self.assertTrue(torch.allclose(direct_chained, sequential, atol=1e-4))

    def test_fit_pca_procrustes_recovers_low_rank_subspace(self) -> None:
        g = torch.Generator().manual_seed(5)
        latent = torch.randn(60, 4, generator=g)
        basis_a = _random_orthogonal(4, 16, seed=6)
        basis_b = _random_orthogonal(4, 20, seed=7)
        x = latent @ basis_a + 1.0
        y = 1.5 * (latent @ basis_b) - 0.5

        m = fit_pca_procrustes(x, y, n_components=4)
        pred = m.transform(x)

        self.assertEqual(tuple(m.weight.shape), (16, 20))
        self.assertTrue(torch.allclose(pred, y, atol=1e-3))

    def test_baselines_controls_and_mknn_rotation_invariance(self) -> None:
        g = torch.Generator().manual_seed(8)
        x = torch.randn(32, 10, generator=g)
        q = _random_orthogonal(10, 14, seed=9)
        y = (x - x.mean(dim=0)) @ q

        self.assertAlmostEqual(compute_mknn(x, y, k=5, center=True), 1.0, places=6)
        self.assertGreaterEqual(compute_mknn(x, y, k=5, center=False), 0.0)
        self.assertLessEqual(compute_mknn(x, y, k=5, center=False), 1.0)

        for m in [
            fit_procrustes(x, y, scale_mode="least_squares"),
            fit_procrustes(x, y, scale_mode="none"),
            fit_ridge(x, y, rescale=False),
            fit_ridge(x, y, rescale=True),
            fit_whitened_rotation(x, y),
            fit_random_rotation(x, y, seed=42),
            fit_shuffled_procrustes(x, y, seed=42),
        ]:
            out = m.transform(x[:5])
            self.assertEqual(tuple(out.shape), (5, 14))
            self.assertTrue(torch.isfinite(out).all())

    def test_data_splits_leakage_and_swap_pairs(self) -> None:
        self.assertTrue(_has_string_leakage("Ferrari F40", "Ferrari"))
        self.assertTrue(_has_string_leakage("Mexico", "Mexico City"))
        self.assertFalse(_has_string_leakage("France", "Paris"))

        facts = [
            Fact(
                f"P36_{i}",
                "P36",
                "capital",
                "The capital of {subject} is",
                f"Country{i}",
                f"City{i}",
                f"The capital of Country{i} is",
            )
            for i in range(20)
        ]
        facts.append(
            Fact("P36_fr", "P36", "capital", "The capital of {subject} is", "France", "Paris", "The capital of France is")
        )
        facts.append(
            Fact("P36_de", "P36", "capital", "The capital of {subject} is", "Germany", "Berlin", "The capital of Germany is")
        )
        facts.append(
            Fact(
                "P37_fr",
                "P37",
                "official_language",
                "The official language of {subject} is",
                "France",
                "French",
                "The official language of France is",
            )
        )

        splits = split_facts_by_subject(facts, force_test_subjects={"France", "Germany"}, seed=42)
        tr_s = {f.subject.lower() for f in splits.train}
        va_s = {f.subject.lower() for f in splits.val}
        te_s = {f.subject.lower() for f in splits.test}

        self.assertTrue(tr_s.isdisjoint(va_s))
        self.assertTrue(tr_s.isdisjoint(te_s))
        self.assertTrue(va_s.isdisjoint(te_s))
        self.assertTrue({"france", "germany"}.issubset(te_s))

        pairs = build_within_relation_swap_pairs(splits.train, seed=42)
        self.assertGreater(len(pairs), 0)
        for p in pairs:
            self.assertEqual(p.donor_fact.relation_id, p.recipient_fact.relation_id)
            self.assertNotEqual(p.donor_fact.subject.lower(), p.recipient_fact.subject.lower())
            self.assertNotEqual(p.donor_fact.answer.lower(), p.recipient_fact.answer.lower())

    def test_answer_matches_respects_word_boundaries(self) -> None:
        self.assertTrue(answer_matches(" Paris.", "Paris"))
        self.assertTrue(answer_matches(" New Delhi, India", "New Delhi"))
        self.assertFalse(answer_matches("Parisian", "Paris"))
        self.assertFalse(answer_matches("", "Paris"))

    def test_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            keys = {0: torch.randn(4, 8), 5: torch.randn(4, 8)}
            orig = ModelExtractionCache(
                model_id="org/test-model",
                num_layers=12,
                hidden_size=8,
                layer_indices=[0, 5],
                fact_ids=["f0", "f1", "f2", "f3"],
                recalled=[True, False, True, False],
                predictions=["Paris", "Wrong", "Rome", ""],
                keys_by_layer=keys,
            )
            save_extraction_cache(tmp_path, "tag1", orig)
            self.assertTrue(has_cache(tmp_path, "org/test-model", "tag1"))

            loaded = load_extraction_cache(tmp_path, "org/test-model", "tag1")
            self.assertEqual(loaded.model_id, orig.model_id)
            self.assertEqual(loaded.layer_indices, [0, 5])
            self.assertEqual(loaded.recalled, orig.recalled)
            self.assertEqual(loaded.keys_by_layer[5].dtype, torch.float16)
            self.assertTrue(torch.allclose(loaded.keys_by_layer[5], keys[5].to(torch.float16)))

    def test_linear_map_safetensors_roundtrip(self) -> None:
        g = torch.Generator().manual_seed(11)
        x = torch.randn(32, 12, generator=g)
        y = torch.randn(32, 16, generator=g)
        m = fit_procrustes(x, y, scale_mode="frobenius", use_cuda_svd=False)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "map.safetensors"
            save_linear_map(p, m, metadata={"donor_layer": 8, "recipient_layer": 10})
            loaded_m, meta = load_linear_map(p)

        self.assertEqual(meta["donor_layer"], "8")
        self.assertEqual(meta["recipient_layer"], "10")
        self.assertAlmostEqual(loaded_m.scale, m.scale, places=5)
        self.assertTrue(torch.allclose(loaded_m.transform(x), m.transform(x), atol=1e-2))

    def test_short_bpe_prefix_and_first_token_matching(self) -> None:
        tok = _DummyTokenizer({" R": 1, "ome": 2, " D": 3, "utch": 4, " a": 5, " Armenia": 6})
        # Short 1-char BPE subwords MUST trigger full-generation verification
        self.assertTrue(is_answer_prefix_token(tok, 1, "Rome"))
        self.assertTrue(is_answer_prefix_token(tok, 3, "Dutch"))
        # Exact first token ID matches in fast 1-token proxy too
        self.assertTrue(first_token_matches(tok, 1, "Rome"))
        self.assertTrue(first_token_matches(tok, 3, "Dutch"))
        # Lowercase filler ' a' must NOT count as a 1-token proxy hit for 'Armenia'
        self.assertFalse(first_token_matches(tok, 5, "Armenia"))

    def test_rank50_multitoken_scoring_and_no_tie_bias(self) -> None:
        # " New Delhi" -> [2, 3], " New York" -> [2, 4] share identical first token [2]
        tok = _DummyTokenizer({"P": 1, " New": 2, " Delhi": 3, " York": 4, " Paris": 5})
        f_delhi = Fact("f1", "P36", "capital", "{subject}", "India", "New Delhi", "P")
        f_york = Fact("f2", "P36", "capital", "{subject}", "NY", "New York", "P")
        f_paris = Fact("f3", "P36", "capital", "{subject}", "France", "Paris", "P")

        # Case 1: Model prefers " New York" over " New Delhi" on the 2nd token -> must return False
        model_wrong = _DummyNextTokModel(
            vocab_size=8,
            transitions={1: {2: 4.0, 5: -2.0}, 2: {4: 5.0, 3: 0.0}},
        )
        loaded_wrong = LoadedModel("dummy", model_wrong, tok, torch.device("cpu"), 1, 4)
        self.assertEqual(_check_rank50(loaded_wrong, [f_delhi], [f_delhi, f_york, f_paris]), [False])

        # Case 2: Model prefers " New Delhi" on the 2nd token -> must return True
        model_right = _DummyNextTokModel(
            vocab_size=8,
            transitions={1: {2: 4.0, 5: -2.0}, 2: {3: 5.0, 4: 0.0}},
        )
        loaded_right = LoadedModel("dummy", model_right, tok, torch.device("cpu"), 1, 4)
        self.assertEqual(_check_rank50(loaded_right, [f_delhi], [f_delhi, f_york, f_paris]), [True])

        # Case 3: Exact tie between true answer and distractor -> must NOT auto-win at index 0
        model_tie = _DummyNextTokModel(
            vocab_size=8,
            transitions={1: {2: 4.0, 5: -2.0}, 2: {3: 2.0, 4: 2.0}},
        )
        loaded_tie = LoadedModel("dummy", model_tie, tok, torch.device("cpu"), 1, 4)
        self.assertEqual(_check_rank50(loaded_tie, [f_delhi], [f_delhi, f_york, f_paris]), [False])


if __name__ == "__main__":
    unittest.main()
