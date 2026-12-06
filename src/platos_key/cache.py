"""Save and load extracted layer keys and recall results on disk."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import torch
from safetensors.torch import load_file, save_file


@dataclass
class ModelExtractionCache:
    model_id: str
    num_layers: int
    hidden_size: int
    layer_indices: list[int]
    fact_ids: list[str]
    recalled: list[bool]
    predictions: list[str]
    keys_by_layer: dict[int, torch.Tensor]  # layer_idx -> [N, hidden_size] float16 CPU


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", name.strip("/"))


def cache_dir_for(cache_root: Path, model_id: str, dataset_tag: str) -> Path:
    return cache_root / f"{_safe_slug(model_id)}__{_safe_slug(dataset_tag)}"


def has_cache(cache_root: Path, model_id: str, dataset_tag: str) -> bool:
    d = cache_dir_for(cache_root, model_id, dataset_tag)
    return (d / "meta.json").exists() and (d / "keys.safetensors").exists()


def save_extraction_cache(
    cache_root: Path,
    dataset_tag: str,
    cache: ModelExtractionCache,
) -> Path:
    """Write metadata JSON and float16 key tensors to disk."""
    d = cache_dir_for(cache_root, cache.model_id, dataset_tag)
    d.mkdir(parents=True, exist_ok=True)

    meta = {
        "model_id": cache.model_id,
        "num_layers": cache.num_layers,
        "hidden_size": cache.hidden_size,
        "layer_indices": cache.layer_indices,
        "fact_ids": cache.fact_ids,
        "recalled": cache.recalled,
        "predictions": cache.predictions,
    }
    (d / "meta.json").write_text(json.dumps(meta))

    tensors = {
        f"layer_{l_idx}": tensor.contiguous().to(dtype=torch.float16, device="cpu")
        for l_idx, tensor in cache.keys_by_layer.items()
    }
    save_file(tensors, str(d / "keys.safetensors"))
    return d


def load_extraction_cache(
    cache_root: Path,
    model_id: str,
    dataset_tag: str,
) -> ModelExtractionCache:
    """Read metadata JSON and safetensors layer keys from disk."""
    d = cache_dir_for(cache_root, model_id, dataset_tag)
    meta = json.loads((d / "meta.json").read_text())
    raw_tensors = load_file(str(d / "keys.safetensors"))
    keys_by_layer = {
        int(k.removeprefix("layer_")): v for k, v in raw_tensors.items()
    }
    return ModelExtractionCache(
        model_id=meta["model_id"],
        num_layers=int(meta["num_layers"]),
        hidden_size=int(meta["hidden_size"]),
        layer_indices=[int(x) for x in meta["layer_indices"]],
        fact_ids=meta["fact_ids"],
        recalled=meta["recalled"],
        predictions=meta["predictions"],
        keys_by_layer=keys_by_layer,
    )
