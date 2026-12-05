"""One deterministic patch selection shared by the baseline and slide Transformer."""

import hashlib
import numpy as np
import torch


def load_bag(root, slide_id, budget, seed):
    compact_path = root / "slides" / f"{slide_id}.npz"
    if compact_path.exists():
        from metastasis.preparation import verify_compact
        import json
        settings = json.loads((root / "preparation.json").read_text())
        if budget != settings["patch_budget"] or seed != settings["sampling_seed"]:
            raise ValueError("Training must use the compact preparation budget and seed")
        verify_compact(compact_path, settings, slide_id)
        with np.load(compact_path, allow_pickle=False) as bag:
            return torch.from_numpy(bag["features"]), torch.from_numpy(bag["normalized_coords"])
    if (root / "preparation.json").exists():
        raise FileNotFoundError(f"Missing prepared slide {slide_id}")
    features = np.load(root / "features" / f"{slide_id}.npy", mmap_mode="r")
    coords = np.load(root / "coords" / f"{slide_id}.npy", mmap_mode="r")
    if features.shape != (len(coords), 1024) or coords.shape != (len(features), 2):
        raise ValueError(f"{slide_id}: incompatible UNI and coordinate shapes")
    if not len(features) or budget <= 0:
        raise ValueError("Slide and patch budget must be nonempty")
    digest = hashlib.sha256(f"{seed}/{slide_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    indices = rng.choice(len(coords), min(budget, len(coords)), replace=False)
    origin = coords.min(axis=0)
    scale = max(1, (coords.max(axis=0) - origin).max())
    xy = (coords[indices] - origin) / scale
    return torch.from_numpy(features[indices]), torch.from_numpy(xy.astype("float32"))
