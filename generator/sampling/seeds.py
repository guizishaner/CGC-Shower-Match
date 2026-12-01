"""Stable native shower seed addresses for paired target samples."""

from generator.runtime import settings


def shower_seeds(seed):
    """Return the established hard-draw and shower stream addresses."""
    config = settings()
    if not config["shower"].get("continuous_material_rng", False):
        return seed + 10000000, seed + 20000000, seed + 30000000
    sampling = config["sampling"]
    stride = sampling.get("native_seed_stride", 1000)
    draws = sampling["total_events"]
    starts = (sampling["native_seed"], sampling.get("h_strip_native_seed"))
    for start in starts:
        if start is None:
            continue
        index, remainder = divmod(seed - start, stride)
        if not remainder and 0 <= index < draws:
            radiation_start = start + draws * stride
            return seed, radiation_start + index, radiation_start + draws + index
    raise ValueError("First-stage seed does not address a configured hard draw")
