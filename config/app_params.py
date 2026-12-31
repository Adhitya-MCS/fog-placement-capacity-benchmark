"""CPU-only DET service. Memory and message sizes are scenario assumptions."""
DET_INSTRUCTIONS = 93_000
FRAME_BYTES = 150_000
MODULES = {"DET": dict(rel_load=1.0, RAM=300, in_bytes=FRAME_BYTES, out_bytes=2_000)}
LAYER_ORDER = ["DET"]


def layer_modules(layers: int) -> list:
    if not 1 <= layers <= len(LAYER_ORDER):
        raise ValueError(f"layers={layers} must be between 1 and {len(LAYER_ORDER)}")
    return [dict(MODULES[k], kind=k, instructions=int(round(MODULES[k]["rel_load"] * DET_INSTRUCTIONS)))
            for k in LAYER_ORDER[:layers]]
