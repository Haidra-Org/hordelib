"""Executable runner for back-to-back jobs of one model beside its resident diffusion model.

It reports how many megabytes of weights were pinned. Each invocation initialises hordelib in a new process with
ComfyUI's smart memory left on. The GPU-test session turns smart memory off, and ComfyUI then unloads every model
before each load. An encoder is never loaded beside a resident diffusion model there, so a weight is not left off
the device for ComfyUI to pin. With smart memory on and the end-of-job unload deferred, the second job onward
encodes beside the diffusion model, as on a host that keeps a model resident between jobs.

The job spec is a JSON file whose path is the sole argv. Shape::

    {"model": "<horde model name>", "jobs": 3, "width": 768, "height": 768, "steps": 4, "result_path": "<path>"}

The result written to ``result_path`` is a JSON object with ``registered_mb`` (weights registered by ComfyUI
as pinned host memory), ``registered_mapped_mb`` (the part of those that lies inside a checkpoint file
mapping), ``declined_mb`` (weights on the CPU that were passed to ``pin_memory`` and were not pinned) and
``mapped_ranges`` (the number of mapped checkpoint-file regions in the process). The mapped regions are read
from the process's memory map, so the figures do not depend on how hordelib tagged a weight.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_CHECKPOINT_SUFFIXES = (".safetensors", ".sft")


def _initialise_hordelib() -> None:
    """Initialise hordelib with smart memory on, and load the model managers."""
    import hordelib

    hordelib.initialise(
        setup_logging=True,
        logging_verbosity=5,
        force_normal_vram_mode=False,
        do_not_load_model_mangers=True,
        extra_comfyui_args=["--reserve-vram", "1.4"],
    )

    from hordelib.model_manager.hyper import ALL_MODEL_MANAGER_TYPES
    from hordelib.shared_model_manager import SharedModelManager

    SharedModelManager(do_not_load_model_mangers=True)
    SharedModelManager.load_model_managers(ALL_MODEL_MANAGER_TYPES)


def _checkpoint_mapped_ranges() -> list[tuple[int, int]]:
    """Return ``(base, length)`` of every region of this process that maps a checkpoint file."""
    import psutil

    ranges: list[tuple[int, int]] = []
    for region in psutil.Process().memory_maps(grouped=False):
        if not region.path.lower().endswith(_CHECKPOINT_SUFFIXES):
            continue
        # Linux gives "start-end". Windows gives the region's base, with its size in ``rss``.
        start_text, _, end_text = region.addr.partition("-")
        start = int(start_text, 16)
        ranges.append((start, int(end_text, 16) - start if end_text else region.rss))
    return ranges


def _run(spec: dict[str, Any]) -> dict[str, Any]:
    import comfy.model_management

    from hordelib.execution import comfy_patches
    from hordelib.horde import HordeLib

    registered: list[tuple[int, int]] = []
    declined_bytes = 0
    original_pin_memory = comfy_patches._originals["pin_memory"]
    hijacked_pin_memory = comfy.model_management.pin_memory

    def recording_original(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        pinned = original_pin_memory(tensor, *args, **kwargs)
        if pinned:
            registered.append((tensor.data_ptr(), tensor.nbytes))
        return pinned

    def recording_hijack(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal declined_bytes
        pinned = hijacked_pin_memory(tensor, *args, **kwargs)
        if not pinned and tensor.device.type == "cpu":
            declined_bytes += tensor.nbytes
        return pinned

    comfy_patches._originals["pin_memory"] = recording_original
    comfy.model_management.pin_memory = recording_hijack

    hordelib_instance = HordeLib(aggressive_unloading=True)
    payload = {
        "sampler_name": "k_euler_a",
        "cfg_scale": 1,
        "denoising_strength": 1.0,
        "height": spec.get("height", 768),
        "width": spec.get("width", 768),
        "karras": False,
        "tiling": False,
        "hires_fix": False,
        "clip_skip": 1,
        "control_type": None,
        "image_is_control": False,
        "return_control_map": False,
        "prompt": "a lighthouse on a cliff at dusk, oil painting",
        "ddim_steps": spec.get("steps", 4),
        "n_iter": 1,
        "model": spec["model"],
    }
    for job_index in range(spec.get("jobs", 3)):
        results = hordelib_instance.basic_inference({**payload, "seed": 2718 + job_index}, defer_vram_unload=True)
        assert results and results[0].image is not None, f"job {job_index} did not return an image"

    mapped_ranges = _checkpoint_mapped_ranges()
    registered_mapped_bytes = sum(
        size for pointer, size in registered if any(base <= pointer < base + length for base, length in mapped_ranges)
    )
    return {
        "registered_mb": sum(size for _, size in registered) // 2**20,
        "registered_mapped_mb": registered_mapped_bytes // 2**20,
        "declined_mb": declined_bytes // 2**20,
        "mapped_ranges": len(mapped_ranges),
    }


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    _initialise_hordelib()
    result = _run(spec)
    Path(spec["result_path"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
