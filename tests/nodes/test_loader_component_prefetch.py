"""GPU-free tests for the weight prefetch ``HordeCheckpointLoader`` starts on each component it serves.

A served component may be retained across jobs with its weights still mapped from the checkpoint file, so the
loader starts a page-in of every component the request asks for, on a cache hit as well as a cold load. These
seed a ``ComponentCache`` with comfy-shaped fakes carrying tiny ``torch.nn.Module``s and record the prefetch
calls, so they check which modules are read, in what order and under which labels. The split loaders' text
encoder and VAE are checked the same way. Their labels use the file name in place of the horde model name.

ComfyUI cannot be imported without a GPU-adjacent initialise, so ``comfy``/``folder_paths`` are stubbed for the
duration of this module, only when ComfyUI is absent.
"""

from __future__ import annotations

import importlib
import sys
import threading
import types
from collections.abc import Generator
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ComponentCache: Any = None
ComponentCacheEntry: Any = None
ComponentCacheKey: Any = None
ComponentSlotKind: Any = None
node_model_loader: Any = None
HordeCheckpointLoader: Any = None


def _install_comfy_stubs() -> None:
    """Register minimal ``comfy``/``folder_paths`` modules so the loader imports without an initialised comfy."""
    comfy_module = types.ModuleType("comfy")
    for submodule_name in ("model_management", "sd", "utils"):
        submodule = types.ModuleType(f"comfy.{submodule_name}")
        setattr(comfy_module, submodule_name, submodule)
        sys.modules[f"comfy.{submodule_name}"] = submodule
    sys.modules["comfy"] = comfy_module
    sys.modules["folder_paths"] = types.ModuleType("folder_paths")


@pytest.fixture(scope="module", autouse=True)
def _load_stubbed_loader() -> Generator[None, None, None]:
    """Install test doubles only at execution time and remove every imported module afterward."""
    try:
        comfy_module = importlib.import_module("comfy")
    except ImportError:
        comfy_module = None
    if comfy_module is not None and hasattr(comfy_module, "__path__"):
        pytest.skip("The real ComfyUI package is loaded; GPU integration covers the loader serve paths.")

    global ComponentCache, ComponentCacheEntry, ComponentCacheKey, ComponentSlotKind
    global node_model_loader, HordeCheckpointLoader

    missing = object()
    stub_names = ("comfy", "comfy.model_management", "comfy.sd", "comfy.utils", "folder_paths")
    previous_stubs: dict[str, types.ModuleType | None] = {name: sys.modules.get(name) for name in stub_names}
    previous_node_modules = {name for name in sys.modules if name.startswith("hordelib.nodes")}
    nodes_package = sys.modules.get("hordelib.nodes")
    previous_loader_attribute = getattr(nodes_package, "node_model_loader", missing)
    try:
        _install_comfy_stubs()
        component_cache = importlib.import_module("hordelib.execution.component_cache")
        node_model_loader = importlib.import_module("hordelib.nodes.node_model_loader")
        ComponentCache = component_cache.ComponentCache
        ComponentCacheEntry = component_cache.ComponentCacheEntry
        ComponentCacheKey = component_cache.ComponentCacheKey
        ComponentSlotKind = component_cache.ComponentSlotKind
        HordeCheckpointLoader = node_model_loader.HordeCheckpointLoader
        yield
    finally:
        for name in [name for name in sys.modules if name.startswith("hordelib.nodes")]:
            if name not in previous_node_modules:
                sys.modules.pop(name, None)
        if nodes_package is not None:
            package_namespace = vars(nodes_package)
            if previous_loader_attribute is missing:
                package_namespace.pop("node_model_loader", None)
            else:
                package_namespace["node_model_loader"] = previous_loader_attribute
        for name, previous in previous_stubs.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


class _FakePatcher:
    """Stands in for a comfy ``ModelPatcher``: the wrapped module is ``model``."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.model = module


class _FakeClip:
    """Stands in for ``comfy.sd.CLIP``: ``cond_stage_model`` and ``patcher.model`` are the same module."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.cond_stage_model = module
        self.patcher = _FakePatcher(module)


class _FakeVae:
    """Stands in for ``comfy.sd.VAE``; ``module=None`` is a VAE built without recognised weights (no patcher)."""

    def __init__(self, module: torch.nn.Module | None) -> None:
        self.first_stage_model = module
        if module is not None:
            self.patcher = _FakePatcher(module)


class _PrefetchRecorder:
    """Records each ``prefetch_module_weights_async`` call as ``(module, label)`` and its stop flag apart."""

    def __init__(self) -> None:
        self.calls: list[tuple[torch.nn.Module, str]] = []
        self.stops: list[threading.Event | None] = []

    def __call__(
        self,
        module: torch.nn.Module,
        *,
        label: str = "",
        stop: threading.Event | None = None,
    ) -> None:
        self.calls.append((module, label))
        self.stops.append(stop)


@pytest.fixture
def serve_env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A budgeted cache, a recorder patched over the loader's prefetch, and three distinct component modules."""
    cache = ComponentCache(budget_mb=8192)
    recorder = _PrefetchRecorder()
    monkeypatch.setattr(node_model_loader, "prefetch_module_weights_async", recorder)
    monkeypatch.setattr(node_model_loader, "log_free_ram", lambda: None)
    return SimpleNamespace(
        cache=cache,
        recorder=recorder,
        unet_module=torch.nn.Linear(2, 2),
        text_encoder_module=torch.nn.Linear(2, 2),
        vae_module=torch.nn.Linear(2, 2),
    )


def _seed_checkpoint(cache: Any, horde_model_name: str, payload: tuple[Any, ...]) -> None:
    cache.put(
        ComponentCacheEntry(
            key=ComponentCacheKey(ComponentSlotKind.CHECKPOINT, horde_model_name),
            payload=payload,
            approx_ram_mb=1.0,
            source_ckpt_path="model.safetensors",
        ),
    )


def _serve_monolithic(cache: Any, *, output_model: bool, output_clip: bool, output_vae: bool) -> Any:
    return HordeCheckpointLoader()._load_monolithic_checkpoint(
        cache,
        "model_a",
        None,
        output_model=output_model,
        output_vae=output_vae,
        output_clip=output_clip,
        seamless_tiling_enabled=False,
        will_mutate=False,
    )


def test_monolithic_hit_prefetches_text_encoder_then_unet_then_vae(serve_env: SimpleNamespace) -> None:
    payload = (
        _FakePatcher(serve_env.unet_module),
        _FakeClip(serve_env.text_encoder_module),
        _FakeVae(serve_env.vae_module),
        None,
    )
    _seed_checkpoint(serve_env.cache, "model_a", payload)

    served = _serve_monolithic(serve_env.cache, output_model=True, output_clip=True, output_vae=True)

    assert served is payload
    assert serve_env.recorder.calls == [
        (serve_env.text_encoder_module, "model_a:text_encoder"),
        (serve_env.unet_module, "model_a:unet"),
        (serve_env.vae_module, "model_a:vae"),
    ]


def test_monolithic_vae_only_hit_prefetches_only_the_vae(serve_env: SimpleNamespace) -> None:
    """A decode served from a cached full tuple must not page in the UNet or the text encoder."""
    payload = (
        _FakePatcher(serve_env.unet_module),
        _FakeClip(serve_env.text_encoder_module),
        _FakeVae(serve_env.vae_module),
        None,
    )
    _seed_checkpoint(serve_env.cache, "model_a", payload)

    served = _serve_monolithic(serve_env.cache, output_model=False, output_clip=False, output_vae=True)

    assert served is payload
    assert serve_env.recorder.calls == [(serve_env.vae_module, "model_a:vae")]


def test_bare_component_hit_prefetches_its_component(serve_env: SimpleNamespace) -> None:
    payload = (_FakePatcher(serve_env.unet_module), None, None)
    serve_env.cache.put(
        ComponentCacheEntry(
            key=ComponentCacheKey(ComponentSlotKind.UNET, "model_a:unet"),
            payload=payload,
            approx_ram_mb=1.0,
            source_ckpt_path="model_unet.safetensors",
        ),
    )

    served = HordeCheckpointLoader()._load_bare_component(
        serve_env.cache,
        "model_a",
        None,
        "unet",
        None,
        seamless_tiling_enabled=False,
        will_mutate=False,
    )

    assert served is payload
    assert serve_env.recorder.calls == [(serve_env.unet_module, "model_a:unet")]


def test_hit_prefetch_carries_the_entry_stop_flag(serve_env: SimpleNamespace) -> None:
    """A prefetch started for a cache hit is the one the entry's eviction stops."""
    payload = (_FakePatcher(serve_env.unet_module), None, None)
    entry = ComponentCacheEntry(
        key=ComponentCacheKey(ComponentSlotKind.UNET, "model_a:unet"),
        payload=payload,
        approx_ram_mb=1.0,
        source_ckpt_path="model_unet.safetensors",
    )
    serve_env.cache.put(entry)

    HordeCheckpointLoader()._load_bare_component(
        serve_env.cache,
        "model_a",
        None,
        "unet",
        None,
        seamless_tiling_enabled=False,
        will_mutate=False,
    )

    assert serve_env.recorder.stops == [entry.prefetch_stop]


def test_component_without_a_module_is_skipped_and_the_payload_served(serve_env: SimpleNamespace) -> None:
    """A VAE built without recognised weights has no ``first_stage_model``; the other components still read."""
    payload = (
        _FakePatcher(serve_env.unet_module),
        _FakeClip(serve_env.text_encoder_module),
        _FakeVae(None),
        None,
    )
    _seed_checkpoint(serve_env.cache, "model_a", payload)

    served = _serve_monolithic(serve_env.cache, output_model=True, output_clip=True, output_vae=True)

    assert served is payload
    assert serve_env.recorder.calls == [
        (serve_env.text_encoder_module, "model_a:text_encoder"),
        (serve_env.unet_module, "model_a:unet"),
    ]


def test_none_slots_are_skipped_without_raising(serve_env: SimpleNamespace) -> None:
    node_model_loader._prefetch_served_components(
        (None, None, None, None),
        "model_a",
        output_model=True,
        output_clip=True,
        output_vae=True,
    )

    assert serve_env.recorder.calls == []


_SPLIT_TEXT_ENCODER_FILE = "qwen_3_4b.safetensors"
_SPLIT_VAE_FILE = "ae.safetensors"


@pytest.fixture
def split_serve_env(serve_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The serve environment, with the split loaders' cache and file lookup patched to use it."""
    monkeypatch.setattr(node_model_loader, "process_component_cache", lambda: serve_env.cache)
    monkeypatch.setattr(
        node_model_loader.folder_paths,
        "get_full_path",
        lambda folder, name: f"/models/{folder}/{name}",
        raising=False,
    )
    monkeypatch.setattr(node_model_loader, "_safe_file_size", lambda path: 1024 * 1024)
    return serve_env


def _serve_split_text_encoder(load_from_disk: Any) -> tuple[Any, ...]:
    return node_model_loader.serve_split_text_encoder(
        load_from_disk,
        clip_name=_SPLIT_TEXT_ENCODER_FILE,
        clip_type_name="lumina2",
        device="default",
    )


def _serve_split_vae(load_from_disk: Any) -> tuple[Any, ...]:
    return node_model_loader.serve_split_vae(load_from_disk, vae_name=_SPLIT_VAE_FILE)


def _split_text_encoder_key() -> Any:
    return node_model_loader.split_text_encoder_cache_key(
        clip_name=_SPLIT_TEXT_ENCODER_FILE,
        clip_type_name="lumina2",
        device="default",
    )


def _split_vae_key() -> Any:
    return node_model_loader.split_vae_cache_key(vae_name=_SPLIT_VAE_FILE)


def _split_cases(env: SimpleNamespace) -> dict[str, tuple[Any, Any, Any, torch.nn.Module, str]]:
    """Per split kind: the serve function, the key, a payload, the payload's module and the expected label."""
    return {
        "text_encoder": (
            _serve_split_text_encoder,
            _split_text_encoder_key(),
            (_FakeClip(env.text_encoder_module),),
            env.text_encoder_module,
            f"{_SPLIT_TEXT_ENCODER_FILE}:text_encoder",
        ),
        "vae": (
            _serve_split_vae,
            _split_vae_key(),
            (_FakeVae(env.vae_module),),
            env.vae_module,
            f"{_SPLIT_VAE_FILE}:vae",
        ),
    }


@pytest.mark.parametrize("split_kind", ["text_encoder", "vae"])
def test_split_component_hit_prefetches_with_the_entry_stop_flag(
    split_serve_env: SimpleNamespace,
    split_kind: str,
) -> None:
    """A split text encoder or VAE served from the cache starts one prefetch, stopped by its entry's eviction."""
    serve, cache_key, payload, module, expected_label = _split_cases(split_serve_env)[split_kind]
    entry = ComponentCacheEntry(key=cache_key, payload=payload, approx_ram_mb=1.0, source_ckpt_path="split")
    split_serve_env.cache.put(entry)

    def unexpected_disk_load() -> tuple[Any, ...]:
        raise AssertionError("a cache hit must not load from disk")

    served = serve(unexpected_disk_load)

    assert served is payload
    assert split_serve_env.recorder.calls == [(module, expected_label)]
    assert split_serve_env.recorder.stops == [entry.prefetch_stop]


@pytest.mark.parametrize("split_kind", ["text_encoder", "vae"])
def test_split_component_fresh_load_prefetches_with_the_new_entry_stop_flag(
    split_serve_env: SimpleNamespace,
    split_kind: str,
) -> None:
    """A split text encoder or VAE loaded from disk starts one prefetch, stopped by the new entry's eviction."""
    serve, cache_key, payload, module, expected_label = _split_cases(split_serve_env)[split_kind]

    served = serve(lambda: payload)

    cached_entry = split_serve_env.cache.peek(cache_key)
    assert served is payload
    assert cached_entry is not None
    assert split_serve_env.recorder.calls == [(module, expected_label)]
    assert split_serve_env.recorder.stops == [cached_entry.prefetch_stop]


@pytest.mark.parametrize("split_kind", ["text_encoder", "vae"])
def test_split_component_fresh_load_tags_the_weights_adopted_from_a_mapping(
    split_serve_env: SimpleNamespace,
    split_kind: str,
    tmp_path: Any,
) -> None:
    """The mapped weights of a split text encoder or VAE loaded from disk are tagged as file-backed.

    The stock loaders map the file themselves and their quantized layers adopt the mapped tensors, outside any
    assigning load. A weight copied into private memory by the same load is not tagged.
    """
    from safetensors.torch import load_file, save_file

    from hordelib.execution.zero_copy_load import is_file_backed

    serve, _cache_key, _payload, _module, _label = _split_cases(split_serve_env)[split_kind]
    file_path = tmp_path / "component.safetensors"
    save_file({"weight": torch.ones(4, 4, dtype=torch.float16)}, str(file_path))
    adopted = torch.nn.Linear(4, 4, bias=False)
    copied = torch.nn.Linear(4, 4, bias=False).to(torch.float16)
    holder = torch.nn.ModuleDict({"adopted": adopted, "copied": copied})

    def stock_loader() -> tuple[Any, ...]:
        mapped = load_file(str(file_path), device="cpu")
        adopted.weight = torch.nn.Parameter(mapped["weight"], requires_grad=False)
        copied.load_state_dict(mapped)
        return (_FakeClip(holder),) if split_kind == "text_encoder" else (_FakeVae(holder),)

    serve(stock_loader)

    assert is_file_backed(adopted.weight)
    assert not is_file_backed(copied.weight)


def test_split_component_without_a_module_is_served_without_a_prefetch(split_serve_env: SimpleNamespace) -> None:
    """A split component object without a module is served unchanged, and a prefetch does not start."""
    payload = (object(),)

    served = _serve_split_vae(lambda: payload)

    assert served is payload
    assert split_serve_env.recorder.calls == []


def test_prefetch_failure_does_not_fail_the_serve(
    serve_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_prefetch(
        module: torch.nn.Module,
        *,
        label: str = "",
        stop: threading.Event | None = None,
    ) -> None:
        raise RuntimeError("prefetch unavailable")

    monkeypatch.setattr(node_model_loader, "prefetch_module_weights_async", failing_prefetch)
    payload = (_FakePatcher(serve_env.unet_module), None, None)
    serve_env.cache.put(
        ComponentCacheEntry(
            key=ComponentCacheKey(ComponentSlotKind.UNET, "model_a:unet"),
            payload=payload,
            approx_ram_mb=1.0,
            source_ckpt_path="model_unet.safetensors",
        ),
    )

    served = HordeCheckpointLoader()._load_bare_component(
        serve_env.cache,
        "model_a",
        None,
        "unet",
        None,
        seamless_tiling_enabled=False,
        will_mutate=False,
    )

    assert served is payload
