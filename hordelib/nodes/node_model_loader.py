# node_model_loader.py
# Simple proof of concept custom node to load models.

import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths  # type: ignore
import logfire
import torch
from horde_model_reference.component_hash import ComponentKind
from horde_model_reference.component_identity import read_sidecar
from loguru import logger

from hordelib.comfy_horde import log_free_ram
from hordelib.execution.component_cache import (
    ComponentCache,
    ComponentCacheEntry,
    ComponentCacheKey,
    ComponentSlotKind,
    approx_ram_mb_from_bytes,
    process_component_cache,
)
from hordelib.execution.component_restore import (
    capture_pristine_state,
    restore_conv2d_padding,
)
from hordelib.execution.standalone_vae import (
    plan_standalone_vae_load,
    standalone_vae_path_disabled,
)
from hordelib.execution.weight_prefetch import prefetch_module_weights_async
from hordelib.metrics import ModelLoadEvent, get_metrics_collector
from hordelib.shared_model_manager import SharedModelManager
from hordelib.utils.memory_trim import trim_host_after_component_release

if TYPE_CHECKING:
    from hordelib.pipeline.context import ModelContext

_COMPONENT_FILE_TYPE_KINDS: dict[str, ComponentSlotKind] = {
    "unet": ComponentSlotKind.UNET,
    "text_encoder": ComponentSlotKind.CLIP,
    "vae": ComponentSlotKind.VAE,
}
"""Maps a bare-component ``file_type`` to the cache slot kind it occupies. Kept aligned with
``COMPONENT_FILE_TYPES``; anything absent defaults to the whole-checkpoint kind."""

_sidecar_estimate_warned = False
"""Set once the first sidecar read for RAM estimation fails, so the warning is logged only once per process."""

# Module-level metrics for model loading performance
cache_hits_counter = logfire.metric_counter(
    "model.cache.hits",
    unit="1",
    description="Number of model cache hits",
)

cache_misses_counter = logfire.metric_counter(
    "model.cache.misses",
    unit="1",
    description="Number of model cache misses",
)

disk_load_histogram = logfire.metric_histogram(
    "model.disk_load.duration_ms",
    unit="ms",
    description="Duration to load model from disk",
)


# Don't let the name fool you, this class is trying to load all the files that will be necessary
# for a given comfyUI workflow. That includes loras, etc.
# TODO: Rename to HordeWorkflowModelsLoader ;)
COMPONENT_FILE_TYPES = {"unet", "vae", "text_encoder"}
"""file_type values loaded as bare components via ``comfy.sd.load_diffusion_model``.

Any other file_type (e.g. the stable cascade stages) only selects which file of a
multi-file model entry to load — the file itself is still a full checkpoint and goes
through ``load_checkpoint_guess_config``.
"""


def main_loader_cache_key(horde_model_name: str, file_type: str | None) -> ComponentCacheKey:
    """Return the component cache key from which a :class:`HordeCheckpointLoader` load serves its model.

    A bare component is keyed by its slot and ``<model name>:<file_type>``. Any other load shares the one
    checkpoint entry under the bare model name.
    """
    if file_type in COMPONENT_FILE_TYPES:
        return ComponentCacheKey(
            _COMPONENT_FILE_TYPE_KINDS.get(file_type, ComponentSlotKind.CHECKPOINT),
            f"{horde_model_name}:{file_type}",
        )
    return ComponentCacheKey(ComponentSlotKind.CHECKPOINT, horde_model_name)


class HordeCheckpointLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "will_load_loras": ("<bool>",),
                "seamless_tiling_enabled": ("<bool>",),
                "horde_model_name": ("<horde model name>",),
                "ckpt_name": ("<ckpt name>",),
                "file_type": ("<file type>",),  # TODO: Make this optional
            },
            "optional": {
                "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],),  # Unet model type
                # Disaggregated stages load only the component they run: a sample stage loads the UNet
                # (output_clip/output_vae False), a text-encode stage the CLIP (output_model/output_vae
                # False), an image lane the VAE. Absent flags default to a full checkpoint load.
                "output_model": ("<bool>",),
                "output_vae": ("<bool>",),
                "output_clip": ("<bool>",),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load_checkpoint"

    CATEGORY = "loaders"

    def preload(
        self,
        horde_model_name: str,
        *,
        will_load_loras: bool,
        seamless_tiling_enabled: bool,
        diffusion_model_only: bool,
    ) -> tuple[Any, ...]:
        """Load *horde_model_name* into the component cache under the key its run's graph asks for.

        The ``file_type`` comes from
        :func:`hordelib.pipeline.families.image_gen.baselines.main_loader_file_type`, which the run's graph
        reads too, so a split-files model is cached as its bare diffusion model and the run's load is a
        hit. Under any other key the run maps the file a second time beside the preload's mapping.

        A split-files model's text encoder and VAE are also paged in when they are already in this process's
        cache (see :func:`_prefetch_cached_split_components`). This happens even when *diffusion_model_only* is
        True, because the prefetch reads only components that this process already holds.

        Args:
            horde_model_name: The model to load.
            will_load_loras: Whether the job this preload serves will patch the model.
            seamless_tiling_enabled: Whether to apply seamless tiling to the loaded components.
            diffusion_model_only: Omit a checkpoint's text encoders and VAE. A split-files load carries
                only the diffusion model either way.

        Returns:
            The loader's ``(model, clip, vae, ...)`` tuple.
        """
        from hordelib.pipeline.families.image_gen.baselines import UNET_FILE_TYPE, main_loader_file_type
        from hordelib.pipeline.resolution import resolve_image_model

        context = resolve_image_model(horde_model_name)
        file_type = main_loader_file_type(context.baseline)
        result = self.load_checkpoint(
            will_load_loras=will_load_loras,
            seamless_tiling_enabled=seamless_tiling_enabled,
            horde_model_name=horde_model_name,
            file_type=file_type,
            output_vae=not diffusion_model_only,
            output_clip=not diffusion_model_only,
            preloading=True,
        )
        if file_type == UNET_FILE_TYPE:
            _prefetch_cached_split_components(context)
        return result

    @logfire.instrument("model.load_checkpoint", extract_args=False)
    def load_checkpoint(
        self,
        will_load_loras: bool,
        seamless_tiling_enabled: bool,
        horde_model_name: str,
        ckpt_name: str | None = None,
        file_type: str | None = None,
        weight_dtype: str | None = None,
        output_model=True,  # False for a text-encode/decode stage that skips the UNet
        output_vae=True,  # this arg is required by comfyui internals
        output_clip=True,  # this arg is required by comfyui internals
        preloading=False,
    ):
        logger.info(
            "Loading model checkpoint: model={}, file_type={}, will_load_loras={}, seamless={}",
            horde_model_name,
            file_type,
            will_load_loras,
            seamless_tiling_enabled,
        )

        log_free_ram()
        if file_type is not None:
            logger.debug("Loading model: name={}, file_type={}", horde_model_name, file_type)
        else:
            logger.debug("Loading model: name={}", horde_model_name)
        logger.debug("Model options: will_load_loras={}, seamless_tiling={}", will_load_loras, seamless_tiling_enabled)
        if ckpt_name:
            logger.debug("Checkpoint name: name={}", ckpt_name)
            # Check if the checkpoint name is a path
            if Path(ckpt_name).is_absolute():
                logger.debug("Checkpoint name is an absolute path.")

        if preloading:
            logger.debug("Preloading model.")

        if SharedModelManager.manager.compvis is None:
            raise ValueError("CompVisModelManager is not initialised.")

        cache = SharedModelManager.manager._models_in_ram

        # A VAE-only decode of a monolithic checkpoint (file_type is None) can be served from a small
        # pre-extracted standalone VAE and cached by the VAE's content identity, so models that share a
        # byte-identical VAE hit one cache entry instead of each subset-loading their own multi-gigabyte
        # checkpoint. Any absence (no fresh sidecar, no extracted file, kill-switch set) returns None and
        # falls through to the unchanged subset-load path below.
        vae_only_request = bool(output_vae) and not output_model and not output_clip
        standalone_eligible = vae_only_request and file_type is None and not standalone_vae_path_disabled()
        if standalone_eligible:
            standalone_result = self._load_standalone_vae(
                cache,
                horde_model_name,
                ckpt_name,
                seamless_tiling_enabled,
            )
            if standalone_result is not None:
                return standalone_result

        # A LoRA-bearing job patches the components it is served, and comfy's ModelPatcher.clone shares
        # both the underlying module and its patch backup with the base, so the patching reaches the
        # cached entry. Clearing that is comfy's own job, done lazily when the component is next loaded
        # under a different patch set; declaring the intent here only feeds the cache's restore
        # statistics and its residency reporting.
        if file_type in COMPONENT_FILE_TYPES:
            return self._load_bare_component(
                cache,
                horde_model_name,
                ckpt_name,
                file_type,
                weight_dtype,
                seamless_tiling_enabled,
                will_load_loras,
            )

        return self._load_monolithic_checkpoint(
            cache,
            horde_model_name,
            ckpt_name,
            output_model,
            output_vae,
            output_clip,
            seamless_tiling_enabled,
            will_load_loras,
        )

    def _load_monolithic_checkpoint(
        self,
        cache: ComponentCache,
        horde_model_name: str,
        ckpt_name: str | None,
        output_model: bool,
        output_vae: bool,
        output_clip: bool,
        seamless_tiling_enabled: bool,
        will_mutate: bool,
    ):
        """Serve a full or subset checkpoint through the component cache, cold-loading on a miss.

        A cached tuple satisfies the request only when it carries every component the request asks for; a
        narrower cached tuple (a prior subset load left None in the omitted slots) is a miss that reloads and
        replaces the entry with the broader tuple. Seamless tiling is re-applied on every hit.

        The cache identity is the bare model name: it is stable and free to derive, so a warm hit resolves
        no record or disk path, and every full-or-subset load of a model shares one entry (the property the
        subset-satisfaction check relies on). Checkpoint file resolution happens only on a miss.
        """
        cache_key = main_loader_cache_key(horde_model_name, None)
        collector = get_metrics_collector()

        entry = cache.get(cache_key, will_mutate=will_mutate)
        if entry is not None and not self._entry_serves_requested_file(entry, ckpt_name):
            logger.info(
                "Cached load of {} holds a different declared file than this request asks for; loading from disk.",
                horde_model_name,
            )
            entry = None
        if entry is not None:
            # Indexed access, not unpacking: the cached tuple mirrors load_checkpoint_guess_config's return,
            # which carries trailing elements beyond (model, clip, vae) that this reuse path never touches.
            payload = entry.payload
            cached_model, cached_clip, cached_vae = payload[0], payload[1], payload[2]
            satisfies_request = (
                (not output_model or cached_model is not None)
                and (not output_clip or cached_clip is not None)
                and (not output_vae or cached_vae is not None)
            )
            if satisfies_request:
                cache_hits_counter.add(1)
                collector.record_component_cache_hit()
                collector.record_component_cache_held_mb(cache.held_mb())
                logger.info("Model cache hit: model={}", horde_model_name)
                # A retained component's weights are views over the checkpoint mapping whose pages the OS
                # may have dropped since they were last read; start reading them now so the move into VRAM
                # does not fault them in from disk after the sampling lease is already held.
                _prefetch_served_components(
                    payload,
                    horde_model_name,
                    output_model=output_model,
                    output_clip=output_clip,
                    output_vae=output_vae,
                    stop=entry.prefetch_stop,
                )
                _apply_model_tiling(cached_model, seamless_tiling_enabled)
                _apply_vae_tiling(cached_vae, seamless_tiling_enabled)
                log_free_ram()
                return payload
            logger.info(
                "Cached load of {} lacks a component this request needs; reloading from disk.",
                horde_model_name,
            )

        cache_misses_counter.add(1)
        collector.record_component_cache_miss()
        logger.info("Model cache miss - loading from disk: model={}", horde_model_name)
        _release_single_slot_before_cold_load(cache, cache_key.kind)

        resolved_ckpt_name = self._resolve_monolithic_ckpt_name(horde_model_name, ckpt_name)
        ckpt_path = self._resolve_ckpt_path(resolved_ckpt_name)

        from hordelib.execution.comfy_patches import leased_checkpoint_construction
        from hordelib.execution.zero_copy_load import checked_file_mappings, zero_copy_state_dict_assignment

        with torch.no_grad(), zero_copy_state_dict_assignment(), checked_file_mappings():
            load_start_time = time.time()
            with logfire.span("model.load_checkpoint_guess_config"), leased_checkpoint_construction():
                result = comfy.sd.load_checkpoint_guess_config(
                    ckpt_path,
                    output_model=output_model,
                    output_vae=output_vae,
                    output_clip=output_clip,
                    embedding_directory=folder_paths.get_folder_paths("embeddings"),
                )
            load_duration_ms = (time.time() - load_start_time) * 1000
            disk_load_histogram.record(load_duration_ms)
            collector.record_model_load(
                ModelLoadEvent(
                    model_name=horde_model_name,
                    phase="disk_to_ram",
                    duration_seconds=load_duration_ms / 1000,
                    timestamp=time.time(),
                ),
            )
            logger.info(
                "Model loaded from disk: model={}, load_duration_ms={:.2f}",
                horde_model_name,
                load_duration_ms,
            )
            logger.debug(result)

        # Record the as-constructed convolution padding before any tiling runs, so a later reset returns
        # each architecture to its own padding instead of a blanket "zeros".
        for component in result[:3]:
            capture_pristine_state(component)

        # The weights are still lazy views over the checkpoint mapping; page them in now, off the critical
        # path, so the load into VRAM that follows runs at memory speed rather than disk speed.
        prefetch_stop = threading.Event()
        _prefetch_served_components(
            result,
            horde_model_name,
            output_model=output_model,
            output_clip=output_clip,
            output_vae=output_vae,
            stop=prefetch_stop,
        )

        # A disaggregated stage may have loaded only a subset, so a slot can be None; each helper is a no-op
        # when its component is absent.
        _apply_model_tiling(result[0], seamless_tiling_enabled)
        _apply_vae_tiling(result[2], seamless_tiling_enabled)

        evicted = cache.put(
            ComponentCacheEntry(
                key=cache_key,
                payload=result,
                approx_ram_mb=_estimate_checkpoint_ram_mb(ckpt_path, result),
                source_ckpt_path=str(ckpt_path),
                prefetch_stop=prefetch_stop,
            ),
        )
        self._record_evictions(evicted, cache, collector)

        log_free_ram()
        logger.debug(result)
        return result

    def _load_bare_component(
        self,
        cache: ComponentCache,
        horde_model_name: str,
        ckpt_name: str | None,
        file_type: str,
        weight_dtype: str | None,
        seamless_tiling_enabled: bool,
        will_mutate: bool,
    ):
        """Serve a bare single-component load (``comfy.sd.load_diffusion_model``) through the component cache.

        Component file_types (unet, vae, text_encoder) select one file of a multi-file model and load it as a
        single object; the cached tuple is ``(component, None, None)``. A cache hit returns the tuple as-is.
        """
        cache_key = main_loader_cache_key(horde_model_name, file_type)
        collector = get_metrics_collector()

        entry = cache.get(cache_key, will_mutate=will_mutate)
        if entry is not None:
            cache_hits_counter.add(1)
            collector.record_component_cache_hit()
            collector.record_component_cache_held_mb(cache.held_mb())
            logger.info("Model cache hit: model={}, file_type={}", horde_model_name, file_type)
            # The retained component may have cold pages behind it; read them before the lease wait.
            _prefetch_served_components(
                entry.payload,
                horde_model_name,
                output_model=True,
                output_clip=False,
                output_vae=False,
                model_component_name=file_type,
                stop=entry.prefetch_stop,
            )
            log_free_ram()
            return entry.payload

        cache_misses_counter.add(1)
        collector.record_component_cache_miss()
        logger.info("Model cache miss - loading from disk: model={}, file_type={}", horde_model_name, file_type)
        _release_single_slot_before_cold_load(cache, cache_key.kind)

        resolved_ckpt_name = self._resolve_component_file(horde_model_name, ckpt_name, file_type)
        ckpt_path = self._resolve_ckpt_path(resolved_ckpt_name)

        # Keep the checkpoint's mmap-backed tensors as the module weights where byte-identical
        # (dtype-matching) instead of copying them into private memory: sibling processes pinning the
        # same model then share one set of physical pages via the OS page cache. See
        # hordelib.execution.zero_copy_load for the exact adoption rules and fallbacks.
        from hordelib.execution.zero_copy_load import checked_file_mappings, zero_copy_state_dict_assignment

        with torch.no_grad(), zero_copy_state_dict_assignment(), checked_file_mappings():
            load_start_time = time.time()
            with logfire.span("model.load_diffusion_model", file_type=file_type):
                model_options: dict[str, Any] = {}
                if weight_dtype == "fp8_e4m3fn":
                    model_options["dtype"] = torch.float8_e4m3fn
                elif weight_dtype == "fp8_e4m3fn_fast":
                    model_options["dtype"] = torch.float8_e4m3fn
                    model_options["fp8_optimizations"] = True
                elif weight_dtype == "fp8_e5m2":
                    model_options["dtype"] = torch.float8_e5m2
                loaded_component = comfy.sd.load_diffusion_model(
                    ckpt_path,
                    model_options=model_options,
                )
                logger.debug(loaded_component)
                # HordeCheckpointLoader declares (MODEL, CLIP, VAE) outputs, but a component
                # load produces a single model object. Pad to the declared arity: ComfyUI calls
                # len() on the returned value to map node outputs (a bare ModelPatcher raises
                # "object of type 'ModelPatcher' has no len()"), and component pipelines (e.g.
                # qwen) wire CLIP/VAE from their own loader nodes, so None here is correct.
                result = (loaded_component, None, None)
            load_duration_ms = (time.time() - load_start_time) * 1000
            disk_load_histogram.record(load_duration_ms)
            collector.record_model_load(
                ModelLoadEvent(
                    model_name=f"{horde_model_name}:{file_type}",
                    phase="disk_to_ram",
                    duration_seconds=load_duration_ms / 1000,
                    timestamp=time.time(),
                ),
            )
            logger.info(
                "Model loaded from disk: model={}, file_type={}, load_duration_ms={:.2f}",
                horde_model_name,
                file_type,
                load_duration_ms,
            )
            logger.debug(result)

        capture_pristine_state(result[0])
        prefetch_stop = threading.Event()
        _prefetch_served_components(
            result,
            horde_model_name,
            output_model=True,
            output_clip=False,
            output_vae=False,
            model_component_name=file_type,
            stop=prefetch_stop,
        )
        _apply_component_tiling(result[0], file_type, seamless_tiling_enabled)

        evicted = cache.put(
            ComponentCacheEntry(
                key=cache_key,
                payload=result,
                approx_ram_mb=approx_ram_mb_from_bytes(cache_key.kind, _safe_file_size(ckpt_path)),
                source_ckpt_path=str(ckpt_path),
                prefetch_stop=prefetch_stop,
            ),
        )
        self._record_evictions(evicted, cache, collector)

        log_free_ram()
        logger.debug(result)
        return result

    def _load_standalone_vae(
        self,
        cache: ComponentCache,
        horde_model_name: str,
        ckpt_name: str | None,
        seamless_tiling_enabled: bool,
    ) -> tuple[Any, Any, Any, Any] | None:
        """Serve a VAE-only request from the checkpoint's pre-extracted standalone VAE, or None to fall back.

        Resolves the monolithic checkpoint, consults its component-identity sidecar, and when a fresh sidecar
        records an on-disk extracted VAE, serves that VAE keyed by its content hash so two models embedding
        byte-identical VAE weights share one cached entry. Returns None (fall back to the subset load) whenever
        any of that is unavailable, so the standalone path never alters behaviour it cannot improve.

        The returned tuple mirrors the subset load's ``(model, clip, vae, clipvision)`` shape with only the VAE
        populated, so the cache and downstream node-output mapping are indistinguishable from the subset path.
        """
        ckpt_path = _resolve_monolithic_checkpoint_path(horde_model_name, ckpt_name)
        if ckpt_path is None:
            return None

        plan = plan_standalone_vae_load(ckpt_path, _locate_vae_file)
        if plan is None:
            return None

        cache_key = ComponentCacheKey(ComponentSlotKind.VAE, plan.cache_key)
        collector = get_metrics_collector()

        entry = cache.get(cache_key)
        if entry is not None:
            cache_hits_counter.add(1)
            collector.record_component_cache_hit()
            collector.record_component_cache_held_mb(cache.held_mb())
            logger.info(
                "VAE cache hit by content identity: model={}, key={}",
                horde_model_name,
                plan.cache_key,
            )
            # The retained VAE may have cold pages behind it; read them before the decode needs them.
            _prefetch_served_components(
                entry.payload,
                horde_model_name,
                output_model=False,
                output_clip=False,
                output_vae=True,
                stop=entry.prefetch_stop,
            )
            _apply_vae_tiling(entry.payload[2], seamless_tiling_enabled)
            log_free_ram()
            return entry.payload

        cache_misses_counter.add(1)
        collector.record_component_cache_miss()
        logger.info(
            "Loading standalone VAE from disk: model={}, file={}, key={}",
            horde_model_name,
            plan.vae_file_path.name,
            plan.cache_key,
        )
        _release_single_slot_before_cold_load(cache, cache_key.kind)

        from hordelib.execution.zero_copy_load import checked_file_mappings, zero_copy_state_dict_assignment

        with torch.no_grad(), zero_copy_state_dict_assignment(), checked_file_mappings():
            load_start_time = time.time()
            state_dict = comfy.utils.load_torch_file(str(plan.vae_file_path))
            loaded_vae = comfy.sd.VAE(sd=state_dict)
            load_duration_ms = (time.time() - load_start_time) * 1000
            disk_load_histogram.record(load_duration_ms)
            collector.record_model_load(
                ModelLoadEvent(
                    model_name=plan.cache_key,
                    phase="disk_to_ram",
                    duration_seconds=load_duration_ms / 1000,
                    timestamp=time.time(),
                ),
            )

        # Acquired without declaring mutation regardless of the job's LoRA intent: LoRA patches attach to
        # the UNet and text encoders, never the VAE, so a LoRA-bearing job's decode shares this entry
        # without leaving residue and counting it as a mutator would misreport the statistics.
        result: tuple[Any, Any, Any, Any] = (None, None, loaded_vae, None)
        capture_pristine_state(loaded_vae)
        vae_entry = ComponentCacheEntry(
            key=cache_key,
            payload=result,
            approx_ram_mb=approx_ram_mb_from_bytes(ComponentSlotKind.VAE, plan.vae_tensor_bytes),
            source_ckpt_path=str(plan.vae_file_path),
        )
        evicted = cache.put(vae_entry)
        self._record_evictions(evicted, cache, collector)
        _prefetch_served_components(
            result,
            horde_model_name,
            output_model=False,
            output_clip=False,
            output_vae=True,
            stop=vae_entry.prefetch_stop,
        )
        _apply_vae_tiling(loaded_vae, seamless_tiling_enabled)
        log_free_ram()
        return result

    @staticmethod
    def _record_evictions(
        evicted: list[ComponentCacheEntry],
        cache: ComponentCache,
        collector,
    ) -> None:
        """Log any budget evictions and record their count and the resulting residency into the collector."""
        if evicted:
            logger.debug(
                "Component cache evicted entries to fit budget: identities={}",
                [entry.key.identity for entry in evicted],
            )
            collector.record_component_cache_evictions(len(evicted))
            # A budget eviction is a host-memory release boundary: ask the OS to reclaim the displaced
            # component's cold pages (throttled and best-effort; a no-op for pages the comfy layer still
            # holds).
            trim_host_after_component_release()
            _release_device_cache_after_eviction()
        collector.record_component_cache_held_mb(cache.held_mb())

    @staticmethod
    def _entry_serves_requested_file(entry: ComponentCacheEntry, ckpt_name: str | None) -> bool:
        """Whether a cached checkpoint entry holds the file an explicitly-named request asks for.

        The cache identity is the horde model name, but one model may declare several checkpoint files
        served through the same loader node (Stable Cascade's stage_b and stage_c load under one model
        name), and a name-keyed hit would hand one stage's weights to the other stage's sampler. The entry
        records the path it was loaded from, so a request naming a different file loads from disk instead
        of serving the wrong weights. A request naming no file keeps the name-only behavior and takes
        whichever declared file the entry holds.
        """
        if not ckpt_name:
            return True
        return Path(entry.source_ckpt_path).name == Path(ckpt_name).name

    def _resolve_monolithic_ckpt_name(
        self,
        horde_model_name: str,
        ckpt_name: str | None,
    ) -> str | None:
        """Resolve the file_type-None checkpoint's on-disk file name (the model's first declared file).

        Returns *ckpt_name* verbatim when given, otherwise the model's first declared file. Raises when the
        model is unavailable. Called only on a cache miss.
        """
        if ckpt_name:
            return ckpt_name

        compvis = SharedModelManager.manager.compvis
        if compvis is None or not compvis.is_model_available(horde_model_name):
            raise ValueError(f"Model {horde_model_name} is not available.")

        file_entries = compvis.get_model_filenames(horde_model_name)
        first_entry = next(iter(file_entries), None)
        if first_entry is None:
            return None
        file_path = first_entry["file_path"]
        return str(file_path) if file_path.is_absolute() else file_path.name

    def _resolve_component_file(
        self,
        horde_model_name: str,
        ckpt_name: str | None,
        file_type: str,
    ) -> str:
        """Resolve the on-disk file name for a bare-component (file_type) load, raising when none matches."""
        if ckpt_name:
            return ckpt_name

        compvis = SharedModelManager.manager.compvis
        if compvis is None or not compvis.is_model_available(horde_model_name):
            raise ValueError(f"Model {horde_model_name} is not available.")

        for file_entry in compvis.get_model_filenames(horde_model_name):
            if file_entry.get("file_type") == file_type:
                return file_entry["file_path"].name
        raise ValueError(f"No {file_type} file for model {horde_model_name}.")

    @staticmethod
    def _resolve_ckpt_path(ckpt_name: str | None) -> str:
        """Turn a resolved checkpoint file name into an absolute on-disk path, raising when it cannot be found."""
        if ckpt_name is None:
            raise ValueError("No model file name provided.")
        if Path(ckpt_name).is_absolute():
            return ckpt_name
        full_path = folder_paths.get_full_path("checkpoints", ckpt_name)
        if full_path is None:
            raise ValueError(f"Model file {ckpt_name} not found.")
        return full_path


def _prefetch_served_components(
    payload: tuple[Any, ...],
    horde_model_name: str,
    *,
    output_model: bool,
    output_clip: bool,
    output_vae: bool,
    model_component_name: str = "unet",
    stop: threading.Event | None = None,
) -> None:
    """Start a background page-in of each requested component of a served payload; never raises.

    Only the slots the request asks for are read, in the order the graph needs them: text encoder (slot 1),
    model (slot 0), VAE (slot 2). Each is one ``prefetch_module_weights_async`` call labelled
    ``<horde_model_name>:<component>``; its per-module in-flight dedup makes a repeat for the same module, such
    as the sampler-entry prefetch, harmless. A bare-component load carries its ModelPatcher in slot 0 whatever
    its file type, so *model_component_name* names that slot's component in the label.

    The module is read through the attribute each comfy type assigns unconditionally in its constructor:
    ``ModelPatcher.model``, ``comfy.sd.CLIP.cond_stage_model`` and ``comfy.sd.VAE.first_stage_model``. A CLIP's
    or VAE's ``patcher.model`` is the same module, but a VAE built from a state dict with no recognised weights
    sets ``first_stage_model`` to None and returns before it creates a patcher, so that route is absent there.
    A slot that is None or yields no ``torch.nn.Module`` is skipped.

    *stop* is the serving cache entry's :attr:`ComponentCacheEntry.prefetch_stop`, which the cache sets when
    the entry leaves it, so a read still running for an evicted component ends at its next tensor.
    """
    requested_slots = (
        (output_clip, 1, "text_encoder", "cond_stage_model"),
        (output_model, 0, model_component_name, "model"),
        (output_vae, 2, "vae", "first_stage_model"),
    )
    for requested, slot_index, component_name, module_attribute in requested_slots:
        if not requested or slot_index >= len(payload):
            continue
        label = f"{horde_model_name}:{component_name}"
        try:
            module = getattr(payload[slot_index], module_attribute, None)
            if not isinstance(module, torch.nn.Module):
                logger.debug("Weight prefetch skipped for {}: the served component carries no module", label)
                continue
            prefetch_module_weights_async(module, label=label, stop=stop)
        except Exception as exc:
            logger.debug("Weight prefetch skipped for {}: {}", label, exc)


def _release_single_slot_before_cold_load(cache: ComponentCache, kind: ComponentSlotKind) -> None:
    """Release the entries a cold load of *kind* displaces when the cache runs in single-slot mode.

    In single-slot mode (budget 0) those entries are about to be displaced anyway. Releasing them before the
    multi-gigabyte disk read keeps the swap's transient RAM profile at one copy of the component. Entries of
    other kinds stay, so a split-files model's diffusion model, text encoder and VAE are resident together, as
    a checkpoint's are within its one entry (see :meth:`ComponentCache.release_single_slot`). A budgeted cache
    keeps its entries, and eviction to fit is the insert's job.
    """
    if cache.budget_mb == 0:
        cache.release_single_slot(kind)
        # The single-slot replacement just dropped the resident component; reclaim its cold pages before
        # the cold load faults the replacement in (throttled and best-effort, no-op for pages the comfy
        # layer still holds).
        trim_host_after_component_release()
        _release_device_cache_after_eviction()


def _release_device_cache_after_eviction() -> None:
    """Return the device memory of an evicted component to the driver.

    An evicted entry may still hold weights on the device (a model retained across jobs is such an entry);
    dropping the last reference frees them into torch's caching allocator, not to the card, and nothing on
    the preload path empties that cache. Sibling processes then read the card as still full for as long as
    this process idles, so a clearance that needed the room waits on it. Best-effort: a failure here only
    means the memory returns at the next load's own free.
    """
    try:
        comfy.model_management.soft_empty_cache()
    except Exception as exc:
        logger.debug("Device cache release after eviction failed: {}", exc)


def serve_split_text_encoder(
    load_from_disk: Callable[[], tuple[Any, ...]],
    *,
    clip_name: str,
    clip_type_name: str,
    device: str,
) -> tuple[Any, ...]:
    """Serve a split-files graph's ``CLIPLoader`` output through the component cache.

    The stock loader builds a new CLIP, and so a new ModelPatcher, on every call. ComfyUI tracks loaded
    models by patcher identity, so on a process whose diffusion model is retained across jobs (no unload
    between them) each job's fresh copy is uploaded beside the previous ones, which stay loaded.
    Serving the resident copy keeps one patcher per file, which ComfyUI finds already loaded.

    Args:
        load_from_disk: Runs the stock loader for this request. Called only on a cache miss.
        clip_name: The ``text_encoders`` file name the node was given.
        clip_type_name: The node's ``type`` input. The same file wraps differently per CLIP type.
        device: The node's ``device`` input. A CPU-pinned load is a different object.

    Returns:
        The node's output tuple, ``(clip,)``.
    """
    full_path = folder_paths.get_full_path("text_encoders", clip_name)
    if full_path is None:
        # The stock loader owns the not-found error for a name it cannot resolve.
        return load_from_disk()
    cache_key = split_text_encoder_cache_key(clip_name=clip_name, clip_type_name=clip_type_name, device=device)
    return _serve_split_component(cache_key, full_path, load_from_disk, prefetch_label_name=clip_name)


def serve_split_vae(load_from_disk: Callable[[], tuple[Any, ...]], *, vae_name: str) -> tuple[Any, ...]:
    """Serve a split-files graph's ``VAELoader`` output through the component cache.

    The VAE counterpart of :func:`serve_split_text_encoder`, for the same reason. Names that do not resolve
    to a file in the ``vae`` folder (``pixel_space``, the tiny autoencoders) are cheap to build and go
    straight to the stock loader.

    Args:
        load_from_disk: Runs the stock loader for this request. Called only on a cache miss.
        vae_name: The ``vae`` file name the node was given.

    Returns:
        The node's output tuple, ``(vae,)``.
    """
    full_path = folder_paths.get_full_path("vae", vae_name)
    if full_path is None:
        return load_from_disk()
    cache_key = split_vae_cache_key(vae_name=vae_name)
    return _serve_split_component(cache_key, full_path, load_from_disk, prefetch_label_name=vae_name)


def split_text_encoder_cache_key(*, clip_name: str, clip_type_name: str, device: str) -> ComponentCacheKey:
    """Return the component cache key of a split-files graph's ``CLIPLoader`` output.

    Args:
        clip_name: The ``text_encoders`` file name given to the node.
        clip_type_name: The node's ``type`` input. The same file loads as a different object per CLIP type.
        device: The node's ``device`` input. A load on the CPU is a different object.
    """
    identity_prefix = split_text_encoder_identity_prefix(clip_name=clip_name, clip_type_name=clip_type_name)
    return ComponentCacheKey(ComponentSlotKind.CLIP, f"{identity_prefix}{device}")


def split_text_encoder_identity_prefix(*, clip_name: str, clip_type_name: str) -> str:
    """Return the part of a split text encoder's cache identity that comes before the node's device.

    The device is an input of the graph's ``CLIPLoader`` node, so a reader outside the graph looks the
    encoder up by this prefix.
    """
    return f"text_encoders/{clip_name}:{clip_type_name}:"


def split_vae_cache_key(*, vae_name: str) -> ComponentCacheKey:
    """Return the component cache key of a split-files graph's ``VAELoader`` output for *vae_name*."""
    return ComponentCacheKey(ComponentSlotKind.VAE, f"vae/{vae_name}")


def _serve_split_component(
    cache_key: ComponentCacheKey,
    full_path: str,
    load_from_disk: Callable[[], tuple[Any, ...]],
    *,
    prefetch_label_name: str,
) -> tuple[Any, ...]:
    """Return the resident payload for *cache_key*, or load it with *load_from_disk* and cache it.

    Either way the served component's weights are paged in on a background thread. The prefetch label is
    ``<prefetch_label_name>:<component>``. The caller passes the file name because the loader node is given
    only a file name.
    """
    cache = process_component_cache()
    if cache is None:
        return _load_split_component_from_disk(load_from_disk, cache_key.kind)
    collector = get_metrics_collector()

    entry = cache.get(cache_key)
    if entry is not None:
        cache_hits_counter.add(1)
        collector.record_component_cache_hit()
        collector.record_component_cache_held_mb(cache.held_mb())
        logger.info("Split component cache hit: identity={}", cache_key.identity)
        # A split component released to the file-backed CPU copy between jobs may have cold pages. Read them
        # on a background thread so the next upload does not fault them in from disk.
        _prefetch_split_component(entry.payload, prefetch_label_name, kind=cache_key.kind, stop=entry.prefetch_stop)
        return entry.payload

    cache_misses_counter.add(1)
    collector.record_component_cache_miss()
    logger.info("Split component cache miss - loading from disk: identity={}", cache_key.identity)
    _release_single_slot_before_cold_load(cache, cache_key.kind)

    result = _load_split_component_from_disk(load_from_disk, cache_key.kind)
    split_entry = ComponentCacheEntry(
        key=cache_key,
        payload=result,
        approx_ram_mb=approx_ram_mb_from_bytes(cache_key.kind, _safe_file_size(full_path)),
        source_ckpt_path=full_path,
    )
    evicted = cache.put(split_entry)
    HordeCheckpointLoader._record_evictions(evicted, cache, collector)
    _prefetch_split_component(result, prefetch_label_name, kind=cache_key.kind, stop=split_entry.prefetch_stop)
    return result


def _load_split_component_from_disk(
    load_from_disk: Callable[[], tuple[Any, ...]],
    kind: ComponentSlotKind,
) -> tuple[Any, ...]:
    """Run a split loader's stock load and tag the weights still backed by the file mapping.

    The stock loader maps the file itself, and a quantized layer adopts the mapped tensor as its weight. The
    mapping guard records where the mapping lies, so those weights are tagged and ComfyUI does not pin them
    when a later load leaves them off the device. Pinning would copy every mapped page into private memory
    during that load. For a mapping that the host could not commit, the guard raises an error with the file's
    name.
    """
    from hordelib.execution.zero_copy_load import checked_file_mappings, tag_file_backed_weights

    with checked_file_mappings():
        payload = load_from_disk()
        component = payload[0] if payload else None
        module_attribute = "cond_stage_model" if kind is ComponentSlotKind.CLIP else "first_stage_model"
        module = getattr(component, module_attribute, None)
        if isinstance(module, torch.nn.Module):
            tag_file_backed_weights(module)
    return payload


def _prefetch_split_component(
    payload: tuple[Any, ...],
    label_name: str,
    *,
    kind: ComponentSlotKind,
    stop: threading.Event,
) -> None:
    """Start a background page-in of the one component of a split loader. Does not raise.

    A split payload holds the component in slot 0. This function moves it to the slot used by a checkpoint
    payload, so :func:`_prefetch_served_components` reads it through the same attribute and labels it
    ``text_encoder`` or ``vae``, as for a checkpoint.

    Args:
        payload: The split loader's output tuple, ``(clip,)`` or ``(vae,)``.
        label_name: The name before the colon in the prefetch label.
        kind: The cache slot kind of the component, ``CLIP`` or ``VAE``.
        stop: The serving cache entry's :attr:`ComponentCacheEntry.prefetch_stop`.
    """
    component = payload[0] if payload else None
    is_text_encoder = kind is ComponentSlotKind.CLIP
    _prefetch_served_components(
        (None, component if is_text_encoder else None, None if is_text_encoder else component),
        label_name,
        output_model=False,
        output_clip=is_text_encoder,
        output_vae=not is_text_encoder,
        stop=stop,
    )


def _prefetch_cached_split_components(context: "ModelContext") -> None:
    """Start a page-in of a split-files model's text encoder and VAE if they are cached. Does not load them.

    A warm of an idle process requests only the diffusion model, so without this the encoder's pages stay cold
    until the job's upload faults them in from disk. A component that is not cached is left for the job to
    load, because a warm must not start a cold disk read of a multi-gigabyte encoder.

    Args:
        context: The resolved model. The component file names come from
            :func:`hordelib.pipeline.families.image_gen.steps.split_component_loader_inputs`, which also sets
            the run's graph inputs, so the keys match the entries made by the run's loaders.
    """
    from hordelib.pipeline.families.image_gen.steps import split_component_loader_inputs

    cache = process_component_cache()
    if cache is None:
        return
    loader_inputs = split_component_loader_inputs(context)
    entries: list[ComponentCacheEntry] = []
    if loader_inputs.clip_name is not None and loader_inputs.clip_type is not None:
        entries.extend(
            cache.peek_identity_prefix(
                ComponentSlotKind.CLIP,
                split_text_encoder_identity_prefix(
                    clip_name=loader_inputs.clip_name,
                    clip_type_name=loader_inputs.clip_type,
                ),
            ),
        )
    if loader_inputs.vae_name is not None:
        vae_entry = cache.peek(split_vae_cache_key(vae_name=loader_inputs.vae_name))
        if vae_entry is not None:
            entries.append(vae_entry)

    for entry in entries:
        _prefetch_split_component(
            entry.payload,
            context.horde_model_name,
            kind=entry.key.kind,
            stop=entry.prefetch_stop,
        )


def _locate_vae_file(file_name: str) -> Path | None:
    """Return the on-disk path of an extracted standalone VAE by name, via ComfyUI's ``vae`` folder search."""
    full_path = folder_paths.get_full_path("vae", file_name)
    return Path(full_path) if full_path else None


def _resolve_monolithic_checkpoint_path(horde_model_name: str, ckpt_name: str | None) -> Path | None:
    """Resolve the monolithic checkpoint path for a VAE-only request, or None when it cannot be found.

    Mirrors the main-flow resolution for the ``file_type is None`` case (the checkpoint is the model's first
    declared file), but returns None on any miss rather than raising, so the standalone path always falls
    back cleanly to the subset load.
    """
    name = ckpt_name
    if not name:
        compvis = SharedModelManager.manager.compvis
        if compvis is None or not compvis.is_model_available(horde_model_name):
            return None
        try:
            file_entries = compvis.get_model_filenames(horde_model_name)
        except ValueError:
            return None
        first_entry = next(iter(file_entries), None)
        if first_entry is None:
            return None
        file_path = first_entry["file_path"]
        name = str(file_path) if file_path.is_absolute() else file_path.name

    if Path(name).is_absolute():
        candidate = Path(name)
        return candidate if candidate.exists() else None

    full_path = folder_paths.get_full_path("checkpoints", name)
    return Path(full_path) if full_path else None


def _safe_file_size(path: str) -> int | None:
    """Return the on-disk byte size of *path*, or None when it cannot be stat-ed."""
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _safe_read_sidecar(ckpt_path: str):
    """Read a checkpoint's component-identity sidecar for RAM estimation, warning once on failure."""
    global _sidecar_estimate_warned
    try:
        return read_sidecar(Path(ckpt_path))
    except Exception:
        if not _sidecar_estimate_warned:
            logger.warning("Component RAM estimation could not read a sidecar; using conservative constants.")
            _sidecar_estimate_warned = True
        return None


def _estimate_checkpoint_ram_mb(ckpt_path: str, payload: tuple) -> float:
    """Estimate the RAM cost of a loaded checkpoint tuple from its sidecar, or a conservative constant.

    Sums only the components actually present in *payload*: the UNet-ish residual for the model slot, the
    text-encoder tensor bytes for the CLIP slot, and the VAE tensor bytes for the VAE slot. Without a usable
    sidecar it falls back to the per-kind constant, never raising.
    """
    sidecar = _safe_read_sidecar(ckpt_path)
    if sidecar is not None:
        total_bytes = 0
        if payload[0] is not None:
            total_bytes += sidecar.residual_tensor_bytes
        if len(payload) > 1 and payload[1] is not None:
            text_encoders = sidecar.embedded.get(ComponentKind.TEXT_ENCODERS.value)
            if text_encoders is not None:
                total_bytes += text_encoders.tensor_bytes
        if len(payload) > 2 and payload[2] is not None:
            vae = sidecar.embedded.get(ComponentKind.VAE.value)
            if vae is not None:
                total_bytes += vae.tensor_bytes
        if total_bytes > 0:
            return approx_ram_mb_from_bytes(ComponentSlotKind.CHECKPOINT, total_bytes)
    return approx_ram_mb_from_bytes(ComponentSlotKind.CHECKPOINT, None)


def _apply_model_tiling(model: Any, seamless_tiling_enabled: bool) -> None:
    """Retune a model's Conv2d padding for seamless tiling (or reset it); a no-op when *model* is None.

    Also a no-op for objects that are not ModelPatcher-shaped (no ``model`` attribute), such as a bare text
    encoder: the retune only applies to Conv2d-bearing diffusion modules, and the pre-helper code applied
    nothing at all to bare components.
    """
    if model is None or not hasattr(model, "model"):
        return
    model.model.apply(make_circular if seamless_tiling_enabled else make_regular)


def _apply_vae_tiling(vae: Any, seamless_tiling_enabled: bool) -> None:
    """Retune a VAE's Conv2d padding for seamless tiling (or reset it); a no-op when *vae* is None."""
    if vae is None:
        return
    if seamless_tiling_enabled:
        make_circular_vae(vae)
    else:
        make_regular_vae(vae)


def _apply_component_tiling(component: Any, file_type: str | None, seamless_tiling_enabled: bool) -> None:
    """Retune a bare-component load's tiling: the VAE via the VAE helpers, any other component as a model.

    A ``vae`` component is normalized through the VAE helpers; every other component (unet, text encoder) is
    a diffusion ModelPatcher whose Conv2d padding is normalized via the model helpers. Both are no-ops for
    architectures the retune does not apply to.
    """
    if file_type == "vae":
        _apply_vae_tiling(component, seamless_tiling_enabled)
    else:
        _apply_model_tiling(component, seamless_tiling_enabled)


def make_circular(m):
    if isinstance(m, torch.nn.Conv2d):
        m.padding_mode = "circular"


def make_circular_vae(m):
    # Not every VAE exposes a `first_stage_model`: newer architectures (e.g. Z-Image/Lumina2) return a
    # VAE whose `first_stage_model` is None, so reaching into it to retune Conv2d padding would raise and
    # take down the whole load. Seamless tiling simply doesn't apply to those, so skip it rather than fault.
    first_stage_model = getattr(m, "first_stage_model", None)
    if first_stage_model is None:
        logger.debug("VAE has no first_stage_model; skipping circular tiling for this architecture")
        return
    first_stage_model.apply(make_circular)


def make_regular(m):
    # Resets to the padding each convolution was constructed with, recorded by capture_pristine_state at
    # load. A blanket reset to "zeros" is only right for architectures built that way: the pinned tree
    # has convolutions constructed with "replicate" (the Genmo/Mochi and ACE VAEs), and forcing those to
    # "zeros" would silently change what they decode.
    restore_conv2d_padding(m)


def make_regular_vae(m):
    first_stage_model = getattr(m, "first_stage_model", None)
    if first_stage_model is None:
        logger.debug("VAE has no first_stage_model; skipping regular tiling for this architecture")
        return
    first_stage_model.apply(make_regular)


NODE_CLASS_MAPPINGS = {"HordeCheckpointLoader": HordeCheckpointLoader}
