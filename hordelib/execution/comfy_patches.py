"""hordelib's ComfyUI monkeypatches.

These hijacks override ComfyUI's model-management behavior so the AI Horde worker can run
multiple aggressive instances on one GPU. They are **order-sensitive**: they are captured and
applied at specific points during ``hordelib.comfy_horde.do_comfy_import()`` — do not apply
them at import time, and do not reorder the capture calls there.

ComfyUI is only imported inside functions here (after ``do_comfy_import`` has run); the module
itself is importable at any time.
"""

import contextlib
import dataclasses
import hashlib
import importlib
import itertools
import json
import numbers
import threading
import time
import typing
from collections.abc import Callable, Sequence
from enum import StrEnum

import logfire
import PIL.Image
import torch
from loguru import logger

_originals: dict[str, Callable] = {}
"""The original ComfyUI callables, keyed by monkeypatch name. Populated by capture_and_patch()."""

_comfy_execution_module: typing.Any = None
"""ComfyUI's ``execution`` module, registered during do_comfy_import()."""

FORCE_LOAD_SKIP_CLASS_NAMES: tuple[str, ...] = (
    "StableCascade_C",
    "StableCascade_B",
    "SDXL",
    "SDXLRefiner",
    "Flux",
    "QwenImage",
    "Lumina2",
    "Krea2",
    "MOSSImage",
    "Anima",
)
"""The comfy ``model_base`` class names hordelib must keep in lockstep with ComfyUI.

The default :data:`models_not_to_force_load` is derived from this flat list, which must stay a
horde_model_reference-free literal so this module remains importable anywhere. The
baseline-keyed declaration lives in the image family's ``BaselineProfile`` table
(:mod:`hordelib.pipeline.families.image_gen.baselines`); ComfyUI has no notion of horde
baselines, so neither can be derived from comfy and both are hand-maintained —
:func:`assert_force_load_class_names_exist` fails fast at startup if the two disagree or any
name has drifted from ``comfy.model_base`` (a silent miss would let an oversized model be
force-loaded and OOM/segfault).
"""

models_not_to_force_load: list = list(FORCE_LOAD_SKIP_CLASS_NAMES)
"""comfy ``model_base`` class names whose models must NOT be force-loaded onto the GPU (default).

Entries are matched by **class identity** (``isinstance`` against the resolved
``comfy.model_base`` class), not by substring, so naming quirks — e.g. the comfy class
``QwenImage`` versus the baseline value ``qwen_image`` — cannot silently break the match the
way the old ``str(type(model)).lower()`` substring test did. Consumers may override this via
``initialise(models_not_to_force_load=...)``; any entry that does not resolve to a real
``comfy.model_base`` class falls back to a lowercase substring match for backwards compatibility
with older raw-string configs.
"""

disable_force_loading: bool = False

FORCE_LOAD_VRAM_SAFETY_FRACTION: float = 0.95
"""Force a full GPU load only when the model(s) fit within this fraction of free VRAM.

Defense-in-depth that does not depend on ``models_not_to_force_load``: a model larger than the
available VRAM (e.g. a 20GB unet on a 16GB GPU) is never force-loaded, because ComfyUI's
force_full_load path crashes (segfaults) rather than falling back to offloading when the
weights cannot fit.
"""

BASELINE_FORCE_LOAD_CLASS_NAMES: dict = {}
"""``KNOWN_IMAGE_GENERATION_BASELINE`` -> comfy ``model_base`` class names for the skip list.

hordelib owns the knowledge of which comfy class implements which horde baseline; consumers
(the worker) express force-load policy in baseline enum members and never ship raw class names.
The declaration itself lives in the image family's ``BaselineProfile`` table
(:mod:`hordelib.pipeline.families.image_gen.baselines`); this cache is populated lazily from
it to keep this module importable without horde_model_reference.
"""


def load_embed_hijack(
    embedding_name: str,
    embedding_directory: str | list[str] | None,
    embedding_size: int,
    embed_key: str | None = None,
) -> typing.Any:
    """Reject learned tensors whose width does not fit the active text encoder.

    ComfyUI validates list-form embeddings while loading them, but its common
    ``string_to_param`` and fallback-dictionary paths return the first tensor without
    checking its width. Letting that tensor enter another encoder can turn it into a
    malformed token stream instead of merely ignoring an incompatible embedding.
    """
    embed = _originals["load_embed"](embedding_name, embedding_directory, embedding_size, embed_key)
    if not torch.is_tensor(embed):
        return embed
    if embed.ndim > 0 and embed.shape[-1] == embedding_size:
        return embed

    actual_width = embed.shape[-1] if embed.ndim > 0 else 0
    logger.warning(
        "Ignoring embedding with incompatible text-encoder width: embedding={}, actual={}, expected={}",
        embedding_name,
        actual_width,
        embedding_size,
    )
    return None


def _integer_only_token_batches(token_batches: list[list[tuple]], *, pad_token: int = 0) -> list[list[tuple]]:
    """Drop learned tensors from an ID-only token stream, preserving nonempty batches."""
    sanitized_batches: list[list[tuple]] = []
    dropped = 0
    for batch in token_batches:
        sanitized = [entry for entry in batch if entry and isinstance(entry[0], numbers.Integral)]
        dropped += len(batch) - len(sanitized)
        if not sanitized:
            tuple_length = len(batch[0]) if batch else 2
            sanitized = [(pad_token, 1.0, 0) if tuple_length >= 3 else (pad_token, 1.0)]
        sanitized_batches.append(sanitized)
    if dropped:
        logger.warning("Ignored {} learned embedding token(s) in Anima's ID-only T5 stream", dropped)
    return sanitized_batches


def anima_encode_token_weights_hijack(model: typing.Any, token_weight_pairs: dict[str, list[list[tuple]]]):
    """Keep incompatible learned tensors out of Anima's integer-only T5 ID conversion."""
    sanitized_pairs = token_weight_pairs.copy()
    sanitized_pairs["t5xxl"] = _integer_only_token_batches(token_weight_pairs["t5xxl"])
    return _originals["anima_encode_token_weights"](model, sanitized_pairs)


def _baseline_class_names() -> dict:
    if not BASELINE_FORCE_LOAD_CLASS_NAMES:
        from hordelib.pipeline.families.image_gen.baselines import IMAGE_BASELINE_PROFILES

        BASELINE_FORCE_LOAD_CLASS_NAMES.update(
            {
                profile.baseline: profile.force_load_skip_classes
                for profile in IMAGE_BASELINE_PROFILES.values()
                if profile.force_load_skip_classes
            },
        )
    return BASELINE_FORCE_LOAD_CLASS_NAMES


def resolve_force_load_skip_entries(entries: list) -> list[str]:
    """Translate a mixed list of baseline enum members and raw strings to comfy class names.

    Raw strings pass through unchanged (back-compat: a comfy class name or a legacy lowercase
    fragment); baselines are mapped to their comfy ``model_base`` class names. Baselines with
    no known comfy class are skipped with a warning.
    """
    names: list[str] = []
    mapping = _baseline_class_names()
    for entry in entries:
        if isinstance(entry, str) and entry not in mapping:
            if entry not in names:
                names.append(entry)
            continue
        class_names = mapping.get(entry)
        if class_names is None:
            logger.warning("No comfy class known for baseline; ignoring: baseline={}", entry)
            continue
        for class_name in class_names:
            if class_name not in names:
                names.append(class_name)
    return names


def assert_force_load_class_names_exist() -> None:
    """Fail fast when a comfy class name hordelib hard-codes has drifted from ComfyUI.

    The force-load skip policy names the ``comfy.model_base`` classes hordelib refuses to
    force-load. Because ComfyUI has no notion of horde baselines this list can't be derived and
    must be hand-maintained, so it can silently rot when ComfyUI renames/removes a class — and a
    silent miss is dangerous (the model gets force-loaded and OOM/segfaults). This is the tripwire:
    it raises a clear, actionable error if any referenced name is missing, and also verifies the
    two declarations (:data:`FORCE_LOAD_SKIP_CLASS_NAMES` and :data:`BASELINE_FORCE_LOAD_CLASS_NAMES`)
    agree with each other. Called once when the load_models_gpu hijack is installed.
    """
    import comfy.model_base

    baseline_names = {name for class_names in _baseline_class_names().values() for name in class_names}

    # Internal consistency: the baseline map and the flat default must reference the same classes,
    # so neither can be updated without the other.
    only_in_baseline = baseline_names - set(FORCE_LOAD_SKIP_CLASS_NAMES)
    only_in_flat = set(FORCE_LOAD_SKIP_CLASS_NAMES) - baseline_names
    if only_in_baseline or only_in_flat:
        raise RuntimeError(
            "hordelib force-load class-name declarations disagree: "
            f"only in the BaselineProfile table={sorted(only_in_baseline)}, "
            f"only in FORCE_LOAD_SKIP_CLASS_NAMES={sorted(only_in_flat)}. "
            "Keep hordelib/pipeline/families/image_gen/baselines.py and "
            "FORCE_LOAD_SKIP_CLASS_NAMES in hordelib/execution/comfy_patches.py in sync.",
        )

    referenced = set(FORCE_LOAD_SKIP_CLASS_NAMES) | baseline_names
    missing = sorted(name for name in referenced if not isinstance(getattr(comfy.model_base, name, None), type))
    if missing:
        available = sorted(
            name for name in dir(comfy.model_base) if isinstance(getattr(comfy.model_base, name, None), type)
        )
        raise RuntimeError(
            f"hordelib's force-load skip list references comfy.model_base classes that no longer exist: {missing}. "
            "ComfyUI's model classes have changed; update FORCE_LOAD_SKIP_CLASS_NAMES / "
            f"BASELINE_FORCE_LOAD_CLASS_NAMES in hordelib/execution/comfy_patches.py. "
            f"Available comfy.model_base classes: {available}",
        )


def capture_and_patch(name: str, module: typing.Any, attr: str, hijack: Callable) -> None:
    """Capture the original ``module.attr`` under ``name`` and install the hijack."""
    _originals[name] = getattr(module, attr)
    setattr(module, attr, hijack)
    logger.debug("Applied ComfyUI monkeypatch: name={}, target={}.{}", name, module, attr)


def register_execution_module(execution_module: typing.Any) -> None:
    """Record ComfyUI's execution module so the registry can address IsChangedCache."""
    global _comfy_execution_module
    _comfy_execution_module = execution_module


class _AssetManagerState(typing.Protocol):
    """Describes the asset-manager state needed by the disabled-assets bypass."""

    @property
    def enabled(self) -> bool:
        """Return whether ComfyUI asset registration is active."""
        ...


def _register_executed_outputs_without_disabled_asset_copy(
    output_ui: dict[str, typing.Any],
    job_id: str,
    asset_manager: _AssetManagerState,
    asset_previews: dict[str, dict] | None = None,
) -> dict[str, typing.Any]:
    """Return fileless output unchanged when hordelib has explicitly disabled assets."""
    if not asset_manager.enabled:
        return output_ui
    return _originals["register_executed_outputs"](output_ui, job_id, asset_manager, asset_previews)


def _register_cached_outputs_without_disabled_asset_copy(
    ui_wrapper: dict[str, typing.Any] | None,
    job_id: str,
    asset_manager: _AssetManagerState,
) -> dict[str, typing.Any] | None:
    """Isolate replay metadata without copying artifact payloads when assets are disabled."""
    if not asset_manager.enabled:
        # emit_cached_output replaces this wrapper's meta for the current node.
        return None if ui_wrapper is None else ui_wrapper.copy()
    return _originals["register_cached_outputs"](ui_wrapper, job_id, asset_manager)


async def _get_output_data_releasing_cast_buffers(
    prompt_id: str,
    unique_id: str,
    obj: typing.Any,
    input_data_all: dict[str, typing.Any],
    execution_block_cb: Callable | None = None,
    pre_execute_cb: Callable | None = None,
    v3_data: dict[str, typing.Any] | None = None,
) -> typing.Any:
    """Run one node through ComfyUI's ``get_output_data``, then release the stream cast buffers when aimdo is off.

    ComfyUI's per-node loop (``execution.execute``) calls ``reset_cast_buffers`` after each node only when aimdo
    is enabled, and hordelib's embedding does not initialise aimdo. Without this reset, the staging buffer a
    streamed (partially loaded) component allocates stays on the device for the life of the process, about 1 GB
    for an offloaded multi-GB text encoder, and the sampling and decode that follow have that much less room.
    With aimdo enabled the loop resets the buffers itself, so this wrapper does not reset them a second time.

    A node that streamed weights is recorded on the free-VRAM clamp as one of this process's own spans (see
    :func:`_record_streamed_node_span`), so a host figure measured while its buffers were on the device is not
    used to rebase the clamp. It also logs one :data:`STREAMED_NODE_HIGH_WATER_TEXT` line.
    """
    import comfy.memory_management
    import comfy.model_management

    started_at = _monotonic()
    reserved_at_start = _allocator_reserved_bytes()
    free_view_at_start = _clamp_free_view_bytes(reserved_at_start)
    try:
        return await _originals["get_output_data"](
            prompt_id,
            unique_id,
            obj,
            input_data_all,
            execution_block_cb=execution_block_cb,
            pre_execute_cb=pre_execute_cb,
            v3_data=v3_data,
        )
    finally:
        # The reset synchronises the device and empties the allocator cache, so it is skipped after a node that
        # did not stream any weights (every component resident). Otherwise every node of every job would pay
        # that cost.
        if not comfy.memory_management.aimdo_enabled and comfy.model_management.STREAM_CAST_BUFFERS:
            reserved_before_release = _allocator_reserved_bytes()
            comfy.model_management.reset_cast_buffers()
            _record_streamed_node_span(started_at)
            _log_streamed_node_high_water(
                unique_id,
                obj,
                reserved_at_start=reserved_at_start,
                reserved_before_release=reserved_before_release,
                free_view_at_start=free_view_at_start,
            )


STREAMED_NODE_HIGH_WATER_TEXT: str = "Streamed node allocator high-water"
"""Stable prefix of the line logged after each node that streamed weights through cast buffers."""


def _allocator_reserved_bytes() -> int | None:
    """Return the allocator's reservation on the clamp's device, or the default device, or None when unreadable.

    The figure is the allocator's counter, so reading it does not cost a device query.
    """
    clamp = _active_free_view_clamp
    try:
        if clamp is not None:
            return int(torch.cuda.memory_reserved(clamp.device))
        return int(torch.cuda.memory_reserved())
    except Exception:
        return None


def _clamp_free_view_bytes(reserved: int | None) -> int | None:
    """Return the active clamp's ceiling on the free figure at the given reservation, or None without a clamp.

    This is the ceiling applied by :func:`free_memory_view_clamped`, less the reclaimable pool, which is part of
    the reservation and only grows the figure. It does not read a device figure, so ComfyUI's reading is not
    compared.
    """
    clamp = _active_free_view_clamp
    if clamp is None or reserved is None:
        return None
    return max(0, clamp.truth_bytes - (reserved - clamp.reserved_baseline))


def _log_streamed_node_high_water(
    unique_id: str,
    obj: typing.Any,
    *,
    reserved_at_start: int | None,
    reserved_before_release: int | None,
    free_view_at_start: int | None,
) -> None:
    """Log the allocator growth of a node that streamed weights, read just before its cast buffers are released.

    The cast buffers stay reserved until the release, and freed activations stay in the allocator's cache, so the
    reservation then is the node's high-water unless the node emptied the cache itself (ComfyUI does when it
    replaces a cast buffer of more than 50 MB). The growth is a lower bound in that case. The allocator's peak
    counter is not used, because the process's VRAM report resets it on the report's interval.
    """

    def _mb(value: int | None) -> str:
        return "unknown" if value is None else f"{value / 2**20:.0f}"

    growth = (
        None
        if reserved_at_start is None or reserved_before_release is None
        else reserved_before_release - reserved_at_start
    )
    logger.info(
        STREAMED_NODE_HIGH_WATER_TEXT + ": node={} class={} growth_mb={} reserved_start_mb={}"
        " reserved_before_release_mb={} free_view_at_start_mb={}",
        unique_id,
        type(obj).__name__,
        _mb(growth),
        _mb(reserved_at_start),
        _mb(reserved_before_release),
        _mb(free_view_at_start),
    )


def _resolve_skip_classes_and_fragments() -> tuple[tuple[type, ...], list[str]]:
    """Resolve ``models_not_to_force_load`` entries into comfy classes + legacy fragments.

    Entries naming a real ``comfy.model_base`` class are matched by identity; any that do not
    resolve are kept as lowercase substring fragments for backwards compatibility with older
    raw-string configs.
    """
    import comfy.model_base

    classes: list[type] = []
    fragments: list[str] = []
    for entry in models_not_to_force_load:
        candidate = getattr(comfy.model_base, entry, None) if isinstance(entry, str) else None
        if isinstance(candidate, type):
            classes.append(candidate)
        elif isinstance(entry, str):
            fragments.append(entry.lower())
    return tuple(classes), fragments


def _do_not_force_load_model_in_patcher(model_patcher) -> bool:
    import comfy.model_base

    # Only the big diffusion (BaseModel) models are ever skipped; VAEs/CLIP/controlnets must
    # always be force-loaded. Matching is by class identity so e.g. the cascade stage-C coder
    # (comfy.ldm.cascade.stage_c_coder, not a StableCascade BaseModel) can't be mistaken for the
    # cascade diffusion model and left partially on CPU (which crashes encode on a device mismatch).
    model = model_patcher.model
    if not isinstance(model, comfy.model_base.BaseModel):
        return False

    skip_classes, legacy_fragments = _resolve_skip_classes_and_fragments()
    if skip_classes and isinstance(model, skip_classes):
        return True
    if legacy_fragments:
        class_name_lower = type(model).__name__.lower()
        if any(fragment in class_name_lower for fragment in legacy_fragments):
            return True
    return False


def _bytes_still_to_load(model_patcher) -> int:
    """Return the weight bytes a load of *model_patcher* would still move onto the device.

    ComfyUI charges a resident model only its offloaded part (``LoadedModel.model_memory_required``).
    Charging the full size instead makes a fully loaded text encoder look too large for the room
    beside itself on its next encode.
    """
    model_size = model_patcher.model_size()
    if not hasattr(model_patcher, "loaded_size"):
        return model_size
    return max(0, model_size - model_patcher.loaded_size())


def _force_full_load_would_overflow_vram(models) -> bool:
    """Return True when force-fully loading *models* would not fit in currently-free VRAM.

    ComfyUI's ``force_full_load`` path crashes (segfault) when asked to load weights larger than
    the free VRAM instead of erroring or offloading, so we preempt that here. Only the bytes not
    already on the device are charged. Fails open (returns False) when the device isn't CUDA or
    sizes can't be determined, preserving the force-load default.

    Inside a hooked sample whose grant carried the host's activation reserve
    (:func:`hordelib.execution.sampling_lease.held_sampling_reserve_mb`), the reserve is charged beside the
    bytes. A forced full load would fill the room the host priced for the activations, and the partial load
    sizes itself to leave it.
    """
    from hordelib.execution.sampling_lease import held_sampling_reserve_mb

    try:
        import comfy.model_management as model_management

        device = model_management.get_torch_device()
        if getattr(device, "type", None) != "cuda":
            return False
        free_memory = model_management.get_free_memory(device)
        required = sum(_bytes_still_to_load(model_patcher) for model_patcher in models)
    except Exception as exc:
        logger.debug("Could not estimate force-load VRAM fit; proceeding to force load: error={}", exc)
        return False

    sampling_reserve_mb = held_sampling_reserve_mb()
    reserve_bytes = int(sampling_reserve_mb * 1024 * 1024) if sampling_reserve_mb is not None else 0
    overflow = required + reserve_bytes > free_memory * FORCE_LOAD_VRAM_SAFETY_FRACTION
    if overflow:
        logger.info(
            "Skipping force-full-load; model would not fit in free VRAM: required_mb={:.0f}, reserve_mb={:.0f},"
            " free_mb={:.0f}",
            required / 2**20,
            reserve_bytes / 2**20,
            free_memory / 2**20,
        )
    else:
        # Log the free memory used in the fit check. When the allocator reports only this process's usage,
        # free memory is the only device-wide input to the check.
        logger.debug(
            "Force-full-load fits the free view: required_mb={:.0f}, reserve_mb={:.0f}, free_mb={:.0f}",
            required / 2**20,
            reserve_bytes / 2**20,
            free_memory / 2**20,
        )
    return overflow


SMALL_MODEL_WORKING_CLAMP_MAX_BYTES: int = 1024**3
"""Weight-size ceiling under which a load's caller-supplied working estimate is clamped.

Support models (VAEs are the significant case) weigh a few hundred MB but their callers pass a
worst-case *working-memory* estimate as ``memory_required`` (a 1-megapixel decode estimates
several GB). ComfyUI frees that estimate up front, evicting a co-resident diffusion model (a
multi-second PCIe round-trip both ways) to host a tiny model whose actual work would usually fit
in the free VRAM already available; for decodes, ComfyUI degrades to tiled decoding on a true OOM
anyway. Diffusion models themselves are never clamped (their estimate covers sampling, which has
no such fallback), and the 1 GiB ceiling keeps every image VAE inside while excluding text
encoders large enough to declare their own memory-estimation functions, whose encode path has no
OOM fallback either. A text encoder's load beside the job's diffusion model is capped instead
(:func:`_plan_text_encoder_eviction_cap`), and the cap keeps room for the encode's working memory.
"""


def _small_support_models_only(models) -> bool:
    """Whether *models* are all non-diffusion (support) models small enough to clamp.

    Any ``comfy.model_base.BaseModel`` (a diffusion model) disqualifies the load, as does any
    failure to size the models (fail closed: no clamp, preserving ComfyUI's own behavior).
    """
    import comfy.model_base

    try:
        total_size = 0
        for model_patcher in models:
            if isinstance(getattr(model_patcher, "model", None), comfy.model_base.BaseModel):
                return False
            total_size += model_patcher.model_size()
    except Exception as exc:
        logger.debug("Could not size models for working-estimate clamp; not clamping: error={}", exc)
        return False
    return 0 < total_size <= SMALL_MODEL_WORKING_CLAMP_MAX_BYTES


@contextlib.contextmanager
def _free_memory_capped(cap_bytes: int, *, kept_models: Sequence[typing.Any] = ()) -> typing.Iterator[list[float]]:
    """Temporarily cap ComfyUI's ``free_memory`` target on the way into one load.

    ``load_models_gpu`` frees ``weights * 1.1 + max(minimum_inference_memory(), memory_required +
    extra_reserved)`` before loading; the inference-reserve floor cannot be lowered through the call's
    arguments, so a small support-model load on a card whose free VRAM sits under that floor still
    evicts a resident diffusion model. Within this scope, ``free_memory`` requests are capped at
    ``cap_bytes``, so the load can only reclaim that much. The swap replaces the module function, which
    ``load_models_gpu`` looks up at each call, so it covers the second ``free_memory`` call that runs when
    free memory is still under the load's minimum. ComfyUI executes one graph at a time per process, so
    the scoped swap cannot race another load.

    Args:
        cap_bytes: The largest free target passed to any ``free_memory`` call in the scope.
        kept_models: ComfyUI ``LoadedModel`` entries added to each call's ``keep_loaded``. ``free_memory``
            visits residents in an order set by their offloaded size and reference count, so a cap alone
            does not decide which resident gives up the room.

    Yields:
        The targets ComfyUI requested inside the scope, before the cap, in call order.
    """
    import comfy.model_management as model_management

    original_free_memory = model_management.free_memory
    requested_targets: list[float] = []

    def capped_free_memory(memory_required, device, *args, **kwargs):
        requested_targets.append(memory_required)
        if kept_models:
            if args:
                args = ([*args[0], *kept_models], *args[1:])
            else:
                kwargs["keep_loaded"] = [*kwargs.get("keep_loaded", ()), *kept_models]
        return original_free_memory(min(memory_required, cap_bytes), device, *args, **kwargs)

    model_management.free_memory = capped_free_memory
    try:
        yield requested_targets
    finally:
        model_management.free_memory = original_free_memory


@dataclasses.dataclass(frozen=True)
class _ReservationCheckpoint:
    """The allocator's reservation right after one event of this process that changed it."""

    at: float
    """``time.monotonic()`` when the checkpoint was taken, the clock the host stamps its measurements with."""
    reserved: int
    """``torch.cuda.memory_reserved`` at that moment, in bytes."""


@dataclasses.dataclass
class _OwnLoadSpan:
    """The span of one of this process's own loads, or of a node that streamed weights through cast buffers."""

    started_at: float
    """``time.monotonic()`` of the checkpoint taken before the load, or when the streamed node started."""
    ended_at: float | None = None
    """``time.monotonic()`` when the load returned or the node's cast buffers were released, or None in flight."""


@dataclasses.dataclass
class _FreeViewClamp:
    """The figures one active free-VRAM clamp computes its ceiling from."""

    device: typing.Any
    """The torch device the clamp was entered for."""
    truth_bytes: int
    """The host's device-level free figure, in bytes."""
    reserved_baseline: int
    """The allocator's reservation when the figure was taken.

    Growth past it comes off the figure, and a release below it is added to the figure."""
    checkpoints: list[_ReservationCheckpoint] = dataclasses.field(default_factory=list)
    """The reservation before and after each of this process's own loads and after its releases, oldest first.

    A host figure measured between two of them was taken while the allocator held the earlier one's
    reservation, which is what :func:`rebase_free_memory_view_clamp` needs for its baseline."""
    own_loads: list[_OwnLoadSpan] = dataclasses.field(default_factory=list)
    """The spans of this process's own loads and streamed nodes, oldest first.

    A host figure measured inside one of them has no checkpoint to count from, so the rebase ignores it."""
    own_releases: list[_OwnLoadSpan] = dataclasses.field(default_factory=list)
    """The spans of this process's own releases, oldest first.

    A host reading during a release may already include the freed memory. The rebase uses the lowest
    reservation in the span so it does not add that memory again."""


_active_free_view_clamp: _FreeViewClamp | None = None
"""The clamp :func:`free_memory_view_clamped` has in force, for :func:`rebase_free_memory_view_clamp`."""

_monotonic: Callable[[], float] = time.monotonic
"""The clock the reservation checkpoints are stamped with; a seam for the tests."""


def record_reservation_checkpoint() -> bool:
    """Note the allocator's reservation now on the active clamp, around a load or after a release of this process.

    Returns whether a clamp was active and the allocator readable; without either nothing is recorded.
    """
    clamp = _active_free_view_clamp
    if clamp is None:
        return False
    try:
        reserved = torch.cuda.memory_reserved(clamp.device)
    except Exception as exc:
        logger.debug("Could not read the allocator for a reservation checkpoint; skipping it: error={}", exc)
        return False
    clamp.checkpoints.append(_ReservationCheckpoint(at=_monotonic(), reserved=reserved))
    return True


@contextlib.contextmanager
def _own_load_span() -> typing.Iterator[None]:
    """Bracket one of this process's own loads with reservation checkpoints and record its span on the clamp.

    The checkpoint before the load dates a host figure measured just before it, and the one after dates a
    figure measured once it is done. The span between them is what :func:`rebase_free_memory_view_clamp`
    refuses a figure from. With no active clamp only the checkpoint attempts run, and they record nothing.
    """
    clamp = _active_free_view_clamp
    span: _OwnLoadSpan | None = None
    if clamp is not None and record_reservation_checkpoint():
        span = _OwnLoadSpan(started_at=clamp.checkpoints[-1].at)
        clamp.own_loads.append(span)
    try:
        yield
    finally:
        record_reservation_checkpoint()
        if span is not None:
            span.ended_at = _monotonic()


@contextlib.contextmanager
def own_release_span() -> typing.Iterator[None]:
    """Record a release span on the active clamp with reservation checkpoints before and after the release.

    For a host reading before the release, the rebase adds the freed memory. A reading after the release
    already includes it. For a reading between the checkpoints, :func:`_reservation_baseline_at` uses the
    lower reservation because the reading may already include the freed memory.

    The context manager closes the span even on error because the release may already have freed memory.
    Without an active clamp, the final checkpoint call still runs but does not record a checkpoint.
    """
    clamp = _active_free_view_clamp
    span: _OwnLoadSpan | None = None
    if clamp is not None and record_reservation_checkpoint():
        span = _OwnLoadSpan(started_at=clamp.checkpoints[-1].at)
        clamp.own_releases.append(span)
    try:
        yield
    finally:
        record_reservation_checkpoint()
        if span is not None:
            span.ended_at = _monotonic()


def _record_streamed_node_span(started_at: float) -> None:
    """Record a node that streamed weights as an own span on the active clamp, once its cast buffers are released.

    A streamed component (a text encoder beside a kept diffusion model, or a partially loaded diffusion model)
    grows the allocator by its cast buffers during the node, and the buffer release at the end returns that
    memory to the driver. Checkpoints do not date the growth. A host figure measured during the node counts the
    buffers as used, and a rebase on it keeps them charged after they are freed. The sample-time load then sizes
    itself short by the buffers. The span makes the rebase ignore such a figure, as it ignores one measured
    inside a load. The checkpoint after the release dates a figure measured once the node is done. Without an
    active clamp the span is not recorded.
    """
    clamp = _active_free_view_clamp
    if clamp is None:
        return
    span = _OwnLoadSpan(started_at=started_at)
    clamp.own_loads.append(span)
    record_reservation_checkpoint()
    span.ended_at = _monotonic()


def _measured_during_own_load(clamp: _FreeViewClamp, measured_at: float) -> bool:
    """Whether a host figure measured at ``measured_at`` may have been read while one of this process's loads ran.

    A figure within the clock's resolution of a span's edge could be on either side of it, and is counted as
    inside, since keeping the previous clamp is correct whichever side it was.
    """
    resolution = time.get_clock_info("monotonic").resolution
    for span in clamp.own_loads:
        if measured_at < span.started_at - resolution:
            continue
        if span.ended_at is None or measured_at <= span.ended_at + resolution:
            return True
    return False


def rebase_would_ignore_figure(measured_at: float) -> bool:
    """Whether :func:`rebase_free_memory_view_clamp` would ignore a host figure measured at ``measured_at``.

    True for a figure measured inside one of this process's own loads or streamed nodes while a clamp is
    active. The clamp in force would then stay, and it can be much older than the figure. False without an
    active clamp.
    """
    clamp = _active_free_view_clamp
    return clamp is not None and _measured_during_own_load(clamp, measured_at)


def _reservation_baseline_at(clamp: _FreeViewClamp, measured_at: float, reserved_now: int) -> int:
    """Return the baseline for allocator growth since the host reading at ``measured_at``.

    The clamp uses the reservation at the latest checkpoint at or before the measurement. If the measurement
    predates all checkpoints, the clamp uses the first one. A measurement within the clock's resolution of a
    checkpoint could fall on either side of it. The clamp uses the lower reservation to set a lower ceiling,
    so it charges a load in progress at measurement time and does not credit a release in progress.
    If the timestamp falls within a release span (:func:`own_release_span`), the clamp also compares the
    lowest reservation in the span with the other candidate baselines. The host records the timestamp after
    reading free memory, so the read can occur before or after the allocator frees the memory. Without
    checkpoints, the clamp uses the current reservation.
    """
    if not clamp.checkpoints:
        return reserved_now
    resolution = time.get_clock_info("monotonic").resolution
    in_release: list[int] = []
    for span in clamp.own_releases:
        if measured_at < span.started_at - resolution:
            continue
        if span.ended_at is not None and measured_at > span.ended_at + resolution:
            continue
        in_release.extend(
            checkpoint.reserved
            for checkpoint in clamp.checkpoints
            if checkpoint.at >= span.started_at and (span.ended_at is None or checkpoint.at <= span.ended_at)
        )
        if span.ended_at is None:
            in_release.append(reserved_now)
    before = [checkpoint for checkpoint in clamp.checkpoints if checkpoint.at < measured_at - resolution]
    near = [checkpoint for checkpoint in clamp.checkpoints if abs(checkpoint.at - measured_at) <= resolution]
    after = [checkpoint for checkpoint in clamp.checkpoints if checkpoint.at > measured_at + resolution]
    candidates = [checkpoint.reserved for checkpoint in near]
    if before:
        candidates.append(before[-1].reserved)
    elif not near and after:
        candidates.append(after[0].reserved)
    return min([*candidates, *in_release])


@contextlib.contextmanager
def free_memory_view_clamped(device_free_truth_mb: float | None) -> typing.Iterator[None]:
    """Clamp ComfyUI's view of free VRAM to a host-measured device figure for the duration of a run.

    ComfyUI frees by shortfall against ``get_free_memory``, which reads the CUDA driver's
    process-local view. Under WDDM that view counts memory held by sibling processes as free, so the
    shortfall comes out too small and a load overcommits the card. A host that measures free VRAM at
    the device level can pass that figure in; within this scope the reported free total is the lower
    of ComfyUI's own answer and a ceiling of what this process can obtain without evicting anything:
    the supplied figure less the process's allocator growth since the scope was entered (a release
    counts as negative growth), plus the memory free inside torch's own reserved pool. Both
    process-local terms are honest even under WDDM, and sibling growth is bounded by whatever
    admission control the host applied when it dispatched the run.

    The reclaimable term has to be added back because ComfyUI's own total is defined the same way
    (device free plus ``reserved - active``): the allocator can hand out its cached blocks without
    unloading a model, and after sampling that cache is often gigabytes. A ceiling that ignored it
    would invent a shortfall at the decode-time VAE load and evict the resident diffusion model
    mid-job.

    Only the free *total* is clamped. The ``torch_free_too`` companion value is returned as ComfyUI
    reported it; ComfyUI compares it against the total to decide whether to release cached blocks,
    and a lower total only makes that release more likely.

    With no figure supplied, or on a non-CUDA device, nothing is interposed. Within the scope,
    :func:`rebase_free_memory_view_clamp` replaces the figure and restarts the growth count.

    Args:
        device_free_truth_mb: Host-measured device-level free VRAM in MB, or None to leave
            ComfyUI's own reading in place.

    Yields:
        None: For the duration of the clamped scope.
    """
    global _active_free_view_clamp

    if device_free_truth_mb is None:
        yield
        return

    import comfy.model_management as model_management

    try:
        device = model_management.get_torch_device()
        if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
            yield
            return
        reserved_baseline = torch.cuda.memory_reserved(device)
    except Exception as exc:
        logger.debug("Could not establish a free-VRAM clamp baseline; leaving comfy's view alone: error={}", exc)
        yield
        return

    clamp = _FreeViewClamp(
        device=device,
        truth_bytes=int(device_free_truth_mb * 1024 * 1024),
        reserved_baseline=reserved_baseline,
        checkpoints=[_ReservationCheckpoint(at=_monotonic(), reserved=reserved_baseline)],
    )
    original_get_free_memory = model_management.get_free_memory

    def clamped_get_free_memory(dev: typing.Any = None, torch_free_too: bool = False) -> typing.Any:
        # Always read the pair: the reclaimable figure is part of the ceiling, and the total is the
        # same value in both of ComfyUI's return forms.
        mem_free_total, mem_free_torch = original_get_free_memory(dev, True)
        resolved = dev if dev is not None else device
        if getattr(resolved, "type", None) != "cuda":
            return (mem_free_total, mem_free_torch) if torch_free_too else mem_free_total
        try:
            # Signed: memory released to the driver since the baseline is free on the card but absent
            # from the host's figure, so it raises the ceiling. ComfyUI's own total still caps it below.
            own_growth = torch.cuda.memory_reserved(resolved) - clamp.reserved_baseline
        except Exception:
            # Fail open: an unreadable allocator figure must not make the clamp itself the fault.
            return (mem_free_total, mem_free_torch) if torch_free_too else mem_free_total
        ceiling = max(0, clamp.truth_bytes - own_growth) + mem_free_torch
        clamped_total = min(mem_free_total, ceiling)
        return (clamped_total, mem_free_torch) if torch_free_too else clamped_total

    logger.debug(
        "Clamping comfy's free-VRAM view to the host's device measurement: truth_mb={:.0f}",
        device_free_truth_mb,
    )
    enclosing_clamp = _active_free_view_clamp
    _active_free_view_clamp = clamp
    model_management.get_free_memory = clamped_get_free_memory
    try:
        yield
    finally:
        model_management.get_free_memory = original_get_free_memory
        _active_free_view_clamp = enclosing_clamp


def rebase_free_memory_view_clamp(device_free_truth_mb: float, *, measured_at: float | None = None) -> bool:
    """Rebase the active free-VRAM clamp on a new host figure, counting growth from the figure's measurement.

    A host that grants a run's sampling window after the run began has a fresher device measurement
    than the one the clamp was entered with: memory a sibling released in between is free on the card
    but absent from the old figure. Rebasing replaces the figure and the growth baseline. Growth after
    the baseline comes off the figure, and a release below it is added back.

    The baseline is the allocator's reservation when the host measured, read from the reservation
    checkpoints this process took after its own loads and releases (:func:`record_reservation_checkpoint`).
    A grant written before the job's text encoder was released, and consumed after, then credits the
    release: the figure counted the encoder as used and the card has that room now. Without a measurement
    time the baseline is the reservation at the rebase, and whatever this process released between the
    measurement and the rebase is in neither term.

    A figure measured inside one of this process's own loads is ignored, and the clamp in force stays as it
    is. A host reading taken mid-upload already excludes the part of the load that had landed, while the
    baseline lookup can only find the checkpoint before the load and would subtract that part again, so a
    load judged on the rebased view would find the card short by what it had just uploaded and unload it. A
    figure measured after the load ends is used as before, so a sibling's release after the load is still
    credited. A figure measured inside a node that streamed weights is ignored the same way. Such a figure counts
    the node's cast buffers as used, and they are released before the rebase (see :func:`_record_streamed_node_span`).

    Args:
        device_free_truth_mb: Host-measured device-level free VRAM in MB at the grant.
        measured_at: ``time.monotonic()`` on the host when that figure was read, or None when unknown.

    Returns:
        Whether a clamp was active and rebased. Without an active clamp, or for a figure measured inside one of
        this process's own loads or streamed nodes, the clamp does not change.
    """
    clamp = _active_free_view_clamp
    if clamp is None:
        return False
    if measured_at is not None and _measured_during_own_load(clamp, measured_at):
        logger.debug(
            "Kept comfy's free-VRAM clamp: the host's figure was measured during one of this process's own loads or"
            " streamed nodes:"
            " truth_mb={:.0f} measured_at={:.3f}",
            device_free_truth_mb,
            measured_at,
        )
        return False
    try:
        reserved_now = torch.cuda.memory_reserved(clamp.device)
    except Exception as exc:
        logger.debug("Could not read the allocator to rebase the free-VRAM clamp; keeping it: error={}", exc)
        return False
    reserved_baseline = (
        reserved_now if measured_at is None else _reservation_baseline_at(clamp, measured_at, reserved_now)
    )
    clamp.truth_bytes = int(device_free_truth_mb * 1024 * 1024)
    clamp.reserved_baseline = reserved_baseline
    now = _monotonic()
    latest_checkpoint_at = clamp.checkpoints[-1].at if clamp.checkpoints else None
    logger.debug(
        "Rebased comfy's free-VRAM clamp on the host's grant-time measurement: truth_mb={:.0f}"
        " baseline_mb={:.0f} reserved_now_mb={:.0f} measured_at_known={}"
        " measured_age_s={} latest_checkpoint_age_s={}",
        device_free_truth_mb,
        reserved_baseline / 2**20,
        reserved_now / 2**20,
        measured_at is not None,
        "unknown" if measured_at is None else f"{now - measured_at:.3f}",
        "none" if latest_checkpoint_at is None else f"{now - latest_checkpoint_at:.3f}",
    )
    return True


_partial_load_patchers: set[int] = set()
"""Ids of the ModelPatchers ComfyUI is currently partial-loading because their weights do not fit free VRAM.

Set for the duration of one ``load_models_gpu`` call by :func:`_partial_load_allowed`, and read by
:func:`_model_patcher_load_hijack` so it does not force a full load of a model the outer hijack already
decided cannot fit. Keyed by id because a patcher is not hashable."""


@contextlib.contextmanager
def _partial_load_allowed(models) -> typing.Iterator[None]:
    """Let ComfyUI's own partial (low-VRAM) load stand for ``models`` inside the scope."""
    ids = {id(model_patcher) for model_patcher in models}
    _partial_load_patchers.update(ids)
    try:
        yield
    finally:
        _partial_load_patchers.difference_update(ids)


SAMPLING_BESIDE_RESIDENT_MODELS_TEXT: str = "Sampling beside resident models"
"""Stable prefix of the line logged when a load that skipped the force-full load proceeds beside resident models."""


class ForceLoadSkipReason(StrEnum):
    """Why a load skipped the force-full load; the value is the ``reason=`` token of the resident-models line."""

    CLASS_LIST = "class_list"
    """A model in the load is on the :data:`models_not_to_force_load` list."""
    OVERFLOW = "overflow"
    """The bytes still to load would not fit in free VRAM."""


def _log_sampling_beside_resident_models(models, reason: ForceLoadSkipReason) -> None:
    """Log once when a skipped force-full load proceeds while other models hold weights on the device.

    Reads ComfyUI's ``current_loaded_models`` before the load, so the line records the residents at the
    decision point. hordelib does not force the load. ComfyUI's ``free_memory`` still unloads residents to reach
    its request, unless :func:`_text_encoder_eviction_bounded` caps it, and ComfyUI logs that unload separately.
    Models being loaded (and their clones, which ComfyUI detaches during the load) are not counted as residents.
    """
    try:
        import comfy.model_management as model_management

        device = model_management.get_torch_device()
        resident_names: list[str] = []
        resident_bytes = 0
        for loaded_model in model_management.current_loaded_models:
            if loaded_model.device != device:
                continue
            resident_patcher = loaded_model.model
            if any(
                resident_patcher is model_patcher or resident_patcher.is_clone(model_patcher)
                for model_patcher in models
            ):
                continue
            loaded_bytes = loaded_model.model_loaded_memory()
            if loaded_bytes <= 0:
                continue
            resident_names.append(type(resident_patcher.model).__name__)
            resident_bytes += loaded_bytes
        if not resident_names:
            return
        loading_names = [type(model_patcher.model).__name__ for model_patcher in models]
        loading_bytes = sum(_bytes_still_to_load(model_patcher) for model_patcher in models)
        free_bytes = model_management.get_free_memory(device)
    except Exception as exc:
        logger.debug("Could not read the resident models beside a skipped force-full load: error={}", exc)
        return

    logger.info(
        SAMPLING_BESIDE_RESIDENT_MODELS_TEXT
        + ": reason={} {} loading {:.0f} MB with {:.0f} MB of other models resident ({}), free {:.0f} MB;"
        " load not forced, ComfyUI may still unload residents for room",
        reason,
        ", ".join(loading_names),
        loading_bytes / 2**20,
        resident_bytes / 2**20,
        ", ".join(resident_names),
        free_bytes / 2**20,
    )


TEXT_ENCODER_EVICTION_CAPPED_TEXT: str = "Text encoder load capped beside the job's diffusion model"
"""Stable prefix of the line logged after each text-encoder load whose ``free_memory`` requests were capped."""


class TextEncoderEvictionCapMode(StrEnum):
    """How a capped text-encoder load treats the job's resident diffusion model. The value is the ``mode=`` token."""

    KEEP_DIFFUSION = "keep_diffusion"
    """The diffusion model is kept whole. ComfyUI places what fits in the room left and streams the rest."""
    SHORTFALL = "shortfall"
    """The room left is under the encode's floor. The load frees at most the encoder bytes plus the floor."""


@dataclasses.dataclass(frozen=True)
class _TextEncoderEvictionCap:
    """Represents the cap for one text-encoder load and the figures used to derive it."""

    mode: TextEncoderEvictionCapMode
    cap_bytes: int
    """The largest target passed to ComfyUI's ``free_memory`` during the load."""
    kept_models: tuple[typing.Any, ...]
    """The ``LoadedModel`` entries of the job's diffusion model that ``free_memory`` must not unload."""
    protected_names: tuple[str, ...]
    """The class names of the job's resident diffusion models, for the log line."""
    free_bytes: int
    """Free VRAM before the load."""
    room_bytes: int
    """Free VRAM once every resident other than the job's diffusion model is unloaded."""
    floor_bytes: int
    """The working memory the encode needs beside its weights."""


def _running_prompt_graph() -> typing.Any:
    """Return the ``DynamicPrompt`` of the prompt now executing in this process, or None outside a prompt run."""
    progress = importlib.import_module("comfy_execution.progress")
    executing = importlib.import_module("comfy_execution.utils").get_executing_context()
    registry = progress.get_progress_state()
    if executing is None or registry.prompt_id != executing.prompt_id:
        return None
    return registry.dynprompt


def _job_diffusion_model_patchers() -> list[typing.Any]:
    """Return the diffusion model patchers served from the cache to the running prompt's model loaders.

    Each ``HordeCheckpointLoader`` of the prompt that outputs a model names it by its inputs. The component cache
    entry under that name holds the patcher returned by the loader when it runs. For a split-files graph the
    loader runs after the text encode. A resident model that is not one of these, or a clone of one, belongs to
    another job. Outside a prompt run, or when the cache does not have an entry for the prompt's model, the list is
    empty.
    """
    dynprompt = _running_prompt_graph()
    if dynprompt is None:
        return []
    from hordelib.execution.component_cache import process_component_cache

    cache = process_component_cache()
    if cache is None:
        return []
    from hordelib.nodes import node_model_loader

    patchers: list[typing.Any] = []
    for node_id in dynprompt.all_node_ids():
        node = dynprompt.get_node(node_id)
        if node.get("class_type") not in node_model_loader.NODE_CLASS_MAPPINGS:
            continue
        loader_inputs = node.get("inputs", {})
        horde_model_name = loader_inputs.get("horde_model_name")
        file_type = loader_inputs.get("file_type")
        if not isinstance(horde_model_name, str) or not (file_type is None or isinstance(file_type, str)):
            continue
        if loader_inputs.get("output_model", True) is False:
            continue
        entry = cache.get(node_model_loader.main_loader_cache_key(horde_model_name, file_type))
        if entry is None or not entry.payload or entry.payload[0] is None:
            continue
        patchers.append(entry.payload[0])
    return patchers


def _plan_text_encoder_eviction_cap(models, memory_required: float) -> _TextEncoderEvictionCap | None:
    """Return the cap for a text-encoder load beside the job's resident diffusion model, or None to leave it as is.

    ComfyUI frees the encoder's weights times 1.1 plus its inference floor and the reserve before the load, and
    takes that room from whatever is resident, including the job's diffusion model. That model is uploaded
    again for the sample moments later. When the room left beside it covers the encode's working memory, the
    load keeps it whole and ComfyUI streams the encoder's weights through the forward. The encode does not have
    an OOM fallback, so when that room is short the cap only bounds the eviction at the encoder bytes plus the
    floor.

    The floor is ComfyUI's inference floor without the reserve kept for other applications, or the encoder's
    memory estimate when the encoder declares a larger one. The free figure is the clamped device view, which
    already counts other processes' memory.

    Returns None, so the load runs unchanged, for a load that is not all text encoders, outside a prompt run,
    when a diffusion model of the running prompt is not resident, and when the figures cannot be read.
    """
    if not models or not all(getattr(model_patcher, "is_clip", False) is True for model_patcher in models):
        return None
    try:
        import comfy.model_management as model_management

        job_patchers = _job_diffusion_model_patchers()
        if not job_patchers:
            return None
        device = model_management.get_torch_device()
        kept_models: list[typing.Any] = []
        protected_names: list[str] = []
        other_resident_bytes = 0
        for loaded_model in model_management.current_loaded_models:
            if loaded_model.device != device:
                continue
            resident_patcher = loaded_model.model
            if any(
                resident_patcher is model_patcher or resident_patcher.is_clone(model_patcher)
                for model_patcher in models
            ):
                continue
            loaded_bytes = loaded_model.model_loaded_memory()
            if loaded_bytes <= 0:
                continue
            if any(
                resident_patcher is job_patcher or resident_patcher.is_clone(job_patcher)
                for job_patcher in job_patchers
            ):
                kept_models.append(loaded_model)
                protected_names.append(type(resident_patcher.model).__name__)
            else:
                other_resident_bytes += loaded_bytes
        if not kept_models:
            return None
        free_bytes = int(model_management.get_free_memory(device))
        inference_floor_bytes = model_management.minimum_inference_memory() - model_management.extra_reserved_memory()
        floor_bytes = int(max(inference_floor_bytes, memory_required or 0))
        encoder_bytes = sum(_bytes_still_to_load(model_patcher) for model_patcher in models)
    except Exception as exc:
        logger.debug(
            "Could not plan a text encoder load beside the job's diffusion model, so it is not capped: error={}",
            exc,
        )
        return None

    room_bytes = free_bytes + other_resident_bytes
    if room_bytes >= floor_bytes:
        return _TextEncoderEvictionCap(
            mode=TextEncoderEvictionCapMode.KEEP_DIFFUSION,
            cap_bytes=room_bytes,
            kept_models=tuple(kept_models),
            protected_names=tuple(protected_names),
            free_bytes=free_bytes,
            room_bytes=room_bytes,
            floor_bytes=floor_bytes,
        )
    return _TextEncoderEvictionCap(
        mode=TextEncoderEvictionCapMode.SHORTFALL,
        cap_bytes=encoder_bytes + floor_bytes,
        kept_models=(),
        protected_names=tuple(protected_names),
        free_bytes=free_bytes,
        room_bytes=room_bytes,
        floor_bytes=floor_bytes,
    )


@contextlib.contextmanager
def _text_encoder_eviction_bounded(models, memory_required: float) -> typing.Iterator[None]:
    """Cap ``free_memory`` for one text-encoder load beside the job's diffusion model, as planned.

    The cap never raises a request, so a load does not free more than ComfyUI requested. One
    :data:`TEXT_ENCODER_EVICTION_CAPPED_TEXT` line is logged per capped load, with ComfyUI's requests.
    """
    cap = _plan_text_encoder_eviction_cap(models, memory_required)
    if cap is None:
        yield
        return
    with _free_memory_capped(cap.cap_bytes, kept_models=cap.kept_models) as requested_targets:
        try:
            yield
        finally:
            requested_mb = ",".join(f"{target / 2**20:.0f}" for target in requested_targets) or "none"
            logger.info(
                TEXT_ENCODER_EVICTION_CAPPED_TEXT
                + ": mode={} protected={} requested_mb={} cap_mb={:.0f} free_mb={:.0f} room_mb={:.0f}"
                " floor_mb={:.0f}",
                cap.mode,
                ",".join(cap.protected_names),
                requested_mb,
                cap.cap_bytes / 2**20,
                cap.free_bytes / 2**20,
                cap.room_bytes / 2**20,
                cap.floor_bytes / 2**20,
            )


@logfire.instrument("comfy.load_models_gpu_hijack")
def _load_models_gpu_hijack(*args, **kwargs):
    """Intercepts the comfy load_models_gpu function to force full load.

    ComfyUI is too conservative in its loading to GPU for the worker/horde use case where we can have
    multiple ComfyUI instances running on the same GPU. This function forces a full load of the model
    and the worker/horde-engine takes responsibility for managing the memory or the problems this may
    cause.

    For small support models (see :data:`SMALL_MODEL_WORKING_CLAMP_MAX_BYTES`) the caller's
    ``memory_required`` working estimate is additionally clamped to zero so ComfyUI frees only its
    standard inference reserve: freeing the full estimate evicts co-resident diffusion weights to
    host a model a fraction of their size, and the operation the estimate covers (VAE decode/encode)
    falls back to tiling on a genuine OOM rather than failing.

    When the force-full load is skipped (a skip-listed diffusion model, or weights that would not fit),
    ComfyUI sizes the load from the caller's arguments, and only ``force_full_load`` is dropped. hordelib
    does not add a ``memory_required`` of its own. A forced one would become ComfyUI's minimum on callers that do
    not pass one (the encode path). That sizes the partial load below zero and unloads the model being loaded.
    ComfyUI's ``free_memory`` still unloads residents to reach its request. For a text-encoder load
    beside the running job's diffusion model, :func:`_text_encoder_eviction_bounded` caps that request, so
    the job's model stays on the device for its sample. A skipped load beside other resident models logs
    :data:`SAMPLING_BESIDE_RESIDENT_MODELS_TEXT` with the skip's :class:`ForceLoadSkipReason`, so an OOM
    after that line is attributable to the residents on the device.
    """

    # A load (and any eviction it ran) moves the allocator. The free-VRAM clamp dates its baseline by the
    # checkpoints either side of it, and refuses a host figure measured between them.
    with _own_load_span():
        _load_models_gpu_as_decided(*args, **kwargs)
        _place_resident_model_modules(args[0])


def _place_resident_model_modules(models: Sequence[object]) -> None:
    """Move each module left off the device of a fully loaded model to the model's load device; never raises.

    ComfyUI moves a model's modules inside ``ModelPatcher.load``. When the weights are already whole on the
    device from an earlier job, ``partially_load`` swaps the object patches and returns before ``load``. Two
    kinds of module are then left on the CPU, and the sample fails on mixed devices. One is a module a node
    built for this job and installed with ``ModelPatcher.add_object_patch``. The other is an original module
    that was out of the model while a patch stood in for it, since it missed the load that moved the rest.

    Only a model that is whole on a GPU load device is handled, which is the case of that early return. Partial
    loads, dynamic patchers and CPU load devices are left alone. Only a module that owns a tensor off the device
    is moved, so the modules already in place are not touched. ComfyUI's loaded-weight figure does not count a
    moved object patch, and it does not count one after a full load either.
    """
    from hordelib.execution.cpu_weight_retention import stash_cpu_origins

    for model_patcher in models:
        try:
            load_device = getattr(model_patcher, "load_device", None)
            if load_device is None or torch.device(load_device).type == "cpu":
                continue
            if model_patcher.is_dynamic() or model_patcher.current_loaded_device() != load_device:
                continue
            model = model_patcher.model
            if getattr(model, "model_lowvram", False) or getattr(model, "model_loaded_weight_memory", 0) <= 0:
                continue
            moved = 0
            for module in model.modules():
                own_tensors = itertools.chain(module._parameters.values(), module._buffers.values())
                if any(tensor is not None and tensor.device != load_device for tensor in own_tensors):
                    # The load hijack records CPU origins before a load moves a model. This move stands in
                    # for that load, so the unload can restore these weights the same way. A module whose
                    # origins cannot be recorded is still moved, and its unload copies the weights back.
                    with contextlib.suppress(Exception):
                        stash_cpu_origins(module)
                    module.to(device=load_device)
                    moved += 1
            if moved:
                logger.debug("Moved {} stray module(s) of the loaded model to {}", moved, load_device)
        except Exception as e:
            logger.warning(f"Resident model module placement skipped ({type(e).__name__}: {e})")


def _load_models_gpu_as_decided(*args, **kwargs):
    """Run ComfyUI's ``load_models_gpu`` with the force-load, clamp and partial-load decisions of the hijack."""
    models = args[0]
    skip_reason: ForceLoadSkipReason | None = None
    if any(_do_not_force_load_model_in_patcher(model_patcher) for model_patcher in models):
        skip_reason = ForceLoadSkipReason.CLASS_LIST
    elif _force_full_load_would_overflow_vram(models):
        skip_reason = ForceLoadSkipReason.OVERFLOW

    if skip_reason is not None:
        logger.debug("Not overriding model load")
        logger.info("comfy.model_load_skipped", model_count=len(models))
        _log_sampling_beside_resident_models(models, skip_reason)
        kwargs.pop("force_full_load", None)
        # ComfyUI will size a partial load for these patchers. The ModelPatcher.load hijack below must let
        # that stand: forcing full_load there loads the whole weight set into free VRAM the check above
        # just found too small, and the process OOMs.
        with _partial_load_allowed(models), _text_encoder_eviction_bounded(models, kwargs.get("memory_required", 0)):
            _originals["load_models_gpu"](*args, **kwargs)
        return

    requested_working_bytes = kwargs.get("memory_required", 0)
    if requested_working_bytes and _small_support_models_only(models):
        kwargs["memory_required"] = 0
        logger.info(
            "comfy.small_model_working_clamp",
            model_count=len(models),
            requested_mb=round(requested_working_bytes / 2**20),
        )
        kwargs.pop("force_full_load", None)
        kwargs["force_full_load"] = True
        logger.info("comfy.force_full_load", model_count=len(models))
        # Zeroing memory_required is not enough: load_models_gpu still frees the weights plus its
        # ~1GB minimum inference reserve, and on a packed card that floor alone evicts a resident
        # diffusion model (a multi-second PCIe round-trip each way) to host a few hundred MB of
        # support model. Cap the free target at the weights plus a small margin for this one load;
        # the decode/encode the load serves falls back to tiled processing on a genuine OOM.
        try:
            total_weight_bytes = sum(model_patcher.model_size() for model_patcher in models)
        except Exception:
            total_weight_bytes = SMALL_MODEL_WORKING_CLAMP_MAX_BYTES
        with _free_memory_capped(int(total_weight_bytes * 1.1) + 256 * 1024**2):
            _originals["load_models_gpu"](*args, **kwargs)
        return

    kwargs.pop("force_full_load", None)
    kwargs["force_full_load"] = True
    logger.info("comfy.force_full_load", model_count=len(models))
    _originals["load_models_gpu"](*args, **kwargs)


def _model_patcher_load_hijack(*args, **kwargs):
    """Intercepts the comfy ModelPatcher.load function to force full load.

    See _load_models_gpu_hijack for more information. Before the load moves anything, the CPU tensors it is
    about to replace are recorded so the matching unload can restore them instead of copying the weights
    back from the device (see ``cpu_weight_retention``).
    """
    model_patcher = args[0]
    from hordelib.execution.cpu_weight_retention import stash_cpu_origins

    stash_cpu_origins(model_patcher.model)

    if id(model_patcher) in _partial_load_patchers or _do_not_force_load_model_in_patcher(model_patcher):
        logger.debug("Not overriding model load")
        _originals["model_patcher_load"](*args, **kwargs)
        return

    if "full_load" in kwargs:
        kwargs.pop("full_load")

    kwargs["full_load"] = True
    _originals["model_patcher_load"](*args, **kwargs)


def _model_patcher_unpatch_model_hijack(model_patcher, device_to=None, unpatch_weights=True):
    """Intercepts comfy ModelPatcher.unpatch_model to restore retained CPU weights instead of copying back.

    Only an unload to the CPU offload device with weights being unpatched can restore; every other call is
    passed through untouched. Keys the patcher backed up itself (LoRA-patched weights) are left for it. Quantized
    weights are restored inside the original's ``Module.to`` (see ``_quantized_apply_hijack``), which runs after
    the original has put every backed-up key back.

    An unpatch can run inside the sampler's ``torch.inference_mode``, when a failed mid-sample load detaches
    the patcher. ComfyUI's ``set_attr_param`` then wraps each backed-up weight in a ``Parameter`` without
    cloning it, and for a normal (non-inference) tensor subclass such as a comfy_kitchen ``QuantizedTensor``
    that wrap raises, replacing the error that caused the unpatch. Only the backups that wrap would refuse
    are cloned under the active inference mode first, which the wrap accepts: a plain tensor wraps there
    sharing its storage, a backup that is the recorded CPU origin is registered without a wrap by
    ``_set_attr_param_hijack``, and entries restored in place (``copy_to_param``) never wrap. A clone is the
    weight's size in private memory, so cloning every patched key of a quantized checkpoint on a failed load
    costs the checkpoint again on a host that just refused the load.
    """
    if unpatch_weights and torch.is_inference_mode_enabled():
        for key, entry in list(model_patcher.backup.items()):
            if _backup_wrap_would_refuse(model_patcher.model, key, entry):
                model_patcher.backup[key] = entry._replace(weight=entry.weight.clone())
    if not (unpatch_weights and device_to is not None and getattr(device_to, "type", None) == "cpu"):
        return _originals["model_patcher_unpatch_model"](model_patcher, device_to, unpatch_weights)
    from hordelib.execution.cpu_weight_retention import restore_cpu_origins, restoring_cpu_origins

    backed_up_keys = set(model_patcher.backup.keys())
    try:
        restore_cpu_origins(model_patcher.model, skip_keys=backed_up_keys)
    except Exception as exc:
        logger.warning("CPU weight restore skipped, so the weights are copied back from the device: {}", exc)
    with restoring_cpu_origins(model_patcher.model, skip_keys=backed_up_keys):
        return _originals["model_patcher_unpatch_model"](model_patcher, device_to, unpatch_weights)


def _model_patcher_partially_unload_hijack(model_patcher, device_to, *args, **kwargs):
    """Intercepts comfy ModelPatcher.partially_unload so its moves restore retained CPU origins instead of copying.

    The original moves whole modules back to the host with ``Module.to`` and pins each moved weight. Inside that
    move a comfy op weight with a retained CPU origin (see ``cpu_weight_retention``) ends on the origin: a plain
    weight is pointed at it (see ``_plain_op_apply_hijack``) and a quantized one has it registered (see
    ``_quantized_apply_hijack``). No device-to-host copy is made, and the next load reads from the checkpoint
    mapping again. Keys the patcher has backed up when the unload starts are left to it and moved by torch.

    The original then pins the origin in place of a copy (a file-backed origin is refused by
    ``_pin_memory_hijack``). ComfyUI records the pin by key, and the origin stays the registered weight until the
    unpin before the next load or at the full unload, so that unpin releases the registration it made. Weights
    whose move still copied are pointed back at their origins afterwards by ``release_copied_back_weights``, which
    unpins each copy first.
    """
    if getattr(device_to, "type", None) != "cpu":
        return _originals["model_patcher_partially_unload"](model_patcher, device_to, *args, **kwargs)
    from hordelib.execution.cpu_weight_retention import release_copied_back_weights, restoring_cpu_origins

    with restoring_cpu_origins(model_patcher.model, skip_keys=set(model_patcher.backup.keys())):
        freed = _originals["model_patcher_partially_unload"](model_patcher, device_to, *args, **kwargs)
    try:
        release_copied_back_weights(
            model_patcher.model,
            skip_keys=set(model_patcher.backup.keys()),
            unpin=model_patcher.unpin_weight,
        )
    except Exception as exc:
        logger.warning("Copied-back weight release skipped, so the private copies stay: {}", exc)
    return freed


def _quantized_apply_hijack(module, fn, recurse=True):
    """Replaces comfy.ops._quantized_apply so a no-op move keeps the Parameter and a rewrap keeps its CPU origin.

    The original wraps every ``fn(param)`` result in a new ``Parameter``, even when ``fn`` returned ``param``
    itself (a ``.to`` onto the device it is already on). Under ``torch.inference_mode`` that wrap detaches a
    non-inference tensor subclass such as a comfy_kitchen ``QuantizedTensor`` and raises, so an unload during
    the sampler fails in place of the error that caused it. A parameter ``fn`` returns unchanged is left as
    registered. Any other result is wrapped as the original does, and a plain new Parameter takes over the old
    one's recorded CPU origin (see ``cpu_weight_retention.carry_cpu_origin``) so the next unload can restore
    it. Buffers and recursion are unchanged.

    A quantized weight moved off the CPU from its recorded origin is noted as that origin's device copy. Inside
    ``cpu_weight_retention.restoring_cpu_origins`` a move of that copy back to the CPU registers the origin
    ``Parameter`` itself and ``fn`` never runs on the weight, so no device-to-host copy is made. The copy would
    allocate the weight's size in new private memory, which fails natively when host commit is exhausted.
    """
    from hordelib.execution.cpu_weight_retention import (
        carry_cpu_origin,
        note_quantized_device_twin,
        restore_quantized_origin,
    )

    if recurse:
        for child in module.children():
            child._apply(fn)
    for key, param in module._parameters.items():
        if param is None:
            continue
        if restore_quantized_origin(module, key=key, param=param, fn=fn):
            continue
        moved = fn(param)
        if moved is param:
            continue
        if (not torch.is_inference_mode_enabled()) and moved.is_inference():
            moved = moved.clone()
        rewrapped = torch.nn.Parameter(moved, requires_grad=False)
        carry_cpu_origin(param, rewrapped)
        note_quantized_device_twin(module, key=key, previous=param, replacement=rewrapped)
        module.register_parameter(key, rewrapped)
    for key, buf in module._buffers.items():
        if buf is not None:
            module._buffers[key] = fn(buf)
    return module


def _plain_op_apply_hijack(module, fn, recurse=True):
    """Replaces torch's ``Module._apply`` on ComfyUI's plain op classes so an unload restores CPU origins.

    Inside ``cpu_weight_retention.restoring_cpu_origins`` each of the module's own unpatched device weights is first
    pointed at its recorded CPU origin when ``fn`` is a move to the CPU (``restore_plain_origins``), so torch's move
    finds it on the CPU and makes no copy. A copy would allocate the weight's size in new private memory and cost
    about a millisecond per megabyte. Everything else, and every call outside the scope, is torch's ``_apply``.
    """
    from hordelib.execution.cpu_weight_retention import restore_plain_origins

    restore_plain_origins(module, fn=fn)
    return torch.nn.Module._apply(module, fn, recurse)


def plain_op_classes() -> list[type[torch.nn.Module]]:
    """Return ComfyUI's plain op classes, those of ``comfy.ops.disable_weight_init``.

    The ``manual_cast`` and ``fp8_ops`` classes subclass these and inherit their ``_apply``. The mixed-precision op
    classes define their own ``_apply`` through ``comfy.ops._quantized_apply``.
    """
    import comfy.ops

    return [
        op_class
        for op_class in vars(comfy.ops.disable_weight_init).values()
        if isinstance(op_class, type)
        and issubclass(op_class, torch.nn.Module)
        and issubclass(op_class, comfy.ops.CastWeightBiasOp)
    ]


def _plain_op_apply_patch_name(op_class: type) -> str:
    return f"plain_op_apply_{op_class.__name__}"


def patch_plain_op_apply() -> None:
    """Install ``_plain_op_apply_hijack`` as ``_apply`` on every plain op class that inherits torch's.

    A class that defines its own ``_apply`` is left alone, since the hijack defers to torch's and would bypass it.
    """
    for op_class in plain_op_classes():
        if "_apply" in vars(op_class):
            logger.warning("Not replacing {}._apply, which ComfyUI defines", op_class.__qualname__)
            continue
        capture_and_patch(_plain_op_apply_patch_name(op_class), op_class, "_apply", _plain_op_apply_hijack)


def _pin_memory_hijack(tensor, *args, **kwargs):
    """Intercepts comfy pin_memory so a weight still backed by its checkpoint mapping is never pinned.

    Registering a copy-on-write file mapping as pinned host memory makes the kernel copy every page into
    private memory, which costs the size of the weight per process and defeats ``zero_copy_load``. Such
    weights stay pageable; everything already private is pinned as ComfyUI intends.
    """
    from hordelib.execution.zero_copy_load import is_file_backed

    if is_file_backed(tensor):
        return False
    return _originals["pin_memory"](tensor, *args, **kwargs)


def _is_recorded_quantized_origin(model, key, value) -> bool:
    """Whether ``value`` is a tensor subclass that is the CPU origin ``Parameter`` recorded for ``model``'s ``key``."""
    if type(value) in (torch.Tensor, torch.nn.Parameter):
        return False
    import comfy.utils

    from hordelib.execution.cpu_weight_retention import quantized_origin_parameter

    owner, name = comfy.utils.resolve_attr(model, key)
    return quantized_origin_parameter(owner, name) is value


def _backup_wrap_would_refuse(model, key, entry) -> bool:
    """Whether restoring this backup under inference mode would reach a ``Parameter`` wrap that raises.

    The wrap raises for a normal (non-inference) tensor subclass only; a plain tensor wraps sharing its storage,
    an entry restored in place never wraps, and a recorded origin is registered by ``_set_attr_param_hijack``
    without a wrap.
    """
    weight = entry.weight
    if entry.inplace_update or weight.is_inference() or type(weight) in (torch.Tensor, torch.nn.Parameter):
        return False
    return not _is_recorded_quantized_origin(model, key, weight)


def _set_attr_param_hijack(obj, attr, value):
    """Intercepts comfy set_attr_param so a quantized backup that is a recorded CPU origin is registered as it is.

    ComfyUI restores a patched key by wrapping its backup in a new ``Parameter``. For a plain tensor that wrap
    shares storage; for a comfy_kitchen ``QuantizedTensor`` it allocates a private copy of the weight, so
    unpatching a LoRA from an fp8 checkpoint copied every patched weight out of the checkpoint mapping into
    process memory and kept the copies for the life of the cached model (the weight of the model per process,
    beyond the mapping). A backup that is the origin ``Parameter`` recorded by
    ``cpu_weight_retention.stash_cpu_origins`` is registered on its module directly, as the unload path already
    does for an unpatched quantized weight. Every other value takes ComfyUI's path unchanged.
    """
    if _is_recorded_quantized_origin(obj, attr, value):
        import comfy.utils

        owner, name = comfy.utils.resolve_attr(obj, attr)
        previous = getattr(owner, name, None)
        owner.register_parameter(name, value)
        return previous
    return _originals["set_attr_param"](obj, attr, value)


def _calculate_weight_hijack(*args, **kwargs):
    patches = args[0]

    for p in patches:
        v = p[1]
        if not isinstance(v, tuple):
            continue
        patch_type = v[0]
        if patch_type != "diff":
            continue
        if len(v) == 2 and isinstance(v[1], list):
            for idx, val in enumerate(v[1]):
                if val is None:
                    v[1][idx] = {"pad_weight": False}
                    break

    return _originals["lora_calculate_weight"](*args, **kwargs)


_last_pipeline_settings_hash = ""


def default_json_serializer_pil_image(obj):
    if isinstance(obj, PIL.Image.Image):
        return str(hash(obj.__str__()))
    if isinstance(obj, (bytes, bytearray)):
        # Disaggregated-stage intermediates (serialized CONDITIONING/LATENT) ride the graph as raw
        # bytes; the IS_CHANGED settings hash needs a stable content-derived stand-in for them, not
        # the raw buffer (which json cannot encode and would treat as a self-referential cycle).
        return hashlib.sha256(bytes(obj)).hexdigest()
    return obj


async def IsChangedCache_get_hijack(self, *args, **kwargs):
    result = await _originals["is_changed_cache_get"](self, *args, **kwargs)

    global _last_pipeline_settings_hash

    prompt = self.dynprompt.original_prompt

    pipeline_settings_hash = hashlib.md5(
        json.dumps(prompt, default=default_json_serializer_pil_image).encode(),
    ).hexdigest()

    if pipeline_settings_hash != _last_pipeline_settings_hash:
        _last_pipeline_settings_hash = pipeline_settings_hash
        logger.debug("Pipeline settings changed: hash={}", pipeline_settings_hash)
        logger.debug("Outputs cache size: count={}", len(self.outputs_cache.cache))
        logger.debug("Outputs subcache size: count={}", len(self.outputs_cache.subcaches))

        logger.debug("IsChangedCache dynprompt node IDs: ids={}", self.dynprompt.all_node_ids())

    if result:
        logger.debug("IsChangedCache.get: result={}", result)

    return result


def _clip_loader_load_clip_hijack(
    loader: typing.Any,
    clip_name: str,
    type: str = "stable_diffusion",
    device: str = "default",
) -> tuple[typing.Any, ...]:
    """Serve ComfyUI's ``CLIPLoader`` through the component cache so a repeated load reuses the resident copy."""
    from hordelib.nodes.node_model_loader import serve_split_text_encoder

    return serve_split_text_encoder(
        lambda: _originals["clip_loader_load_clip"](loader, clip_name, type=type, device=device),
        clip_name=clip_name,
        clip_type_name=type,
        device=device,
    )


def _vae_loader_load_vae_hijack(loader: typing.Any, vae_name: str) -> tuple[typing.Any, ...]:
    """Serve ComfyUI's ``VAELoader`` through the component cache so a repeated load reuses the resident copy."""
    from hordelib.nodes.node_model_loader import serve_split_vae

    return serve_split_vae(lambda: _originals["vae_loader_load_vae"](loader, vae_name), vae_name=vae_name)


def text_encoder_initial_device_hijack(*args, **kwargs):
    # This ensures clip models are loaded on the CPU first
    return torch.device("cpu")


_checkpoint_construction_scope = threading.local()
"""Nesting depth of active :func:`leased_checkpoint_construction` scopes on each thread."""


@contextlib.contextmanager
def leased_checkpoint_construction() -> typing.Iterator[None]:
    """Build a checkpoint's diffusion model on the CPU when a sampling lease is registered.

    The host budgets system RAM for the initial load and grants GPU memory for sampling. ComfyUI can build
    the model on the GPU when reported free VRAM exceeds free system RAM. That reading does not account for
    the current and pending allocations of sibling processes.

    Within this scope, :func:`_unet_initial_load_device_hijack` returns the CPU so the sampling load moves
    the weights to the GPU only after the grant. Without a registered lease, the scope does not change
    device selection because the preload transfers the weights to the device.
    """
    from hordelib.execution import sampling_lease

    if sampling_lease._sampling_lease is None:
        yield
        return
    _checkpoint_construction_scope.depth = getattr(_checkpoint_construction_scope, "depth", 0) + 1
    try:
        yield
    finally:
        _checkpoint_construction_scope.depth -= 1


def _unet_initial_load_device_hijack(parameters, dtype):
    """Return the CPU inside :func:`leased_checkpoint_construction`, and ComfyUI's choice of device elsewhere."""
    if getattr(_checkpoint_construction_scope, "depth", 0) > 0:
        return torch.device("cpu")
    return _originals["unet_initial_load_device"](parameters, dtype)


def _ksampler_hijack(sampler_name, extra_options=None, *args, **kwargs):
    """Bound the one solver that decides its own iteration count, and apply any per-run solver options.

    The factory is the seam for both because it is where the sampler function is built as a closure over
    the schedule; see hordelib.execution.adaptive_sampler_bound for the bound and its rationale, and
    hordelib.execution.sampler_options for why the stochastic controls are unreachable from the graph.
    """
    from hordelib.execution.adaptive_sampler_bound import bound_adaptive_sampler
    from hordelib.execution.sampler_options import options_for_sampler

    merged_options = dict(extra_options or {})
    merged_options.update(options_for_sampler(sampler_name))

    sampler = _originals["ksampler_factory"](sampler_name, merged_options, *args, **kwargs)
    return bound_adaptive_sampler(sampler, sampler_name)


def _calculate_sigmas_hijack(model_sampling, scheduler_name, steps):
    """Supply the run's sigma schedule when it is one ComfyUI has no name for.

    This function is the seam because both graph shapes reach it: KSampler calls it as a module global
    and BasicScheduler as a module attribute, so a schedule set for a run holds however the graph was
    built. With no schedule set the original resolves the name exactly as before.
    """
    from hordelib.execution.sigma_schedules import sigmas_for_run

    sigmas = sigmas_for_run(steps)
    if sigmas is not None:
        return sigmas

    return _originals["calculate_sigmas"](model_sampling, scheduler_name, steps)


class _MonkeyPatchBinding(typing.NamedTuple):
    module: typing.Any
    attr: str
    patched: typing.Callable | None
    original: typing.Callable | None


def _ensure_comfy_initialised() -> None:
    if "load_models_gpu" not in _originals:
        raise RuntimeError("ComfyUI is not initialised. Call hordelib.initialise() before using monkeypatch helpers.")


def _build_monkeypatch_registry() -> dict[str, _MonkeyPatchBinding]:
    _ensure_comfy_initialised()

    import comfy.lora
    import comfy.model_management as model_management
    import comfy.samplers
    import comfy.sd1_clip
    import comfy.utils
    from comfy.model_patcher import ModelPatcher
    from comfy.text_encoders.anima import AnimaTEModel

    bindings: dict[str, _MonkeyPatchBinding] = {
        "ksampler_factory": _MonkeyPatchBinding(
            comfy.samplers,
            "ksampler",
            _ksampler_hijack,
            _originals.get("ksampler_factory"),
        ),
        "calculate_sigmas": _MonkeyPatchBinding(
            comfy.samplers,
            "calculate_sigmas",
            _calculate_sigmas_hijack,
            _originals.get("calculate_sigmas"),
        ),
        "load_models_gpu": _MonkeyPatchBinding(
            model_management,
            "load_models_gpu",
            _load_models_gpu_hijack,
            _originals.get("load_models_gpu"),
        ),
        "model_patcher_load": _MonkeyPatchBinding(
            ModelPatcher,
            "load",
            _model_patcher_load_hijack,
            _originals.get("model_patcher_load"),
        ),
        "model_patcher_unpatch_model": _MonkeyPatchBinding(
            ModelPatcher,
            "unpatch_model",
            _model_patcher_unpatch_model_hijack,
            _originals.get("model_patcher_unpatch_model"),
        ),
        "model_patcher_partially_unload": _MonkeyPatchBinding(
            ModelPatcher,
            "partially_unload",
            _model_patcher_partially_unload_hijack,
            _originals.get("model_patcher_partially_unload"),
        ),
        "pin_memory": _MonkeyPatchBinding(
            model_management,
            "pin_memory",
            _pin_memory_hijack,
            _originals.get("pin_memory"),
        ),
        "set_attr_param": _MonkeyPatchBinding(
            comfy.utils,
            "set_attr_param",
            _set_attr_param_hijack,
            _originals.get("set_attr_param"),
        ),
        "lora_calculate_weight": _MonkeyPatchBinding(
            comfy.lora,
            "calculate_weight",
            _calculate_weight_hijack,
            _originals.get("lora_calculate_weight"),
        ),
        "text_encoder_initial_device": _MonkeyPatchBinding(
            model_management,
            "text_encoder_initial_device",
            text_encoder_initial_device_hijack,
            _originals.get("text_encoder_initial_device"),
        ),
        "unet_initial_load_device": _MonkeyPatchBinding(
            model_management,
            "unet_inital_load_device",
            _unet_initial_load_device_hijack,
            _originals.get("unet_initial_load_device"),
        ),
        "load_embed": _MonkeyPatchBinding(
            comfy.sd1_clip,
            "load_embed",
            load_embed_hijack,
            _originals.get("load_embed"),
        ),
        "anima_encode_token_weights": _MonkeyPatchBinding(
            AnimaTEModel,
            "encode_token_weights",
            anima_encode_token_weights_hijack,
            _originals.get("anima_encode_token_weights"),
        ),
    }

    for op_class in plain_op_classes():
        patch_name = _plain_op_apply_patch_name(op_class)
        bindings[patch_name] = _MonkeyPatchBinding(
            op_class, "_apply", _plain_op_apply_hijack, _originals.get(patch_name)
        )

    comfy_nodes = importlib.import_module("nodes")
    bindings["clip_loader_load_clip"] = _MonkeyPatchBinding(
        comfy_nodes.CLIPLoader,
        "load_clip",
        _clip_loader_load_clip_hijack,
        _originals.get("clip_loader_load_clip"),
    )
    bindings["vae_loader_load_vae"] = _MonkeyPatchBinding(
        comfy_nodes.VAELoader,
        "load_vae",
        _vae_loader_load_vae_hijack,
        _originals.get("vae_loader_load_vae"),
    )

    if _comfy_execution_module is not None:
        asset_enrichment = importlib.import_module("comfy_execution.asset_enrichment")

        bindings["register_executed_outputs"] = _MonkeyPatchBinding(
            _comfy_execution_module,
            "register_executed_outputs",
            _register_executed_outputs_without_disabled_asset_copy,
            _originals.get("register_executed_outputs"),
        )
        bindings["register_cached_outputs"] = _MonkeyPatchBinding(
            asset_enrichment,
            "register_cached_outputs",
            _register_cached_outputs_without_disabled_asset_copy,
            _originals.get("register_cached_outputs"),
        )
        bindings["get_output_data"] = _MonkeyPatchBinding(
            _comfy_execution_module,
            "get_output_data",
            _get_output_data_releasing_cast_buffers,
            _originals.get("get_output_data"),
        )

    if _comfy_execution_module is not None and _originals.get("is_changed_cache_get") is not None:
        bindings["is_changed_cache_get"] = _MonkeyPatchBinding(
            _comfy_execution_module.IsChangedCache,
            "get",
            IsChangedCache_get_hijack,
            _originals.get("is_changed_cache_get"),
        )

    return {
        name: binding
        for name, binding in bindings.items()
        if binding.original is not None and binding.patched is not None
    }


def get_monkeypatch_names() -> list[str]:
    """Return the ordered list of known ComfyUI monkeypatch identifiers."""
    return list(_build_monkeypatch_registry().keys())


def get_monkeypatch_state() -> dict[str, bool]:
    """Return which monkeypatches are currently active."""
    registry = _build_monkeypatch_registry()
    state: dict[str, bool] = {}
    for name, binding in registry.items():
        state[name] = getattr(binding.module, binding.attr) is binding.patched
    return state


def set_monkeypatch_state(
    *,
    enable: bool,
    patch_names: typing.Iterable[str] | None = None,
) -> None:
    """Force a set of monkeypatches to be enabled or disabled."""
    registry = _build_monkeypatch_registry()
    target_names = list(patch_names) if patch_names is not None else list(registry.keys())
    for name in target_names:
        if name not in registry:
            raise KeyError(f"Unknown monkeypatch '{name}'")
        binding = registry[name]
        setattr(binding.module, binding.attr, binding.patched if enable else binding.original)


@contextlib.contextmanager
def temporary_monkeypatch_state(
    *,
    enable: bool,
    patch_names: typing.Iterable[str] | None = None,
):
    """Context manager to temporarily enable or disable specific monkeypatches."""
    registry = _build_monkeypatch_registry()
    target_names = list(patch_names) if patch_names is not None else list(registry.keys())

    previous: dict[str, typing.Callable | None] = {}
    for name in target_names:
        if name not in registry:
            raise KeyError(f"Unknown monkeypatch '{name}'")
        binding = registry[name]
        previous[name] = getattr(binding.module, binding.attr)

    try:
        set_monkeypatch_state(enable=enable, patch_names=target_names)
        yield
    finally:
        for name in target_names:
            binding = registry[name]
            setattr(binding.module, binding.attr, previous[name])
