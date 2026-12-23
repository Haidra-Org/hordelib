"""First-class graph patch operations.

These are the dynamic graph mutations previously inlined in
``HordeLib._final_pipeline_adjustments``, as pure functions over API-format graph dicts so
they can be unit-tested without a GPU.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE
from loguru import logger

from hordelib.execution.graph_utils import GraphDict, reconnect_input
from hordelib.feature_impact import FEATURE_KIND
from hordelib.feature_requirements import ensure_feature_available
from hordelib.pipeline.constants import (
    CONTROLNET_IMAGE_PREPROCESSOR_MAP,
    CONTROLNET_MODEL_MAP,
    ONNXRUNTIME_GATED_PREPROCESSORS,
)
from hordelib.utils.image_utils import ImageUtils


@dataclass(frozen=True)
class ResolvedLora:
    """A LoRA that has been validated/downloaded and resolved to an on-disk filename."""

    filename: str
    strength_model: float
    strength_clip: float


def insert_lora_chain(
    graph: GraphDict,
    loras: Sequence[ResolvedLora],
    *,
    flux: bool = False,
) -> None:
    """Inject a chain of HordeLoraLoader nodes between the model loader and its consumers.

    The first LoRA connects to the graph's model and CLIP loaders; each subsequent LoRA chains
    from the previous one. The last LoRA replaces the model and CLIP sources used downstream.
    Targets absent from the graph are skipped.

    Args:
        graph: The pipeline graph to mutate.
        loras: The LoRAs to chain, in application order.
        flux: Whether this is a Flux pipeline (different model consumers).
    """
    if not loras:
        return

    has_standalone_clip_loader = "clip_loader" in graph
    for index, lora in enumerate(loras):
        model_source = "model_loader" if index == 0 else f"lora_{index - 1}"
        clip_source = "clip_loader" if index == 0 and has_standalone_clip_loader else model_source
        clip_output = 0 if index == 0 and has_standalone_clip_loader else 1
        graph[f"lora_{index}"] = {
            "inputs": {
                "model": [model_source, 0],
                "clip": [clip_source, clip_output],
                "lora_name": lora.filename,
                "strength_model": lora.strength_model,
                "strength_clip": lora.strength_clip,
            },
            "class_type": "HordeLoraLoader",
            "_meta": {"title": f"lora_{index}"},
        }

    last = f"lora_{len(loras) - 1}"
    if flux:
        reconnect_input(graph, "cfg_guider.model", last)
        reconnect_input(graph, "basic_scheduler.model", last)
    else:
        reconnect_input(graph, "sampler.model", last)
        reconnect_input(graph, "upscale_sampler.model", last)

    if has_standalone_clip_loader:
        reconnect_input(graph, "prompt.clip", last, output_index=1)
        reconnect_input(graph, "negative_prompt.clip", last, output_index=1)
    else:
        reconnect_input(graph, "clip_skip.clip", last)


class FlowShiftNode(StrEnum):
    """The comfy node a flow-matching model applies its timestep shift with."""

    AURA_FLOW = auto()
    """``ModelSamplingAuraFlow``, inserted ahead of the sampler."""
    FLUX = auto()
    """``ModelSamplingFlux``, inserted ahead of the guider and scheduler."""


FLOW_SHIFT_NODE = "model_sampling_shift"
"""Title of the ``ModelSamplingFlux`` node inserted to set a flux model's timestep shift."""

AURA_FLOW_SHIFT_NODE = "model_sampling_aura_flow"
"""Title of the ``ModelSamplingAuraFlow`` node inserted to set a qwen-family model's timestep shift."""


def insert_model_sampling_shift(
    graph: GraphDict,
    shift: float | None,
    *,
    node: FlowShiftNode | None = None,
) -> None:
    """Insert the node that applies a flow-matching model's timestep shift, between the model and its consumers.

    Shift moves where the sampler spends its steps along the flow trajectory, and a model is trained with
    one; which node applies it is a property of the family, so the caller names the node its baseline takes
    and a model whose sampling has no shift (``node`` None) ignores the request. The node goes between
    whatever currently feeds the sampling nodes (the model loader, or the last LoRA when a chain was
    inserted first) and those nodes, mirroring how the LoRA chain rewires them.

    ``ModelSamplingFlux`` derives its shift by interpolating ``base_shift`` to ``max_shift`` across the
    latent's area; setting both to the requested value makes the interpolation constant, so the request
    means one shift rather than a resolution-dependent range, and the node's width and height inputs stop
    affecting the result.

    Args:
        graph: The pipeline graph to mutate.
        shift: The shift to apply; None leaves the graph exactly as it was.
        node: The shift node this model's family applies its shift with, or None for no shift.
    """
    if shift is None:
        return

    if node is None:
        logger.warning("A flow shift was requested for a model whose sampling has no shift; ignoring it.")
        return

    if node is FlowShiftNode.AURA_FLOW:
        graph[AURA_FLOW_SHIFT_NODE] = {
            "inputs": {
                "model": [graph["sampler"]["inputs"]["model"][0], 0],
                "shift": shift,
            },
            "class_type": "ModelSamplingAuraFlow",
            "_meta": {"title": AURA_FLOW_SHIFT_NODE},
        }
        reconnect_input(graph, "sampler.model", AURA_FLOW_SHIFT_NODE)
        reconnect_input(graph, "upscale_sampler.model", AURA_FLOW_SHIFT_NODE)
        return

    graph[FLOW_SHIFT_NODE] = {
        "inputs": {
            "model": [graph["cfg_guider"]["inputs"]["model"][0], 0],
            "max_shift": shift,
            "base_shift": shift,
            "width": 1024,
            "height": 1024,
        },
        "class_type": "ModelSamplingFlux",
        "_meta": {"title": FLOW_SHIFT_NODE},
    }
    reconnect_input(graph, "cfg_guider.model", FLOW_SHIFT_NODE)
    reconnect_input(graph, "basic_scheduler.model", FLOW_SHIFT_NODE)


SEAMLESS_TILING_NODE = "seamless_tiling"
"""Title of the ``SeamlessTiling`` node inserted to wrap a transformer model around the image edges."""

SEAMLESS_TILING_VAE_NODE = "seamless_tiling_vae"
"""Title of the ``SeamlessTilingVAE`` node inserted to wrap the VAE's encode and decode around the image edges."""


def insert_seamless_tiling(graph: GraphDict, *, flux: bool = False) -> None:
    """Insert ComfyUI's seamless tiling nodes between the model and the VAE and their consumers.

    ``SeamlessTiling`` returns a clone of the model whose attention wraps around both image edges, and
    ``SeamlessTilingVAE`` a clone of the VAE that pads its input from the opposite edge and crops the
    result. Both act on clones, so a component served from the cache is left as loaded. The model node
    goes between whatever currently feeds the sampling nodes (the loader, the last LoRA or a shift node)
    and those nodes. The VAE node goes between the VAE's source and every input reading it, so an img2img
    source is encoded, and its result decoded, with the same wrap.

    Args:
        graph: The pipeline graph to mutate.
        flux: Whether this is a Flux pipeline (different model consumers).
    """
    model_consumers = ("cfg_guider", "basic_scheduler") if flux else ("sampler", "upscale_sampler")
    model_source = next(
        (graph[title]["inputs"]["model"] for title in model_consumers if title in graph),
        None,
    )
    if model_source is not None:
        graph[SEAMLESS_TILING_NODE] = {
            "inputs": {"model": list(model_source), "tile_x": True, "tile_y": True},
            "class_type": "SeamlessTiling",
            "_meta": {"title": SEAMLESS_TILING_NODE},
        }
        for title in model_consumers:
            reconnect_input(graph, f"{title}.model", SEAMLESS_TILING_NODE, output_index=0)

    if "vae_decode" not in graph:
        return
    vae_source = list(graph["vae_decode"]["inputs"]["vae"])
    for node in graph.values():
        for input_name, value in node.get("inputs", {}).items():
            if isinstance(value, list) and value == vae_source:
                node["inputs"][input_name] = [SEAMLESS_TILING_VAE_NODE, 0]
    graph[SEAMLESS_TILING_VAE_NODE] = {
        "inputs": {"vae": vae_source, "tile_x": True, "tile_y": True},
        "class_type": "SeamlessTilingVAE",
        "_meta": {"title": SEAMLESS_TILING_VAE_NODE},
    }


def rewire_img2img(graph: GraphDict, *, flux: bool = False) -> None:
    """Feed the sampler from the VAE-encoded source image instead of the empty latent.

    Args:
        graph: The pipeline graph to mutate.
        flux: Whether this is a Flux pipeline (different sampler node).
    """
    if flux:
        reconnect_input(graph, "sampler_custom_advanced.latent_image", "vae_encode")
    else:
        reconnect_input(graph, "sampler.latent_image", "vae_encode")


def rewire_cascade_img2img(graph: GraphDict) -> None:
    """Feed both Stable Cascade samplers from the stage-C VAE-encoded source image."""
    reconnect_input(graph, "sampler_stage_c.latent_image", "stablecascade_stagec_vaeencode")
    reconnect_input(graph, "sampler_stage_b.latent_image", "stablecascade_stagec_vaeencode")


POSITIVE_PROMPT_NODE = "prompt"
"""Title of the node that encodes the positive prompt."""

NEGATIVE_PROMPT_NODE = "negative_prompt"
"""Title of the node that encodes the negative prompt."""

CFG1_OPTIMIZATION_DISABLING_SAMPLERS = frozenset(
    {
        "euler_cfg_pp",
        "euler_ancestral_cfg_pp",
        "dpmpp_2s_ancestral_cfg_pp",
        "dpmpp_2m_cfg_pp",
        "res_multistep_cfg_pp",
        "res_multistep_ancestral_cfg_pp",
        "gradient_estimation_cfg_pp",
        "euler_pp",
    },
)
"""ComfyUI samplers whose sampler function turns off the cfg 1.0 shortcut, and so read the negative at cfg 1.0.

Each installs a post-cfg function that needs the unconditional prediction and sets
``disable_cfg1_optimization`` in the model options to get it. ``euler_pp`` is offered only through the
``SamplerEulerCFGpp`` node; the rest are ComfyUI sampler names. ``tests/test_comfy_contract_drift.py``
derives this set from the sampler sources and fails when the two differ.
"""


def _is_link_to(value: Any, title: str) -> bool:
    return isinstance(value, list) and len(value) == 2 and value[0] == title


def _reads_negative_only_at_cfg_one(node: dict[str, Any], input_name: str) -> bool:
    """Return whether the input is a sampling node's ``negative``, beside a literal cfg of 1.0."""
    cfg = node["inputs"].get("cfg")
    cfg_is_literal_number = isinstance(cfg, int | float) and not isinstance(cfg, bool)
    return input_name == "negative" and cfg_is_literal_number and math.isclose(cfg, 1.0)


def _uses_cfg1_disabling_sampler(graph: GraphDict) -> bool:
    return any(
        node.get("inputs", {}).get("sampler_name") in CFG1_OPTIMIZATION_DISABLING_SAMPLERS for node in graph.values()
    )


def drop_unread_negative_prompt(graph: GraphDict) -> bool:
    """Mutate the graph to feed the positive encode to every unread negative input and remove the negative encode.

    At a cfg of 1.0 ComfyUI's ``sampling_function`` does not evaluate the unconditional pass, and the
    guidance step ``uncond + (cond - uncond) * cfg`` equals ``cond`` for any ``uncond``, so the negative
    encode costs a CLIP pass whose result no sampler reads. The fold applies only when every input linked
    to the negative encode is a ``negative`` input on a node with a literal ``cfg`` of 1.0, and no sampler in
    the graph is in :data:`CFG1_OPTIMIZATION_DISABLING_SAMPLERS`. Any other consumer, such as a controlnet
    apply or a stage IO node, leaves the graph unchanged.

    Args:
        graph: The pipeline graph to mutate.

    Returns:
        bool: True when the negative encode was removed.
    """
    if NEGATIVE_PROMPT_NODE not in graph or POSITIVE_PROMPT_NODE not in graph:
        return False

    consumers = [
        (node_title, input_name)
        for node_title, node in graph.items()
        for input_name, value in node.get("inputs", {}).items()
        if _is_link_to(value, NEGATIVE_PROMPT_NODE)
    ]
    if not consumers:
        return False
    every_consumer_ignores_negative = all(
        _reads_negative_only_at_cfg_one(graph[node_title], input_name) for node_title, input_name in consumers
    )
    if not every_consumer_ignores_negative or _uses_cfg1_disabling_sampler(graph):
        return False

    for node_title, input_name in consumers:
        graph[node_title]["inputs"][input_name] = [POSITIVE_PROMPT_NODE, 0]
    del graph[NEGATIVE_PROMPT_NODE]
    logger.debug("Removed the negative prompt encode no sampler reads", rewired_inputs=len(consumers))
    return True


@dataclass(frozen=True)
class RemixImage:
    """An extra source image for a Stable Cascade remix, with its conditioning strength."""

    image: Any
    strength: float = 1.0


def insert_remix_image_chain(graph: GraphDict, extra_images: Sequence[RemixImage]) -> None:
    """Chain extra remix images into the Stable Cascade unCLIP conditioning.

    The primary source image occupies index 0 (``sc_image_loader``/``unclip_conditioning_0``
    in the remix pipeline), so extras start at index 1. Each image gets a loader, a CLIP
    vision encode, and an unCLIP conditioning node that ingests the previous conditioning;
    the last conditioning replaces the stage-C sampler's positive input.

    Args:
        graph: The pipeline graph to mutate.
        extra_images: The extra images, in chain order.
    """
    if not extra_images:
        return

    for image_index, extra in enumerate(extra_images):
        node_index = image_index + 1
        graph[f"sc_image_loader_{node_index}"] = {
            "inputs": {"image": extra.image, "upload": "image"},
            "class_type": "HordeImageLoader",
        }
        graph[f"clip_vision_encode_{node_index}"] = {
            "inputs": {
                "clip_vision": ["model_loader_stage_c", 3],
                "image": [f"sc_image_loader_{node_index}", 0],
                "crop": "center",
            },
            "class_type": "CLIPVisionEncode",
        }
        graph[f"unclip_conditioning_{node_index}"] = {
            "inputs": {
                "strength": extra.strength,
                "noise_augmentation": 0,
                # Each conditioning ingests the conditioning before it like a chain
                "conditioning": [f"unclip_conditioning_{node_index - 1}", 0],
                "clip_vision_output": [f"clip_vision_encode_{node_index}", 0],
            },
            "class_type": "unCLIPConditioning",
        }

    reconnect_input(graph, "sampler_stage_c.positive", f"unclip_conditioning_{len(extra_images)}")


SHUFFLE_CONTROL_TYPE = "shuffle"
"""The one control type whose detector is randomised, and so needs the request's seed."""

SHUFFLE_PREPROCESSOR_CLASS_TYPE = "ShufflePreprocessor"
"""The comfyui_controlnet_aux node class that exposes the content-shuffle detector's seed."""

_SHUFFLE_SEED_CEILING = 0xFFFFFFFFFFFFFFFF
"""The largest seed the shuffle preprocessor node accepts (its declared INT maximum)."""


def shuffle_preprocessor_seed(seed: int) -> int:
    """Return a non-zero shuffle-detector seed derived from a request seed.

    The detector treats a seed of 0 as "unseeded" and falls back to global numpy state, so a request
    that legitimately asked for seed 0 would shuffle differently on every run. Shifting into 1..max
    keeps every distinct request seed on its own picture while staying inside the node's declared range.

    Args:
        seed: The request's seed.

    Returns:
        int: A seed in ``1..0xFFFFFFFFFFFFFFFF``.
    """
    return (seed % _SHUFFLE_SEED_CEILING) + 1


def _route_through_shuffle_preprocessor(graph: GraphDict, *, seed: int) -> None:
    """Mutate the preprocessor node into the seeded content-shuffle detector.

    The AIO preprocessor node passes on only the inputs it declares, and a seed is not among them, so
    shuffle would run unseeded and give a different picture for the same request every time. The
    detector's own node class takes the seed, so the node becomes that class for shuffle alone; every
    other control type stays on the AIO path.

    Args:
        graph: The pipeline graph to mutate.
        seed: The request's seed.
    """
    preprocessor_node = graph.get("preprocessor")
    if preprocessor_node is None:
        logger.error("Controlnet preprocessor node missing from graph: control_type={}", SHUFFLE_CONTROL_TYPE)
        return

    preprocessor_node["class_type"] = SHUFFLE_PREPROCESSOR_CLASS_TYPE
    # The AIO node's preprocessor-by-name input has no counterpart on the detector's own node.
    preprocessor_node["inputs"].pop("preprocessor", None)
    preprocessor_node["inputs"]["seed"] = shuffle_preprocessor_seed(seed)


def configure_controlnet(
    graph: GraphDict,
    *,
    control_type: str,
    image_is_control: bool,
    return_control_map: bool,
    width: int,
    height: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Configure the controlnet model loader and preprocessor for a control type.

    Args:
        graph: The pipeline graph to mutate (the ``return_control_map`` rewire and, for shuffle, the
            swap to the seeded detector node).
        control_type: The horde control type (e.g. ``"canny"``).
        image_is_control: The source image already is the control map.
        return_control_map: Return the annotated control map instead of a generation.
        width: Requested generation width.
        height: Requested generation height.
        seed: The request's seed, used only by the randomised shuffle detector.

    Returns:
        dict[str, Any]: Dotted graph params to apply.
    """
    params: dict[str, Any] = {}

    model_name = CONTROLNET_MODEL_MAP.get(control_type)
    if not model_name:
        logger.error("Controlnet model not found: control_type={}", control_type)
    params["controlnet_model_loader.control_net_name"] = model_name

    aux_preprocessor = CONTROLNET_IMAGE_PREPROCESSOR_MAP.get(control_type)
    if not aux_preprocessor:
        logger.error("Controlnet preprocessor not found: control_type={}", control_type)

    # A preprocessor that needs an optional backend which is not installed never registered its
    # comfyui_controlnet_aux node, so letting the job proceed would fail with an obscure error deep in
    # graph execution. Fail fast here instead. A premade control map ("none") runs no preprocessor.
    if not image_is_control and aux_preprocessor in ONNXRUNTIME_GATED_PREPROCESSORS:
        ensure_feature_available(FEATURE_KIND.controlnet)

    if not image_is_control and control_type == SHUFFLE_CONTROL_TYPE:
        _route_through_shuffle_preprocessor(graph, seed=seed)
    else:
        # "none" makes the AIO_Preprocessor node pass the (already-control-map) image through
        params["preprocessor.preprocessor"] = "none" if image_is_control else aux_preprocessor

    # Run detection at the generation resolution (the aux node resamples internally)
    params["preprocessor.resolution"] = min(width, height)

    if return_control_map:
        reconnect_input(graph, "output_image.images", "preprocessor")

    return params


LAYERDIFFUSE_BASELINES = frozenset(
    {
        KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1,
        KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl,
    },
)
"""Baselines layerdiffuse (transparent generation) supports; SD2/SD3/Cascade are not."""


def apply_layerdiffuse(
    graph: GraphDict,
    *,
    baseline: KNOWN_IMAGE_GENERATION_BASELINE | None,
    hires_fix: bool,
) -> dict[str, Any]:
    """Route the diffusion and decode path through the layerdiffuse nodes for transparency.

    A transparent gen is basically a fancy lora, so ``model_loader.will_load_loras`` is set
    even when the baseline is unsupported (matching the legacy behavior of leaving the
    graph itself untouched in that case).

    Args:
        graph: The pipeline graph to mutate.
        baseline: The model's baseline; only SD1/SDXL are rewired.
        hires_fix: Whether the upscale sampler also needs the layerdiffuse model.

    Returns:
        dict[str, Any]: Dotted graph params to apply.
    """
    params: dict[str, Any] = {"model_loader.will_load_loras": True}

    if baseline not in LAYERDIFFUSE_BASELINES:
        return params

    reconnect_input(graph, "sampler.model", "layer_diffuse_apply")
    reconnect_input(graph, "layer_diffuse_apply.model", "model_loader")
    reconnect_input(graph, "output_image.images", "layer_diffuse_decode_rgba")
    reconnect_input(graph, "layer_diffuse_decode_rgba.images", "vae_decode")
    if hires_fix:
        reconnect_input(graph, "upscale_sampler.model", "layer_diffuse_apply")

    if baseline is KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1:
        params["layer_diffuse_apply.config"] = "SD15, Attention Injection, attn_sharing"
        params["layer_diffuse_decode_rgba.sd_version"] = "SD15"
    else:
        params["layer_diffuse_apply.config"] = "SDXL, Conv Injection"
        params["layer_diffuse_decode_rgba.sd_version"] = "SDXL"

    return params


def hires_fix_first_pass_resolution(
    baseline: KNOWN_IMAGE_GENERATION_BASELINE | None,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Compute the two-pass hires-fix resolutions.

    The requested resolution becomes the upscale *target*; the empty latent is shrunk to a
    baseline-appropriate first-pass resolution.

    Args:
        baseline: The model's baseline, which determines the first-pass sizing strategy.
        width: Requested (target) width.
        height: Requested (target) height.

    Returns:
        dict[str, Any]: Dotted graph params to apply.
    """
    params: dict[str, Any] = {
        "latent_upscale.width": width,
        "latent_upscale.height": height,
    }

    new_width, new_height = (None, None)
    if baseline is not None:
        if baseline is KNOWN_IMAGE_GENERATION_BASELINE.stable_cascade:
            new_width, new_height = ImageUtils.get_first_pass_image_resolution_max(width, height)
        elif baseline is KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_xl:
            new_width, new_height = ImageUtils.get_first_pass_image_resolution_sdxl(width, height)
        else:  # fall through case; only `stable_diffusion_1` at time of writing
            new_width, new_height = ImageUtils.get_first_pass_image_resolution_min(width, height)

    if new_width and new_height:
        params["empty_latent_image.width"] = new_width
        params["empty_latent_image.height"] = new_height
    else:
        # Reached when the model's baseline is unknown (e.g. a custom model not in the
        # reference). The 1024x1024 first pass is a deliberate fallback, not an error.
        logger.warning("Could not determine new image size for hires fix. Using 1024x1024.")
        params["empty_latent_image.width"] = 1024
        params["empty_latent_image.height"] = 1024

    return params


QR_MODULE_DRAWERS = frozenset(
    {"square", "gapped square", "circle", "rounded", "vertical bars", "horizontal bars"},
)


def qr_params_from_extra_texts(
    extra_texts: Sequence[dict[str, Any]],
    *,
    prompt: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Parse the qr_code workflow's ``extra_texts`` entries into dotted graph params.

    Args:
        extra_texts: ``{"text": ..., "reference": ...}`` entries from the payload.
        prompt: The generation prompt (fallback for the function layer prompt).
        width: Requested generation width.
        height: Requested generation height.

    Returns:
        dict[str, Any]: Dotted graph params to apply (offsets may be absent; see
        :func:`qr_layout_params`).
    """
    params: dict[str, Any] = {
        "qr_code_split.max_image_size": max(width, height),
        "qr_code_split.text": "https://haidra.net",
    }

    for text in extra_texts:
        if text["reference"] in ["qr_code", "qr_text"]:
            params["qr_code_split.text"] = text["text"]
        if text["reference"] == "protocol" and text["text"].lower() in ["https", "http"]:
            params["qr_code_split.protocol"] = text["text"].capitalize()
        if text["reference"] == "module_drawer" and text["text"].lower() in QR_MODULE_DRAWERS:
            params["qr_code_split.module_drawer"] = text["text"].capitalize()
        if text["reference"] == "function_layer_prompt":
            params["function_layer_prompt.text"] = text["text"]
        if text["reference"] == "x_offset" and text["text"].lstrip("-").isdigit():
            x_offset = int(text["text"])
            if x_offset < 0:
                x_offset = 10
            params["qr_flattened_composite.x"] = x_offset
        if text["reference"] == "y_offset" and text["text"].lstrip("-").isdigit():
            y_offset = int(text["text"])
            if y_offset < 0:
                y_offset = 10
            params["qr_flattened_composite.y"] = y_offset
        if text["reference"] == "qr_border" and text["text"].lstrip("-").isdigit():
            border = int(text["text"])
            if border < 0:
                border = 10
            params["qr_code_split.border"] = border

    if not params.get("qr_code_split.protocol"):
        params["qr_code_split.protocol"] = "None"
    if not params.get("function_layer_prompt.text"):
        params["function_layer_prompt.text"] = prompt

    return params


def qr_layout_params(
    *,
    width: int,
    height: int,
    qr_size: int,
    x_offset: int | None = None,
    y_offset: int | None = None,
) -> dict[str, Any]:
    """Place the QR code layers within the image, clamping requested offsets to fit.

    Args:
        width: Requested generation width.
        height: Requested generation height.
        qr_size: The rendered QR code size in pixels.
        x_offset: A requested x offset, if any (centered otherwise).
        y_offset: A requested y offset, if any (centered otherwise).

    Returns:
        dict[str, Any]: Dotted graph params positioning every QR composite layer.
    """
    if x_offset is None:
        x_offset = int((width / 2) - qr_size / 2)
        # I don't know why but through trial and error I've discovered that the QR codes
        # are more legible when they're placed in an offset which is a multiple of 64
        x_offset = x_offset - (x_offset % 64) if x_offset % 64 != 0 else x_offset
    if x_offset > int(width - qr_size):
        x_offset = int(width - qr_size) - 10

    if y_offset is None:
        y_offset = int((height / 2) - qr_size / 2)
        y_offset = y_offset - (y_offset % 64) if y_offset % 64 != 0 else y_offset
    if y_offset > int(height - qr_size):
        y_offset = int(height - qr_size) - 10

    return {
        "qr_flattened_composite.x": x_offset,
        "qr_flattened_composite.y": y_offset,
        "module_layer_composite.x": x_offset,
        "module_layer_composite.y": y_offset,
        "function_layer_composite.x": x_offset,
        "function_layer_composite.y": y_offset,
        "mask_composite.x": x_offset,
        "mask_composite.y": y_offset,
    }
