"""The image family's patch steps: context-dependent graph mutation, in legacy order.

Each step is gated on the payload/context facts that make it applicable, so the shared
:data:`IMAGE_PATCH_STEPS` sequence is safe on every image graph (a step that does not apply
is a no-op). New pipelines opt into exactly the steps they need; the established pipelines
share the full sequence, whose observable behavior is pinned by the snapshot corpus.
"""

from pathlib import Path
from typing import Any

from horde_model_reference.meta_consts import KNOWN_IMAGE_GENERATION_BASELINE, get_baseline_native_resolution
from loguru import logger
from pydantic import BaseModel, ConfigDict

from hordelib.pipeline.context import ModelContext
from hordelib.pipeline.definition import PatchStep
from hordelib.pipeline.families.image_gen.baselines import (
    FLUX_BASELINES,
    main_loader_file_type,
    resolve_clip_type,
    resolve_flow_shift,
    uses_native_seamless_tiling,
)
from hordelib.pipeline.graph import ComfyGraph
from hordelib.pipeline.patches import (
    RemixImage,
    apply_layerdiffuse,
    configure_controlnet,
    hires_fix_first_pass_resolution,
    insert_lora_chain,
    insert_model_sampling_shift,
    insert_remix_image_chain,
    insert_seamless_tiling,
    qr_layout_params,
    qr_params_from_extra_texts,
    rewire_cascade_img2img,
    rewire_img2img,
)
from hordelib.pipeline.payload import ImageGenPayload
from hordelib.utils.image_utils import ImageUtils

__all__ = [
    "IMAGE_PATCH_STEPS",
    "SplitComponentLoaderInputs",
    "apply_component_loaders",
    "apply_controlnet",
    "apply_hires_fix_resolution",
    "apply_img2img_rewire",
    "apply_layerdiffuse_transparency",
    "apply_flow_shift",
    "apply_lora_chain",
    "apply_main_model",
    "apply_cascade_stage_models",
    "apply_qr_layout",
    "apply_remix_chain",
    "apply_seamless_tiling",
    "apply_upscale_sampler_steps",
    "split_component_loader_inputs",
]

TEXT_ENCODER_FILE_PURPOSES = ("text_encoders", "text_encoder")
"""The ``file_purpose`` spellings the reference uses for a standalone text encoder."""

VAE_FILE_PURPOSE = "vae"
"""The ``file_purpose`` the reference uses for a standalone VAE."""


class SplitComponentLoaderInputs(BaseModel):
    """Represents the inputs given to a split-files graph's ``clip_loader`` and ``vae_loader`` for one model.

    A None field leaves that input at the graph's default.
    """

    model_config = ConfigDict(frozen=True)

    clip_name: str | None
    """The bare ``text_encoders`` file name from the model's record."""
    clip_type: str | None
    """The name of the comfy ``CLIPType`` used to load the encoder."""
    vae_name: str | None
    """The bare ``vae`` file name from the model's record."""


def split_component_loader_inputs(context: ModelContext) -> SplitComponentLoaderInputs:
    """Return the CLIP and VAE loader inputs given to a split-files graph for the model in *context*.

    The graph patch step and the preload's warm of the cached components both call this, so the keys built
    by the warm match the cache entries made by the run's loaders.
    """
    encoder_file = next(
        (context.extra_files[purpose] for purpose in TEXT_ENCODER_FILE_PURPOSES if purpose in context.extra_files),
        None,
    )
    vae_file = context.extra_files.get(VAE_FILE_PURPOSE)
    return SplitComponentLoaderInputs(
        clip_name=Path(encoder_file).name if encoder_file is not None else None,
        clip_type=resolve_clip_type(context.baseline, context.horde_model_name),
        vae_name=Path(vae_file).name if vae_file is not None else None,
    )


def apply_lora_chain(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Insert the resolved LoRA chain between the model loader and its consumers."""
    if context.resolved_loras:
        insert_lora_chain(graph.raw, context.resolved_loras, flux=context.baseline in FLUX_BASELINES)


def apply_flow_shift(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Insert the flow model's timestep shift node, at the payload's shift or its baseline's default.

    Runs after the LoRA chain so the shift is applied to the model the LoRAs produced, which is the
    order comfy's own flux workflows use.
    """
    node, shift = resolve_flow_shift(context.baseline, context.horde_model_name, payload.flow_shift)
    insert_model_sampling_shift(graph.raw, shift, node=node)


def apply_seamless_tiling(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Tile a transformer baseline with ComfyUI's seamless tiling nodes in place of the loader's tiling.

    The loader tiles by switching its components' convolutions to circular padding, which a transformer
    does not have. For a baseline supported by ComfyUI's node, the loader's tiling is turned off and the nodes
    are inserted after the LoRA chain and the shift node, so they wrap the model produced by both. Every
    other baseline keeps the loader's tiling.
    """
    if not payload.tiling or not uses_native_seamless_tiling(context.baseline):
        return
    graph.set_input("model_loader.seamless_tiling_enabled", False)
    insert_seamless_tiling(graph.raw, flux=context.baseline in FLUX_BASELINES)


def apply_component_loaders(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Point a split-files graph's CLIP and VAE loaders at the resolved model's own component files.

    The graphs carry one family member's filenames and CLIP type as defaults; the record's files and
    the model's resolved CLIP type are what it actually loads, which is what lets every model of a
    family share one graph however its components differ. The loader nodes take a bare filename
    resolved inside comfy's own component folder, not the ``../<folder>/`` path the manager reports.
    """
    updates: dict[str, Any] = {}
    loader_inputs = split_component_loader_inputs(context)

    if loader_inputs.clip_name is not None:
        updates["clip_loader.clip_name"] = loader_inputs.clip_name

    if loader_inputs.clip_type is not None:
        updates["clip_loader.type"] = loader_inputs.clip_type

    if loader_inputs.vae_name is not None:
        updates["vae_loader.vae_name"] = loader_inputs.vae_name

    graph.set_inputs(updates)


def apply_main_model(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Point the main model loader at the resolved checkpoint/diffusion-model file."""
    graph.set_inputs(
        {
            "model_loader.ckpt_name": context.main_file,
            "model_loader.model_name": context.main_file,
            "model_loader.horde_model_name": context.horde_model_name,
            "model_loader.will_load_loras": context.will_load_loras,
            # The preload reads the same helper, so a preloaded model is the cache entry this load hits.
            "model_loader.file_type": main_loader_file_type(context.baseline),
        },
    )


def apply_cascade_stage_models(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Point the Stable Cascade stage-b/stage-c loaders at their resolved files."""
    graph.set_inputs(
        {
            "model_loader_stage_c.ckpt_name": context.extra_files.get("stable_cascade_stage_c"),
            "model_loader_stage_c.model_name": context.extra_files.get("stable_cascade_stage_c"),
            "model_loader_stage_c.horde_model_name": context.horde_model_name,
            "model_loader_stage_c.file_type": "stable_cascade_stage_c",
            "model_loader_stage_c.will_load_loras": False,  # FIXME: Once we support loras for cascade
            "model_loader_stage_c.seamless_tiling_enabled": False,
            "model_loader_stage_b.ckpt_name": context.extra_files.get("stable_cascade_stage_b"),
            "model_loader_stage_b.model_name": context.extra_files.get("stable_cascade_stage_b"),
            "model_loader_stage_b.horde_model_name": context.horde_model_name,
            "model_loader_stage_b.file_type": "stable_cascade_stage_b",
            "model_loader_stage_b.will_load_loras": False,  # FIXME: Once we support loras for cascade
            "model_loader_stage_b.seamless_tiling_enabled": False,
        },
    )


def apply_hires_fix_resolution(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Shrink the first pass to a baseline-appropriate resolution when hires fix is on.

    Explicit first-pass dimensions on the payload take precedence over the baseline-derived
    recompute; they are set by callers that computed the two passes themselves.
    """
    if not payload.hires_fix:
        return
    if payload.hires_fix_first_pass_width is not None and payload.hires_fix_first_pass_height is not None:
        graph.set_inputs(
            {
                "latent_upscale.width": payload.width,
                "latent_upscale.height": payload.height,
                "empty_latent_image.width": payload.hires_fix_first_pass_width,
                "empty_latent_image.height": payload.hires_fix_first_pass_height,
            },
        )
        return
    graph.set_inputs(hires_fix_first_pass_resolution(context.baseline, payload.width, payload.height))


def apply_upscale_sampler_steps(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Compute the hires-fix second-pass step count from the model's native resolution.

    An explicit second-pass step count on the payload takes precedence over the recompute;
    it is set by callers that computed the two passes themselves.
    """
    if not graph.has_node("upscale_sampler"):
        return
    if payload.hires_fix_second_pass_steps is not None:
        graph.set_input("upscale_sampler.steps", payload.hires_fix_second_pass_steps)
        return
    native_resolution = get_baseline_native_resolution(context.baseline) if context.baseline is not None else None
    graph.set_input(
        "upscale_sampler.steps",
        ImageUtils.calc_upscale_sampler_steps(
            model_native_resolution=native_resolution,
            width=payload.width,
            height=payload.height,
            hires_fix_denoising_strength=payload.hires_fix_denoising_strength,
            ddim_steps=payload.ddim_steps,
        ),
    )


def apply_controlnet(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Configure the controlnet model/preprocessor pair for the requested control type."""
    if not payload.control_type:
        return
    controlnet_params = configure_controlnet(
        graph.raw,
        control_type=payload.control_type,
        image_is_control=payload.image_is_control,
        return_control_map=payload.return_control_map,
        width=payload.width,
        height=payload.height,
        seed=payload.seed,
    )
    graph.set_inputs(controlnet_params)
    logger.info(
        "controlnet.configured",
        model_name=controlnet_params["controlnet_model_loader.control_net_name"],
        # Shuffle names no preprocessor by name: its node is swapped for the seeded detector class.
        preprocessor=controlnet_params.get("preprocessor.preprocessor") or graph.raw["preprocessor"]["class_type"],
        return_control_map=payload.return_control_map,
        image_is_control=payload.image_is_control,
    )


def apply_img2img_rewire(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Feed the sampler from the VAE-encoded source image instead of the empty latent."""
    if payload.source_image is None:
        return
    # The rewires skip graphs lacking the relevant nodes, matching the legacy global attempt.
    if graph.has_node("image_loader"):
        rewire_img2img(graph.raw, flux=context.baseline in FLUX_BASELINES)
    if graph.has_node("sc_image_loader"):
        rewire_cascade_img2img(graph.raw)


def apply_remix_chain(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Chain the extra remix source images into the Stable Cascade unCLIP conditioning."""
    if payload.source_processing != "remix":
        return
    insert_remix_image_chain(
        graph.raw,
        [RemixImage(image=extra.image, strength=extra.strength) for extra in payload.extra_source_images],
    )


def apply_qr_layout(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Parse the qr_code workflow's extra_texts and lay out the QR composite layers."""
    if payload.workflow != "qr_code":
        return

    params = qr_params_from_extra_texts(
        [text.model_dump() for text in payload.extra_texts],
        prompt=payload.prompt,
        width=payload.width,
        height=payload.height,
    )

    try:
        # ComfyQR registers QRByModuleSizeSplitFunctionPatterns under this node id; the layout
        # must know the rendered QR size before placing the composite layers.
        from hordelib.comfy_horde import get_node_class

        test_qr = get_node_class("comfy-qr-by-module-split")()
        _, _, _, _, _, qr_size = test_qr.generate_qr(
            protocol=params.get("qr_code_split.protocol"),
            text=params["qr_code_split.text"],
            module_size=16,
            max_image_size=params["qr_code_split.max_image_size"],
            fill_hexcolor="#FFFFFF",
            back_hexcolor="#000000",
            error_correction="High",
            border=1,
            module_drawer="Square",
        )
    except RuntimeError as err:
        logger.error(err)
        params["qr_code_split.text"] = "This QR Code is too large for this image"
        qr_size = 624

    params.update(
        qr_layout_params(
            width=payload.width,
            height=payload.height,
            qr_size=qr_size,
            # Explicit 0 offsets fall back to centered placement, as they always have
            x_offset=params.get("qr_flattened_composite.x") or None,
            y_offset=params.get("qr_flattened_composite.y") or None,
        ),
    )
    if context.baseline is KNOWN_IMAGE_GENERATION_BASELINE.stable_diffusion_1:
        params["controlnet_qr_model_loader.control_net_name"] = "control_v1p_sd15_qrcode_monster_v2.safetensors"

    graph.set_inputs(params)
    logger.info(
        "qr.configured",
        qr_text=params["qr_code_split.text"],
        qr_size=qr_size,
        x_offset=params["qr_flattened_composite.x"],
        y_offset=params["qr_flattened_composite.y"],
    )


def apply_layerdiffuse_transparency(graph: ComfyGraph, payload: ImageGenPayload, context: ModelContext) -> None:
    """Route diffusion/decode through the layerdiffuse nodes for transparent generation."""
    if payload.transparent is not True:
        return
    graph.set_inputs(
        apply_layerdiffuse(graph.raw, baseline=context.baseline, hires_fix=payload.hires_fix is True),
    )


IMAGE_PATCH_STEPS: tuple[PatchStep[ImageGenPayload, ModelContext], ...] = (
    apply_lora_chain,
    apply_flow_shift,
    apply_seamless_tiling,
    apply_main_model,
    apply_component_loaders,
    apply_cascade_stage_models,
    apply_hires_fix_resolution,
    apply_upscale_sampler_steps,
    apply_controlnet,
    apply_img2img_rewire,
    apply_remix_chain,
    apply_qr_layout,
    apply_layerdiffuse_transparency,
)
"""The shared step sequence, in the exact order of the legacy ``_final_pipeline_adjustments``."""
