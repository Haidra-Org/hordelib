# test_horde_inference_z_image.py

import pytest
from PIL import Image

from hordelib.horde import HordeLib

from .testing_shared_functions import (
    check_single_inference_image_similarity,
    save_repeated_preview,
    wrap_edge_step_ratio,
)


class TestHordeInferenceZImageTurbo:
    @pytest.mark.default_z_image_turbo_model
    def test_z_image_turbo_text_to_image(
        self,
        hordelib_instance: HordeLib,
        z_image_turbo_base_model_name: str,
    ):
        data = {
            "sampler_name": "k_euler",
            "cfg_scale": 1,
            "denoising_strength": 1.0,
            "seed": 1886,
            "height": 1024,
            "width": 1024,
            "karras": False,
            "tiling": False,
            "hires_fix": False,
            "clip_skip": 1,
            "control_type": None,
            "image_is_control": False,
            "return_control_map": False,
            "prompt": (
                'a cyberpunk text that says "Z-Image Turbo Horde Engine" in neon lights, vibrant colors, '
                "futuristic cityscape background, high detail, digital art"
            ),
            "ddim_steps": 9,
            "n_iter": 1,
            "model": z_image_turbo_base_model_name,
        }
        pil_image = hordelib_instance.basic_inference_single_image(data).image
        assert pil_image is not None
        assert isinstance(pil_image, Image.Image)

        img_filename = "z_image_turbo_text_to_image.png"
        pil_image.save(f"images/{img_filename}", quality=100)

        assert check_single_inference_image_similarity(
            f"images_expected/{img_filename}",
            pil_image,
        )

    @pytest.mark.default_z_image_turbo_model
    def test_z_image_turbo_seamless_tiling(
        self,
        hordelib_instance: HordeLib,
        z_image_turbo_base_model_name: str,
    ):
        """A tiling request wraps a transformer model's output around both image edges.

        The step across each wrap-around edge is compared with the mean step between neighbouring
        pixels inside the image. A tiled image continues across the edge, so the two are equal. The
        same request without tiling is the control. Its opposite edges are unrelated, so the step
        across them is well above an interior step.
        """
        data = {
            "sampler_name": "k_euler",
            "cfg_scale": 1,
            "denoising_strength": 1.0,
            "seed": 1886,
            "height": 1024,
            "width": 1024,
            "karras": False,
            "hires_fix": False,
            "clip_skip": 1,
            "control_type": None,
            "image_is_control": False,
            "return_control_map": False,
            "prompt": (
                "a seamless repeating pattern of mossy cobblestones and small wildflowers, top-down, high detail"
            ),
            "ddim_steps": 9,
            "n_iter": 1,
            "model": z_image_turbo_base_model_name,
        }

        tiled_image = hordelib_instance.basic_inference_single_image({**data, "tiling": True}).image
        assert isinstance(tiled_image, Image.Image)
        tiled_image.save("images/z_image_turbo_seamless_tiling.png", quality=100)
        save_repeated_preview(tiled_image, "images/z_image_turbo_seamless_tiling_2x2.png")

        untiled_image = hordelib_instance.basic_inference_single_image({**data, "tiling": False}).image
        assert isinstance(untiled_image, Image.Image)

        tiled_ratio = wrap_edge_step_ratio(tiled_image)
        untiled_ratio = wrap_edge_step_ratio(untiled_image)
        print(f"wrap-edge step ratio: tiled={tiled_ratio:.2f} untiled={untiled_ratio:.2f}")

        assert tiled_ratio < 1.3, f"the tiled image has a seam at its wrap-around edges ({tiled_ratio:.2f})"
        assert untiled_ratio > 1.5, (
            f"the untiled control wraps almost as smoothly as a tiled image ({untiled_ratio:.2f}), so the "
            "check does not show that tiling was applied"
        )
