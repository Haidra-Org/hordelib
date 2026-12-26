# test_horde_inference_krea2.py

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from hordelib.horde import HordeLib

from .testing_shared_functions import check_single_inference_image_similarity

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RESIDENT_ENCODE_PIN_RUNNER = _REPO_ROOT / "tests" / "resident_encode_pin_runner.py"
_RUNNER_TIMEOUT_SECONDS = 900


class TestHordeInferenceKrea2Turbo:
    @pytest.mark.default_krea2_turbo_model
    def test_krea2_turbo_text_to_image(
        self,
        hordelib_instance: HordeLib,
        krea2_turbo_base_model_name: str,
    ):
        data = {
            "sampler_name": "er_sde",
            "cfg_scale": 1,
            "denoising_strength": 1.0,
            "seed": 1413,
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
                'a cyberpunk text that says "Krea 2 Turbo Horde Engine" in neon lights, vibrant colors, '
                "futuristic cityscape background, high detail, digital art"
            ),
            "ddim_steps": 8,
            "n_iter": 1,
            "model": krea2_turbo_base_model_name,
        }
        pil_image = hordelib_instance.basic_inference_single_image(data).image
        assert pil_image is not None
        assert isinstance(pil_image, Image.Image)

        img_filename = "krea2_turbo_text_to_image.png"
        pil_image.save(f"images/{img_filename}", quality=100)

        assert check_single_inference_image_similarity(
            f"images_expected/{img_filename}",
            pil_image,
        )

    @pytest.mark.slow
    @pytest.mark.default_krea2_turbo_model
    def test_krea2_turbo_mapped_weights_are_not_pinned_beside_the_resident_model(
        self,
        hordelib_instance: HordeLib,
        krea2_turbo_base_model_name: str,
        tmp_path: Path,
    ):
        """Jobs that encode beside their resident diffusion model do not pin weights backed by a checkpoint mapping.

        On a card that cannot hold the encoder beside the diffusion model, ComfyUI leaves the encoder's weights
        off the device and calls ``pin_memory`` for each one. Pinning a weight that is still a view of the
        checkpoint mapping copies every page of the weight into private memory during the load.
        The jobs run in a separate process (see :mod:`tests.resident_encode_pin_runner`), since ComfyUI does
        not load an encoder beside a resident model under this session's settings.
        """
        from hordelib.comfy_horde import unload_all_models_vram

        # The runner needs the card. This session may still hold a model from an earlier test.
        unload_all_models_vram()

        result_path = tmp_path / "pin_result.json"
        spec_path = tmp_path / "pin_spec.json"
        spec_path.write_text(
            json.dumps({"model": krea2_turbo_base_model_name, "jobs": 3, "result_path": str(result_path)}),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["TESTS_ONGOING"] = "1"
        completed = subprocess.run(
            [sys.executable, str(_RESIDENT_ENCODE_PIN_RUNNER), str(spec_path)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=_RUNNER_TIMEOUT_SECONDS,
            check=False,
        )
        stdout_path = tmp_path / "pin_runner_stdout.log"
        stderr_path = tmp_path / "pin_runner_stderr.log"
        stdout_path.write_text(completed.stdout, encoding="utf-8")
        stderr_path.write_text(completed.stderr, encoding="utf-8")
        assert completed.returncode == 0, (
            f"The runner exited {completed.returncode}. Its stdout is at {stdout_path} and its stderr is at "
            f"{stderr_path}\n"
            f"--- tail of stderr ---\n{completed.stderr[-4000:]}"
        )

        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result["registered_mb"] and not result["declined_mb"]:
            pytest.skip("Every weight fitted on this card, so ComfyUI did not call pin_memory for any of them.")
        assert result["mapped_ranges"] > 0, (
            "The runner did not hold a checkpoint mapping, so the check did not cover any weight."
        )
        assert result["registered_mapped_mb"] == 0, (
            f"{result['registered_mapped_mb']} MB of weights backed by a checkpoint mapping were registered as "
            f"pinned host memory ({result})"
        )
