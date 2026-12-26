import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hordelib.comfy_horde import Comfy_Horde
from hordelib.horde import HordeLib
from hordelib.initialisation import _validate_comfyui_import_state


def _managed_package_paths(comfy_path: Path) -> frozenset[Path]:
    return frozenset({(comfy_path / "comfy").resolve()})


def test_checkout_sync_guard_rejects_preloaded_comfy_even_at_the_pinned_revision() -> None:
    pinned = "a" * 40
    comfy_path = Path("ComfyUI")

    with pytest.raises(RuntimeError, match="imported before hordelib.initialise"):
        _validate_comfyui_import_state(
            comfy_path,
            pinned,
            loaded=("comfy", "comfy.sync_guard_probe"),
            package_paths=_managed_package_paths(comfy_path),
            current_ref=pinned,
        )


def test_checkout_sync_guard_allows_an_unloaded_runtime() -> None:
    _validate_comfyui_import_state(
        Path("ComfyUI"),
        "a" * 40,
        loaded=(),
        package_paths=frozenset(),
        current_ref=None,
    )


def test_checkout_sync_guard_rejects_mixed_comfyui_revisions() -> None:
    old = "a" * 40
    pinned = "b" * 40
    comfy_path = Path("ComfyUI")
    with pytest.raises(RuntimeError, match="after ComfyUI has been imported") as exc_info:
        _validate_comfyui_import_state(
            comfy_path,
            pinned,
            loaded=("comfy", "comfy.sync_guard_probe"),
            package_paths=_managed_package_paths(comfy_path),
            current_ref=old,
        )

    assert old in str(exc_info.value)
    assert pinned in str(exc_info.value)
    assert "comfy.sync_guard_probe" in str(exc_info.value)


def test_checkout_sync_guard_rejects_a_plain_comfy_stub() -> None:
    pinned = "a" * 40

    with pytest.raises(RuntimeError, match="incompatible module named 'comfy'"):
        _validate_comfyui_import_state(
            Path("ComfyUI"),
            pinned,
            loaded=("comfy",),
            package_paths=frozenset(),
            current_ref=pinned,
        )


_FRESH_PROCESS_BOOT = """
import sys
import hordelib
hordelib.initialise(setup_logging=False, do_not_load_model_mangers=True, extra_comfyui_args=["--reserve-vram", "1.4"])
from hordelib.comfy_horde import Comfy_Horde
Comfy_Horde()
import nodes
print("LAYERDIFFUSE_NODE", "LayeredDiffusionDecode" in nodes.NODE_CLASS_MAPPINGS)
print("DIFFUSERS_IMPORTED", "diffusers" in sys.modules)
"""


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("diffusers") is None, reason="needs the optional 'layerdiffuse' extra")
def test_a_fresh_process_registers_the_transparency_nodes_without_importing_diffusers() -> None:
    """A process that has loaded every node has not imported diffusers, and the transparency nodes are registered.

    Importing diffusers takes several seconds, and only a transparent-image job uses it.
    The check runs in a separate process because any earlier transparent job in this session imports it.
    """
    env = dict(os.environ)
    env["TESTS_ONGOING"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS_BOOT],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    assert "LAYERDIFFUSE_NODE True" in completed.stdout
    assert "DIFFUSERS_IMPORTED False" in completed.stdout


def test_find_comfyui(init_horde):
    import execution

    assert hasattr(execution, "get_input_data")


def test_instantiation(hordelib_instance: HordeLib):
    assert isinstance(hordelib_instance.backend.comfy_horde, Comfy_Horde)


def test_path():  # XXX
    from hordelib.config_path import set_system_path

    set_system_path()
