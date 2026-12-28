"""Pins the ComfyUI internals hordelib's bridge couples to, against the pinned checkout.

The bridge (``hordelib/comfy_horde.py`` and ``hordelib/execution/``) relies on a small set of
ComfyUI behaviors that are not covered by any formal API contract: the ``PromptExecutor``
result attributes, the event labels delivered through the duck-typed server's ``send_sync``,
the ``validate_prompt`` tuple shape, the signatures the monkeypatches wrap, and the
``folder_paths`` surface. When a ComfyUI version bump changes any of these, this module is
what fails first, with a named assertion instead of a silent behavior change deep inside a
GPU run.

Everything here runs on CPU; the mini-execution round trip uses ``EmptyImage`` feeding
``HordeImageOutput``, so it exercises the full executor path without loading any model.
"""

import ast
import asyncio
import functools
import gc
import inspect
import io
import re
import textwrap
import weakref
from pathlib import Path
from typing import Any

import pytest

from hordelib.comfy_horde import Comfy_Horde

_KNOWN_EVENT_LABELS = {
    "execution_start",
    "execution_cached",
    "executing",
    "executed",
    "progress_state",
    "execution_error",
    "execution_interrupted",
    "execution_success",
}
"""Every event label ComfyUI's execution path can deliver to the server's ``send_sync``.

A label outside this set means ComfyUI grew a new event channel the bridge does not know
about; extend the typed event layer (``hordelib.execution.comfy_events``) before extending
this set.
"""

_EXPECTED_SERVER_SURFACE = frozenset(
    {"client_id", "last_node_id", "last_prompt_id", "sockets_metadata", "send_sync", "queue_updated"},
)
"""The complete server surface ComfyUI's executor touches when running headless.

``client_id`` is read and written (``execute_async`` assigns it from ``extra_data``),
``last_node_id`` is written per node, ``send_sync`` receives every event, and
``sockets_metadata`` is read only when preview images are enabled (defined defensively).
``queue_updated`` completes ComfyUI's declared ``ExecutionServer`` protocol and is a no-op in
the headless bridge because it has no externally observed prompt queue.
"""


class _UnexpectedServerAccessError(AssertionError):
    """ComfyUI touched a server attribute outside the pinned headless surface."""


class _StrictRecordingServer:
    """A duck-typed PromptServer stand-in exposing exactly the pinned headless surface.

    Any attribute access outside ``_EXPECTED_SERVER_SURFACE`` raises, so growth in the
    surface ComfyUI expects from its server object is discovered here rather than as an
    AttributeError mid-run in production.
    """

    def __init__(self) -> None:
        self.client_id: str | None = None
        self.last_node_id: str | None = None
        self.last_prompt_id: str | None = None
        self.sockets_metadata: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any], str | None]] = []

    def send_sync(self, label: str, event_payload: dict[str, Any], sid: str | None = None) -> None:
        """Record an event delivered by the executor."""
        self.events.append((label, event_payload, sid))

    def queue_updated(self) -> None:
        """Satisfy the formal server protocol; mini execution owns no prompt queue."""

    def __getattr__(self, name: str) -> Any:
        raise _UnexpectedServerAccessError(
            f"ComfyUI accessed server attribute {name!r}, which is outside the pinned headless "
            f"server surface {sorted(_EXPECTED_SERVER_SURFACE)}. The executor's server contract has "
            "grown; extend the hordelib server shim (and this pin) deliberately.",
        )


_FAILING_NODE_CLASS_TYPE = "HordeDriftTestFailingNode"
_COUNTING_NODE_CLASS_TYPE = "HordeDriftTestCountingNode"
_RECORDING_NODE_CLASS_TYPE = "HordeDriftTestRecordingImage"


class _FailingOutputNode:
    """An output node whose execution always raises, to pin the error-path payload shape."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # ComfyUI node contract requires this exact name
        """Return the ComfyUI input schema: a single required IMAGE input."""
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES: tuple = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def run(self, images: Any) -> dict[str, Any]:
        """Raise unconditionally so the executor takes its error path."""
        raise RuntimeError("drift-test deliberate failure")


class _CountingOutputNode:
    """Emit a run counter so a cross-generation cache hit is directly observable."""

    execution_count: int = 0

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # ComfyUI node contract requires this exact name
        """Return the ComfyUI input schema: a single required IMAGE input."""
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES: tuple = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def run(self, images: Any) -> dict[str, Any]:
        """Return bytes identifying how many times this node has actually executed."""
        type(self).execution_count += 1
        run_bytes = f"run-{type(self).execution_count}".encode()
        return {"ui": {"images": [{"imagedata": io.BytesIO(run_bytes), "type": "PNG"}]}}


class _RecordingImageNode:
    """Emit a fresh image tensor and keep only a weak reference to it, so a test can see when it is freed."""

    produced: list[weakref.ref] = []

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # ComfyUI node contract requires this exact name
        """Return the ComfyUI input schema: one seed, so each run's graph is a distinct prompt."""
        return {"required": {"seed": ("INT", {"default": 0, "min": 0, "max": 1 << 30})}}

    RETURN_TYPES: tuple = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "image"

    def run(self, seed: int) -> tuple:
        """Return a small image tensor and record a weak reference to it."""
        import torch

        image = torch.full((1, 8, 8, 3), float(seed % 2))
        type(self).produced.append(weakref.ref(image))
        return (image,)


def _recording_graph(seed: int) -> dict[str, Any]:
    """Create a CPU-only graph whose intermediate image is produced by the recording node."""
    return {
        "recorded_image": {
            "class_type": _RECORDING_NODE_CLASS_TYPE,
            "inputs": {"seed": seed},
        },
        "output_image": {
            "class_type": "HordeImageOutput",
            "inputs": {"images": ["recorded_image", 0]},
        },
    }


@pytest.fixture(scope="module")
def comfy_bridge(init_horde: None) -> Comfy_Horde:
    """A constructed bridge, ensuring custom nodes (HordeImageOutput) are registered."""
    return Comfy_Horde()


@pytest.mark.parametrize("flag", ["--enable-assets", "--enable-asset-hashing"])
def test_headless_import_rejects_asset_lifecycle_flags(flag: str) -> None:
    """Do not silently construct an enabled manager without ComfyUI's app lifecycle."""
    from hordelib.comfy_horde import do_comfy_import

    with pytest.raises(ValueError, match="asset subsystem"):
        do_comfy_import(extra_comfyui_args=[flag])


def test_headless_import_drops_the_directml_flag_before_comfy_parses_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """ComfyUI's parser exits on the flag, so it is removed from both argument sources with a warning.

    The asset flag stops the import before ComfyUI is imported a second time, and its error lists the
    arguments that were about to be passed on.
    """
    import sys

    from hordelib.comfy_horde import do_comfy_import

    monkeypatch.setattr(sys, "argv", ["prog", "--directml=1"])
    with (
        pytest.warns(DeprecationWarning, match="DirectML is deprecated"),
        pytest.raises(ValueError, match="asset subsystem") as raised,
    ):
        do_comfy_import(extra_comfyui_args=["--directml", "0", "--enable-assets"])

    assert sys.argv == ["prog"]
    assert "directml" not in str(raised.value)


def _mini_graph(output_class_type: str = "HordeImageOutput") -> dict[str, Any]:
    """Create a CPU-only API-format graph: EmptyImage feeding a single output node."""
    return {
        "empty_image": {
            "class_type": "EmptyImage",
            "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0},
        },
        "output_image": {
            "class_type": output_class_type,
            "inputs": {"images": ["empty_image", 0]},
        },
    }


def _build_executor(server: _StrictRecordingServer) -> Any:
    """Create a real PromptExecutor around the strict fake server, mirroring _get_executor."""
    import execution

    return execution.PromptExecutor(
        server,
        cache_type=execution.CacheType.CLASSIC,
        cache_args={"lru": 0, "ram": 0.0, "ram_inactive": 0.0},
    )


def _validate(graph: dict[str, Any]) -> tuple:
    """Run ComfyUI's async validate_prompt the same way the bridge does."""
    from execution import validate_prompt

    return asyncio.run(validate_prompt(1, graph, None))


class TestMiniExecutionRoundTrip:
    """The full executor path on CPU: validation shape, results, events, server surface."""

    def test_success_path_contract(self, comfy_bridge: Comfy_Horde) -> None:
        graph = _mini_graph()

        valid = _validate(graph)
        assert isinstance(valid, tuple)
        assert len(valid) == 4, "validate_prompt no longer returns a 4-tuple"
        is_valid, error, output_node_ids, node_errors = valid
        assert is_valid is True, f"mini graph failed validation: {error}"
        assert error is None
        assert output_node_ids == ["output_image"]
        assert isinstance(node_errors, dict)

        server = _StrictRecordingServer()
        executor = _build_executor(server)
        run = executor.execute(graph, "drift-test-prompt", {"client_id": "drift-test-client"}, output_node_ids)

        # The executor's post-run attributes are the bridge's output-retrieval channel.
        assert run.success is True
        assert isinstance(run.status_messages, list)
        history_result = getattr(run, "history_result", None)
        assert history_result is not None, "PromptExecutor.history_result was not assigned after execute()"
        assert set(history_result) >= {"outputs", "meta"}

        output_ui = history_result["outputs"]["output_image"]
        image_entries = output_ui["images"]
        assert len(image_entries) == 1
        first_entry = image_entries[0]
        assert isinstance(first_entry["imagedata"], io.BytesIO), (
            "HordeImageOutput ui entries no longer carry an in-memory BytesIO; the file-less "
            "output contract has drifted (check register_executed_outputs behavior too)"
        )
        assert first_entry["type"] == "PNG"
        assert first_entry["imagedata"].getvalue().startswith(b"\x89PNG")

        assert "output_image" in history_result["meta"]

        observed_labels = {label for label, _, _ in server.events}
        unknown_labels = observed_labels - _KNOWN_EVENT_LABELS
        assert not unknown_labels, (
            f"ComfyUI emitted event label(s) {sorted(unknown_labels)} the bridge does not know about"
        )

        # Every event ComfyUI actually emitted must parse into a typed model, not UnknownEvent.
        from hordelib.execution.comfy_events import UnknownEvent, parse_event

        for event_label, event_data, _ in server.events:
            parsed = parse_event(event_label, event_data)
            assert not isinstance(parsed, UnknownEvent), (
                f"live event {event_label!r} fell through typed parsing: {event_data}"
            )
        assert "execution_start" in observed_labels
        assert "execution_success" in observed_labels
        assert "executed" in observed_labels

        # execute_async assigns client_id from extra_data; the executor nulls last_node_id at the end.
        assert server.client_id == "drift-test-client"
        assert server.last_node_id is None

    def test_headless_executor_explicitly_disables_comfy_assets(self, comfy_bridge: Comfy_Horde) -> None:
        """The bridge does not claim an asset lifecycle or database it never starts."""
        executor = comfy_bridge._get_executor()

        assert executor.asset_manager.enabled is False
        assert type(executor.asset_manager).__name__ == "NoAssets"
        assert executor.caches.outputs.enable_providers is False

    def test_disabled_assets_do_not_duplicate_output_containers(self, comfy_bridge: Comfy_Horde) -> None:
        """Cached wrappers isolate metadata while their artifact payloads retain identity."""
        import execution
        from comfy_execution.asset_enrichment import register_cached_outputs

        executor = comfy_bridge._get_executor()
        output_ui = {"images": [{"imagedata": io.BytesIO(b"output"), "type": "PNG"}]}
        cached_ui = {"meta": {"node_id": "output"}, "output": output_ui}

        assert execution.register_executed_outputs(output_ui, "prompt", executor.asset_manager) is output_ui
        replay_ui = register_cached_outputs(cached_ui, "prompt", executor.asset_manager)
        assert replay_ui == cached_ui
        assert replay_ui is not cached_ui
        assert replay_ui["output"] is output_ui
        assert register_cached_outputs(None, "prompt", executor.asset_manager) is None

    def test_generations_return_distinct_artifact_buffers(self, comfy_bridge: Comfy_Horde) -> None:
        """A later run must never return an artifact object retained by an earlier run."""
        first_buffer = comfy_bridge.run_pipeline(_mini_graph(), {})[0]["imagedata"]
        second_buffer = comfy_bridge.run_pipeline(_mini_graph(), {})[0]["imagedata"]

        assert isinstance(first_buffer, io.BytesIO)
        assert isinstance(second_buffer, io.BytesIO)
        assert first_buffer is not second_buffer
        assert first_buffer.getvalue() == second_buffer.getvalue()

        first_buffer.seek(0)
        first_buffer.write(b"changed")
        assert second_buffer.getvalue().startswith(b"\x89PNG")

    def test_identical_generations_execute_again_instead_of_reusing_output(self, comfy_bridge: Comfy_Horde) -> None:
        """Prove an identical graph executes its output node once in each generation."""
        import execution

        _CountingOutputNode.execution_count = 0
        execution.nodes.NODE_CLASS_MAPPINGS[_COUNTING_NODE_CLASS_TYPE] = _CountingOutputNode
        try:
            graph = _mini_graph(output_class_type=_COUNTING_NODE_CLASS_TYPE)
            first_buffer = comfy_bridge.run_pipeline(graph, {})[0]["imagedata"]
            second_buffer = comfy_bridge.run_pipeline(graph, {})[0]["imagedata"]

            assert _CountingOutputNode.execution_count == 2
            assert first_buffer.getvalue() == b"run-1"
            assert second_buffer.getvalue() == b"run-2"
        finally:
            execution.nodes.NODE_CLASS_MAPPINGS.pop(_COUNTING_NODE_CLASS_TYPE, None)

    def test_external_cache_providers_are_rejected(self, comfy_bridge: Comfy_Horde) -> None:
        """Reject the only ComfyUI cache mechanism whose lifetime exceeds one executor."""
        from comfy_execution.cache_provider import register_cache_provider, unregister_cache_provider

        provider = object()
        register_cache_provider(provider)
        try:
            with pytest.raises(RuntimeError, match="across generation boundaries"):
                comfy_bridge._get_executor()
        finally:
            unregister_cache_provider(provider)

    def test_error_path_contract(self, comfy_bridge: Comfy_Horde) -> None:
        import execution

        execution.nodes.NODE_CLASS_MAPPINGS[_FAILING_NODE_CLASS_TYPE] = _FailingOutputNode
        try:
            graph = _mini_graph(output_class_type=_FAILING_NODE_CLASS_TYPE)
            valid = _validate(graph)
            assert valid[0] is True, f"failing-node graph should validate cleanly: {valid[1]}"

            server = _StrictRecordingServer()
            executor = _build_executor(server)
            run = executor.execute(graph, "drift-test-error-prompt", {"client_id": "drift-test-client"}, valid[2])

            assert run.success is False

            error_messages = [data for label, data, _ in server.events if label == "execution_error"]
            assert len(error_messages) == 1, "expected exactly one execution_error event"
            error_payload = error_messages[0]
            expected_error_keys = {
                "prompt_id",
                "node_id",
                "node_type",
                "executed",
                "exception_message",
                "exception_type",
                "traceback",
                "current_inputs",
                "current_outputs",
            }
            assert expected_error_keys <= set(error_payload), (
                f"execution_error payload lost key(s): {sorted(expected_error_keys - set(error_payload))}"
            )
            assert error_payload["node_id"] == "output_image"
            assert error_payload["node_type"] == _FAILING_NODE_CLASS_TYPE
            assert "drift-test deliberate failure" in error_payload["exception_message"]

            # history_result is still assigned on the handled-error path (the loop break falls
            # through to the assignment); the failed output node simply has no entry.
            history_result = getattr(run, "history_result", None)
            assert history_result is not None
            assert "output_image" not in history_result["outputs"]

            # status_messages carries the same error payload for post-run retrieval.
            status_error_events = [data for event, data in run.status_messages if event == "execution_error"]
            assert len(status_error_events) == 1
        finally:
            execution.nodes.NODE_CLASS_MAPPINGS.pop(_FAILING_NODE_CLASS_TYPE, None)

    def test_bridge_run_pipeline_round_trip(self, comfy_bridge: Comfy_Horde) -> None:
        """The full bridge path (validate, execute, history_result collection) on CPU."""
        results = comfy_bridge.run_pipeline(_mini_graph(), {})

        assert len(results) == 1
        entry = results[0]
        assert entry["source_node"] == "output_image"
        assert entry["type"] == "PNG"
        assert isinstance(entry["imagedata"], io.BytesIO)
        assert entry["imagedata"].getvalue().startswith(b"\x89PNG")

    def test_bridge_run_pipeline_error_raises_with_typed_summary(self, comfy_bridge: Comfy_Horde) -> None:
        """A failing node surfaces as the historical RuntimeError, now carrying error context."""
        import execution

        execution.nodes.NODE_CLASS_MAPPINGS[_FAILING_NODE_CLASS_TYPE] = _FailingOutputNode
        try:
            with pytest.raises(RuntimeError, match="Pipeline failed to run") as raised:
                comfy_bridge.run_pipeline(_mini_graph(output_class_type=_FAILING_NODE_CLASS_TYPE), {})
            assert "drift-test deliberate failure" in str(raised.value)
            assert "output_image" in str(raised.value)
        finally:
            execution.nodes.NODE_CLASS_MAPPINGS.pop(_FAILING_NODE_CLASS_TYPE, None)

    def test_cached_output_history_is_independent_of_client_id(self, comfy_bridge: Comfy_Horde) -> None:
        """Cached UI enters history without a client; only event delivery needs one.

        ComfyUI moved this seam from ``execution._send_cached_ui`` to asset enrichment when cached
        outputs gained per-run asset registration. The new ordering is materially better for the
        headless bridge: history collection no longer depends on pretending to be a web client.
        """
        import execution
        from comfy_execution.asset_enrichment import emit_cached_output

        signature = inspect.signature(emit_cached_output)
        assert list(signature.parameters) == [
            "server",
            "node_id",
            "meta",
            "cached",
            "prompt_id",
            "ui_outputs",
            "asset_manager",
        ]

        class _DisabledAssetManager:
            enabled = False

        writer_meta = {"node_id": "writer", "display_node": "writer", "parent_node": None, "real_node_id": "writer"}
        output_ui = {"images": [{"imagedata": io.BytesIO(b"cached output"), "type": "PNG"}]}
        cached_ui = {"meta": writer_meta.copy(), "output": output_ui}
        cached = execution.CacheEntry(ui=cached_ui, outputs=[])
        server = _StrictRecordingServer()
        ui_outputs: dict[str, Any] = {}

        first_meta = {"node_id": "cached", "display_node": "display-1", "parent_node": None, "real_node_id": "cached"}
        emit_cached_output(server, "cached", first_meta, cached, "prompt", ui_outputs, _DisabledAssetManager())

        assert ui_outputs == {"cached": {"meta": first_meta, "output": output_ui}}
        assert server.events == [], "a client-less cached replay must not emit a websocket event"

        server.client_id = "drift-test-client"
        second_meta = {
            "node_id": "cached-2",
            "display_node": "display-2",
            "parent_node": None,
            "real_node_id": "cached-2",
        }
        emit_cached_output(server, "cached-2", second_meta, cached, "prompt", ui_outputs, _DisabledAssetManager())
        assert ui_outputs == {
            "cached": {"meta": first_meta, "output": output_ui},
            "cached-2": {"meta": second_meta, "output": output_ui},
        }
        assert cached_ui["meta"] == writer_meta, "cached replay must preserve the cache writer's metadata"
        assert ui_outputs["cached"] is not cached_ui
        assert ui_outputs["cached-2"] is not cached_ui
        assert ui_outputs["cached"] is not ui_outputs["cached-2"]
        assert ui_outputs["cached"]["output"] is output_ui
        assert ui_outputs["cached-2"]["output"] is output_ui
        assert server.events == [
            (
                "executed",
                {"node": "cached-2", "display_node": "display-2", "output": output_ui, "prompt_id": "prompt"},
                "drift-test-client",
            )
        ], (
            "emit_cached_output no longer separates history collection from client-addressed event delivery; "
            "re-verify cached results in the headless executor"
        )


_CAST_BUFFER_STUB_NODE_CLASS_TYPE = "HordeDriftTestCastBufferStub"
_CAST_BUFFER_PROBE_NODE_CLASS_TYPE = "HordeDriftTestCastBufferProbe"


class _CastBufferStubNode:
    """Leave a stream cast buffer behind, as a node that streamed an offloaded weight does."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # ComfyUI node contract requires this exact name
        """Return an empty ComfyUI input schema."""
        return {"required": {}}

    RETURN_TYPES: tuple = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "image"

    def run(self) -> tuple:
        """Store a buffer in ComfyUI's stream cast buffers and return a small image."""
        import comfy.model_management
        import torch

        comfy.model_management.STREAM_CAST_BUFFERS[None] = torch.empty(1024, dtype=torch.int8)
        return (torch.zeros((1, 8, 8, 3)),)


class _CastBufferProbeNode:
    """Record how many stream cast buffers are held when the next node starts."""

    held_at_start: list[int] = []

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # ComfyUI node contract requires this exact name
        """Return the ComfyUI input schema: a single required IMAGE input."""
        return {"required": {"images": ("IMAGE",)}}

    RETURN_TYPES: tuple = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def run(self, images: Any) -> dict[str, Any]:
        """Record the held buffer count and return an empty UI payload."""
        import comfy.model_management

        type(self).held_at_start.append(len(comfy.model_management.STREAM_CAST_BUFFERS))
        return {"ui": {}}


class TestCastBufferRelease:
    """hordelib releases ComfyUI's stream cast buffers after each node, as ComfyUI's loop does under aimdo."""

    def test_the_node_loop_calls_get_output_data_as_a_module_global(self, init_horde: None) -> None:
        """The per-node patch reaches the loop only while ``execute`` looks the function up on the module."""
        import execution

        # hordelib's instrumentation replaces ``execution.execute`` with a wrapper, so read the loop from the
        # module source.
        module_source = inspect.getsource(execution)
        execute_node = next(
            node
            for node in ast.parse(module_source).body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "execute"
        )
        source = ast.get_source_segment(module_source, execute_node) or ""
        assert "await get_output_data(" in source, (
            "execution.execute no longer awaits the module-level get_output_data, "
            "so re-verify the cast-buffer release patch seam"
        )
        assert "comfy.memory_management.aimdo_enabled" in source and "reset_cast_buffers()" in source, (
            "execution.execute no longer resets the cast buffers under aimdo, "
            "so re-verify whether ComfyUI or hordelib performs the per-node reset"
        )

    def test_cast_buffers_are_released_before_the_next_node_runs(self, comfy_bridge: Comfy_Horde) -> None:
        """A buffer left by one node is gone when the next node starts and after the run."""
        import comfy.memory_management
        import comfy.model_management
        import execution

        assert comfy.memory_management.aimdo_enabled is False
        _CastBufferProbeNode.held_at_start = []
        execution.nodes.NODE_CLASS_MAPPINGS[_CAST_BUFFER_STUB_NODE_CLASS_TYPE] = _CastBufferStubNode
        execution.nodes.NODE_CLASS_MAPPINGS[_CAST_BUFFER_PROBE_NODE_CLASS_TYPE] = _CastBufferProbeNode
        graph = {
            "stub": {"class_type": _CAST_BUFFER_STUB_NODE_CLASS_TYPE, "inputs": {}},
            "probe": {"class_type": _CAST_BUFFER_PROBE_NODE_CLASS_TYPE, "inputs": {"images": ["stub", 0]}},
        }
        try:
            server = _StrictRecordingServer()
            executor = _build_executor(server)
            run = executor.execute(graph, "cast-buffer-prompt", {"client_id": "drift-test-client"}, ["probe"])

            assert run.success is True
            assert _CastBufferProbeNode.held_at_start == [0]
            assert comfy.model_management.STREAM_CAST_BUFFERS == {}
        finally:
            comfy.model_management.STREAM_CAST_BUFFERS.clear()
            execution.nodes.NODE_CLASS_MAPPINGS.pop(_CAST_BUFFER_STUB_NODE_CLASS_TYPE, None)
            execution.nodes.NODE_CLASS_MAPPINGS.pop(_CAST_BUFFER_PROBE_NODE_CLASS_TYPE, None)

    @pytest.mark.parametrize(
        ("aimdo_enabled", "buffer_held", "expected_resets"),
        [(False, True, 1), (False, False, 0), (True, True, 0)],
    )
    def test_the_patch_resets_only_when_aimdo_is_off_and_a_buffer_is_held(
        self,
        init_horde: None,
        monkeypatch: pytest.MonkeyPatch,
        aimdo_enabled: bool,
        buffer_held: bool,
        expected_resets: int,
    ) -> None:
        """Under aimdo ComfyUI's loop performs the reset, and a node that did not stream does not hold a buffer.

        The reset synchronises the device and empties the allocator cache, so the patch runs it only when a
        streamed cast left a buffer behind.
        """
        import comfy.memory_management
        import comfy.model_management
        import execution

        from hordelib.execution import comfy_patches

        resets: list[None] = []
        node_result = object()

        async def _original_get_output_data(*args: Any, **kwargs: Any) -> object:
            return node_result

        monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", aimdo_enabled)
        monkeypatch.setattr(comfy.model_management, "reset_cast_buffers", lambda: resets.append(None))
        monkeypatch.setitem(comfy_patches._originals, "get_output_data", _original_get_output_data)
        if buffer_held:
            monkeypatch.setitem(comfy.model_management.STREAM_CAST_BUFFERS, object(), object())

        assert execution.get_output_data is comfy_patches._get_output_data_releasing_cast_buffers
        result = asyncio.run(execution.get_output_data("prompt", "node", object(), {}))

        assert result is node_result
        assert len(resets) == expected_resets


class TestV3CanaryNode:
    """Proves the comfy_api V3 extension path works in hordelib's headless embedding.

    hordelib policy: new nodes (especially new modalities) are written V3; the existing
    classic nodes stay classic. This canary run is what that policy rests on.
    """

    def test_v3_node_registered_via_comfy_entrypoint(self, comfy_bridge: Comfy_Horde) -> None:
        import execution

        assert "HordeV3CanaryOutput" in execution.nodes.NODE_CLASS_MAPPINGS, (
            "the V3 canary did not register; ComfyUI's comfy_entrypoint/ComfyExtension "
            "custom-node path no longer works headless"
        )

    def test_v3_output_node_round_trip(self, comfy_bridge: Comfy_Horde) -> None:
        """A V3 output node executes headless and honors the BytesIO ui-entry contract."""
        results = comfy_bridge.run_pipeline(_mini_graph(output_class_type="HordeV3CanaryOutput"), {})

        assert len(results) == 1
        entry = results[0]
        assert entry["source_node"] == "output_image"
        assert entry["type"] == "PNG"
        assert isinstance(entry["imagedata"], io.BytesIO)
        assert entry["imagedata"].getvalue().startswith(b"\x89PNG")


class TestProgressLifecyclePins:
    """Why the bridge keeps the global progress hook instead of the ProgressRegistry."""

    def test_a_progress_registry_and_its_handlers_live_for_one_prompt(self, init_horde: None) -> None:
        from comfy_execution import progress
        from comfy_execution.graph import DynamicPrompt

        progress.reset_progress_state("drift-test", DynamicPrompt({}), "drift-test-client")
        try:
            registry = progress.progress_registries["drift-test"]
            assert registry.client_id == "drift-test-client"
            progress.activate_progress_state("drift-test")
            assert progress.get_progress_state() is registry
            handler = progress.CLIProgressHandler()
            progress.add_progress_handler(handler)
            assert handler.name in registry.handlers
        finally:
            progress.clear_progress_state("drift-test")

        assert "drift-test" not in progress.progress_registries
        assert progress.get_progress_state() is not registry, (
            "a prompt's ProgressRegistry now outlives the prompt. The ProgressRegistry may have become "
            "a viable persistent coupling point (revisit the global-hook decision)"
        )

    def test_global_progress_hook_seam_exists(self, init_horde: None) -> None:
        import comfy.utils

        assert callable(comfy.utils.set_progress_bar_global_hook)
        hook_params = list(inspect.signature(comfy.utils.set_progress_bar_global_hook).parameters)
        assert len(hook_params) == 1


def test_model_management_is_loaded_under_one_name(comfy_bridge: Comfy_Horde) -> None:
    """ComfyUI's ``model_management`` is loaded once, as ``comfy.model_management``.

    ``comfy/`` is on ``sys.path`` for ComfyUI's flat imports, so a node's bare ``import model_management``
    runs the module body a second time. The copy has a separate loaded-model list and separate device and
    pinned-memory state, and hordelib's patches do not apply to it.
    """
    import sys

    import comfy.model_management

    assert "model_management" not in sys.modules
    assert sys.modules["comfy.model_management"] is comfy.model_management


class TestMonkeypatchSignaturePins:
    """The comfy signatures hordelib's policy monkeypatches wrap (see comfy_patches.py)."""

    def test_load_models_gpu_accepts_force_full_load(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_load_models_gpu = _originals.get("load_models_gpu")
        assert original_load_models_gpu is not None, "load_models_gpu monkeypatch was never installed"
        parameters = inspect.signature(original_load_models_gpu).parameters
        assert "force_full_load" in parameters
        assert "memory_required" in parameters

    def test_free_memory_accepts_positional_amount_and_device(self, init_horde: None) -> None:
        # Inspect the pristine handle the bridge captured at import time; the module attribute
        # is later wrapped by logfire instrumentation into an opaque (*args, **kwargs) signature.
        from hordelib import comfy_horde

        parameters = list(inspect.signature(comfy_horde._comfy_free_memory).parameters)
        assert parameters[:2] == ["memory_required", "device"]

    def test_free_memory_takes_the_models_to_keep_third(self, init_horde: None) -> None:
        """``_free_memory_capped`` adds the job's diffusion model to ``keep_loaded``, by position or keyword."""
        from hordelib import comfy_horde

        parameters = list(inspect.signature(comfy_horde._comfy_free_memory).parameters)
        assert parameters[:3] == ["memory_required", "device", "keep_loaded"]

    def test_load_models_gpu_frees_through_the_module_global_at_most_twice(self, init_horde: None) -> None:
        """The text-encoder cap swaps ``comfy.model_management.free_memory`` for the scope of one load.

        That covers the load only while ``load_models_gpu`` reaches ``free_memory`` by its module-global name.
        The cap's log line lists the requests of ComfyUI's two calls. The first is the load's request, and the
        second is the load's minimum when free memory is still under it.
        """
        from hordelib.execution.comfy_patches import _originals

        tree = ast.parse(textwrap.dedent(inspect.getsource(_originals["load_models_gpu"])))
        free_memory_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "free_memory"
        ]
        assert len(free_memory_calls) == 2
        attribute_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "free_memory"
        ]
        assert attribute_calls == []

    def test_a_load_that_is_not_forced_places_only_its_low_vram_budget(self, init_horde: None) -> None:
        """A capped text-encoder load relies on ComfyUI placing what fits and streaming the rest.

        ``load_models_gpu`` must size ``lowvram_model_memory`` from free memory less its minimum, gated on
        ``force_full_load``, and hand that budget to ``model_load``. The cap's floor also reads the two figures
        used to build the request, ``minimum_inference_memory`` and ``extra_reserved_memory``.
        """
        import comfy.model_management as model_management

        from hordelib.execution.comfy_patches import _originals

        source = textwrap.dedent(inspect.getsource(_originals["load_models_gpu"]))
        tree = ast.parse(source)
        budget_passed = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "model_load"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "lowvram_model_memory"
            for node in ast.walk(tree)
        )
        assert budget_passed
        assert "not force_full_load" in source
        assert "minimum_inference_memory()" in source
        assert "extra_reserved_memory()" in source
        assert callable(model_management.minimum_inference_memory)
        assert callable(model_management.extra_reserved_memory)

    def test_patcher_clone_and_text_encoder_marks(self, init_horde: None) -> None:
        """The job's diffusion model is matched by ``is_clone`` and a text encoder by ``is_clip``."""
        import comfy.model_patcher

        assert list(inspect.signature(comfy.model_patcher.ModelPatcher.is_clone).parameters) == ["self", "other"]
        assert "is_clip" in inspect.getsource(comfy.model_patcher.ModelPatcher.__init__)

    def test_model_patcher_load_signature(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_patcher_load = _originals.get("model_patcher_load")
        assert original_patcher_load is not None, "ModelPatcher.load monkeypatch was never installed"
        parameters = inspect.signature(original_patcher_load).parameters
        assert "full_load" in parameters

    def test_model_patcher_unpatch_model_signature(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_unpatch = _originals.get("model_patcher_unpatch_model")
        assert original_unpatch is not None, "ModelPatcher.unpatch_model monkeypatch was never installed"
        parameters = list(inspect.signature(original_unpatch).parameters)
        # The hijack passes (patcher, device_to, unpatch_weights) positionally and restores CPU weights only
        # for an unload to the offload device with weights unpatched, so both names must survive.
        assert parameters[:3] == ["self", "device_to", "unpatch_weights"]

    def test_model_patcher_partially_unload_signature(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_partial_unload = _originals.get("model_patcher_partially_unload")
        assert original_partial_unload is not None, "ModelPatcher.partially_unload monkeypatch was never installed"
        parameters = list(inspect.signature(original_partial_unload).parameters)
        # The hijack reads device_to to decide whether an unload went to the host; the rest is passed through.
        assert parameters[:2] == ["self", "device_to"]

    def test_pin_memory_takes_the_tensor_first(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_pin_memory = _originals.get("pin_memory")
        assert original_pin_memory is not None, "pin_memory monkeypatch was never installed"
        assert list(inspect.signature(original_pin_memory).parameters)[0] == "tensor"

    def test_lora_calculate_weight_exists(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_calculate_weight = _originals.get("lora_calculate_weight")
        assert original_calculate_weight is not None, "calculate_weight monkeypatch was never installed"
        parameters = list(inspect.signature(original_calculate_weight).parameters)
        assert parameters[:3] == ["patches", "weight", "key"]

    def test_text_encoder_initial_device_patched(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        assert _originals.get("text_encoder_initial_device") is not None

    def test_unet_initial_load_device_patched(self, init_horde: None) -> None:
        """hordelib patches ``unet_inital_load_device``, which ``comfy.sd`` calls through ``model_management``."""
        import comfy.model_management
        import comfy.sd

        from hordelib.execution.comfy_patches import _originals, _unet_initial_load_device_hijack

        original = _originals.get("unet_initial_load_device")
        assert original is not None, "unet_inital_load_device monkeypatch was never installed"
        assert list(inspect.signature(original).parameters) == ["parameters", "dtype"]
        assert comfy.model_management.unet_inital_load_device is _unet_initial_load_device_hijack
        assert "model_management.unet_inital_load_device(" in inspect.getsource(comfy.sd)

    def test_embedding_compatibility_guards_patched(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_load_embed = _originals.get("load_embed")
        assert original_load_embed is not None, "load_embed compatibility guard was never installed"
        assert list(inspect.signature(original_load_embed).parameters) == [
            "embedding_name",
            "embedding_directory",
            "embedding_size",
            "embed_key",
        ]

        original_anima_encode = _originals.get("anima_encode_token_weights")
        assert original_anima_encode is not None, "Anima token-stream guard was never installed"
        assert list(inspect.signature(original_anima_encode).parameters) == ["self", "token_weight_pairs"]

    def test_split_loader_signatures(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        # The hijacks forward ComfyUI's node inputs by these names and key the cached component on them.
        original_load_clip = _originals.get("clip_loader_load_clip")
        assert original_load_clip is not None, "CLIPLoader.load_clip monkeypatch was never installed"
        assert list(inspect.signature(original_load_clip).parameters) == ["self", "clip_name", "type", "device"]

        original_load_vae = _originals.get("vae_loader_load_vae")
        assert original_load_vae is not None, "VAELoader.load_vae monkeypatch was never installed"
        assert list(inspect.signature(original_load_vae).parameters) == ["self", "vae_name"]

    def test_ksampler_factory_signature(self, init_horde: None) -> None:
        from hordelib.execution.comfy_patches import _originals

        original_ksampler = _originals.get("ksampler_factory")
        assert original_ksampler is not None, "ksampler monkeypatch was never installed"
        parameters = list(inspect.signature(original_ksampler).parameters)
        assert parameters[0] == "sampler_name"

    def test_adaptive_sampler_function_still_receives_the_schedule(self, init_horde: None) -> None:
        """The bound reads its nominal step count from ``sigmas``, which only this seam exposes.

        ``ksampler`` builds ``dpm_adaptive``'s sampler function as a closure that forwards only
        ``sigma_min``/``sigma_max`` onward, so a comfy change that stopped handing the sampler
        function the full schedule would silently remove the bound's only source of truth.
        """
        import comfy.samplers

        from hordelib.execution.adaptive_sampler_bound import ADAPTIVE_SAMPLER_NAME
        from hordelib.execution.comfy_patches import _originals

        original_ksampler = _originals["ksampler_factory"]
        stock_sampler = original_ksampler(ADAPTIVE_SAMPLER_NAME)

        assert isinstance(stock_sampler, comfy.samplers.KSAMPLER)
        parameters = list(inspect.signature(stock_sampler.sampler_function).parameters)
        assert parameters[:3] == ["model", "noise", "sigmas"]

    def test_adaptive_sampler_is_bounded_by_the_patched_factory(self, init_horde: None) -> None:
        import comfy.k_diffusion.sampling
        import comfy.samplers

        from hordelib.execution.adaptive_sampler_bound import (
            ADAPTIVE_SAMPLER_NAME,
            bounded_dpm_adaptive_sampler_function,
        )

        bounded = comfy.samplers.ksampler(ADAPTIVE_SAMPLER_NAME)
        assert bounded.sampler_function is bounded_dpm_adaptive_sampler_function

        # Every fixed-schedule sampler must be left exactly as comfy built it.
        assert comfy.samplers.ksampler("euler").sampler_function is comfy.k_diffusion.sampling.sample_euler

    def test_every_mapped_sampler_still_exists_in_comfy(self, init_horde: None) -> None:
        """A mapped sampler comfy no longer offers degrades silently, so pin the whole map.

        ``KSampler.__init__`` substitutes its first sampler for any name it does not recognise, and
        the payload validator clamps unknown *horde* names to the default. Between them, a comfy
        rename turns a requested sampler into a different one with no error anywhere, which the
        horde would keep advertising as supported.
        """
        import comfy.samplers

        from hordelib.pipeline.constants import SAMPLERS_MAP

        unknown = {
            horde_name: comfy_name
            for horde_name, comfy_name in SAMPLERS_MAP.items()
            if comfy_name not in comfy.samplers.SAMPLER_NAMES
        }
        assert unknown == {}, f"SAMPLERS_MAP targets samplers comfy does not offer: {unknown}"

    def test_every_scheduler_still_exists_in_comfy(self, init_horde: None) -> None:
        """The scheduler list is offered to callers verbatim, and comfy substitutes silently too."""
        import comfy.samplers

        from hordelib.pipeline.constants import SCHEDULERS, SIGMA_GENERATOR_SCHEDULES

        unknown = [
            name
            for name in SCHEDULERS
            if name not in comfy.samplers.SCHEDULER_NAMES and name not in SIGMA_GENERATOR_SCHEDULES
        ]
        assert unknown == [], f"SCHEDULERS lists schedulers comfy does not offer: {unknown}"

    def test_the_generator_schedules_are_still_unnameable_to_comfy(self, init_horde: None) -> None:
        """The two node-supplied schedules are exempt from the pin above only while comfy has no name.

        If comfy grows a handler for either, this package should stop computing it and pass the name
        through instead, so the exemption has to end the moment the reason for it does.
        """
        import comfy.samplers

        from hordelib.pipeline.constants import SIGMA_GENERATOR_SCHEDULES

        named_by_comfy = sorted(SIGMA_GENERATOR_SCHEDULES & set(comfy.samplers.SCHEDULER_NAMES))
        assert named_by_comfy == [], (
            f"comfy now resolves {named_by_comfy} itself; drop the sigma-generator override for it "
            "(hordelib.execution.sigma_schedules) and let calculate_sigmas handle the name"
        )

    def test_calculate_sigmas_signature(self, init_horde: None) -> None:
        """The sigma-generator patch replaces this function, so its arguments are the contract."""
        from hordelib.execution.comfy_patches import _originals

        original_calculate_sigmas = _originals.get("calculate_sigmas")
        assert original_calculate_sigmas is not None, "calculate_sigmas monkeypatch was never installed"
        parameters = list(inspect.signature(original_calculate_sigmas).parameters)
        assert parameters == ["model_sampling", "scheduler_name", "steps"]

    def test_the_ksampler_reads_calculate_sigmas_as_a_module_global(self, init_horde: None) -> None:
        """Patching the module attribute only reaches KSampler while it looks the function up there.

        A comfy refactor that bound the function into the class (or imported it into another module)
        would leave the patch installed and inert, so the graph would run an unrequested schedule.
        """
        import comfy.samplers

        source = inspect.getsource(comfy.samplers.KSampler.calculate_sigmas)
        assert "calculate_sigmas(self.model.get_model_object" in source, (
            "KSampler.calculate_sigmas no longer calls the module-level calculate_sigmas directly; "
            "re-verify the sigma-generator patch seam"
        )


_CFG1_OPTIMIZATION_OFF = re.compile(r"""disable_cfg1_optimization['"]?\]?\s*[=:]\s*True""")
"""Matches source that sets ``disable_cfg1_optimization`` to True, as a keyword or as a ``model_options`` entry."""


def _resolve_callee(expression: ast.expr, namespace: dict[str, Any]) -> Any:
    """Return the object a call expression names (``name`` or ``module.name``), or None when it is anything else."""
    if isinstance(expression, ast.Name):
        return namespace.get(expression.id)
    if isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
        owner = namespace.get(expression.value.id)
        if inspect.ismodule(owner):
            return getattr(owner, expression.attr, None)
    return None


def _turns_cfg1_optimization_off(
    function: Any,
    *,
    cfg_pp: bool | None = None,
    seen: set[tuple[Any, bool | None]] | None = None,
) -> bool:
    """Return whether running ``function`` sets ``disable_cfg1_optimization``, following the calls it makes.

    The comfy samplers reach the setting three ways: directly, through a sibling sampler they delegate to,
    and through a shared body gated on a ``cfg_pp`` parameter. A body that holds the setting counts only
    when its ``cfg_pp`` (passed by the caller as a literal or forwarded, else the default) is not False.
    Only comfy and hordelib functions are followed.
    """
    if isinstance(function, functools.partial):
        return _turns_cfg1_optimization_off(
            function.func,
            cfg_pp=function.keywords.get("cfg_pp", cfg_pp),
            seen=seen,
        )
    function = inspect.unwrap(function)
    if not inspect.isfunction(function):
        return False
    if not (function.__module__ or "").startswith(("comfy", "hordelib")):
        return False
    seen = set() if seen is None else seen
    if (function, cfg_pp) in seen:
        return False
    seen.add((function, cfg_pp))

    source = textwrap.dedent(inspect.getsource(function))
    parameters = inspect.signature(function).parameters
    effective_cfg_pp = cfg_pp
    if effective_cfg_pp is None and "cfg_pp" in parameters:
        effective_cfg_pp = parameters["cfg_pp"].default
    if _CFG1_OPTIMIZATION_OFF.search(source) and effective_cfg_pp is not False:
        return True

    namespace = {**function.__globals__, **inspect.getclosurevars(function).nonlocals}
    for call in ast.walk(ast.parse(source)):
        if not isinstance(call, ast.Call):
            continue
        callee = _resolve_callee(call.func, namespace)
        if callee is None:
            continue
        callee_cfg_pp: bool | None = None
        for keyword in call.keywords:
            if keyword.arg != "cfg_pp":
                continue
            if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, bool):
                callee_cfg_pp = keyword.value.value
            elif isinstance(keyword.value, ast.Name) and keyword.value.id == "cfg_pp":
                callee_cfg_pp = effective_cfg_pp
        if _turns_cfg1_optimization_off(callee, cfg_pp=callee_cfg_pp, seen=seen):
            return True
    return False


class TestCfgOneOptimizationPins:
    """Pin which samplers read the negative conditioning at cfg 1.0.

    ``drop_unread_negative_prompt`` removes the negative encode at cfg 1.0 because ComfyUI's
    ``sampling_function`` skips the unconditional pass there, unless the model options set
    ``disable_cfg1_optimization``. Its sampler gate lists the samplers that set it; these pins keep that list
    equal to what the sampler sources do.
    """

    def test_the_cfg_one_optimization_gate_is_unchanged(self, init_horde: None) -> None:
        import comfy.samplers

        source = inspect.getsource(comfy.samplers.sampling_function)
        assert 'math.isclose(cond_scale, 1.0) and model_options.get("disable_cfg1_optimization", False) == False' in (
            source
        ), "sampling_function changed how it skips the unconditional pass at cfg 1.0; re-verify the negative fold"
        assert "uncond_ = None" in source

    def test_the_disabling_sampler_set_matches_the_sampler_sources(self, init_horde: None) -> None:
        import comfy.samplers
        from comfy_extras import nodes_advanced_samplers

        from hordelib.pipeline.constants import SAMPLERS_MAP
        from hordelib.pipeline.patches import CFG1_OPTIMIZATION_DISABLING_SAMPLERS

        derived = {
            comfy_name
            for comfy_name in set(SAMPLERS_MAP.values())
            if _turns_cfg1_optimization_off(comfy.samplers.sampler_object(comfy_name).sampler_function)
        }
        # SamplerEulerCFGpp offers this one through its own node, outside the sampler-name table.
        if _turns_cfg1_optimization_off(nodes_advanced_samplers.sample_euler_pp):
            derived.add("euler_pp")

        assert derived == CFG1_OPTIMIZATION_DISABLING_SAMPLERS, (
            f"samplers that read the negative at cfg 1.0 drifted: sources say {sorted(derived)}, "
            f"the gate lists {sorted(CFG1_OPTIMIZATION_DISABLING_SAMPLERS)}"
        )

    def test_hordelib_does_not_disable_the_cfg_one_optimization(self) -> None:
        """A model option set by hordelib itself would make the negative read at cfg 1.0 for every sampler."""
        package_root = Path(__file__).parent.parent / "hordelib"
        setters = sorted(
            str(source_file.relative_to(package_root))
            for source_file in package_root.rglob("*.py")
            if _CFG1_OPTIMIZATION_OFF.search(source_file.read_text(encoding="utf-8"))
        )
        assert setters == [], f"hordelib sets disable_cfg1_optimization in {setters}; the negative fold is unsafe"


class TestFolderPathsPins:
    """The folder_paths surface the bridge (and Phase 3's model_dirs) relies on."""

    def test_public_setter_api_exists(self, init_horde: None) -> None:
        import folder_paths

        assert callable(folder_paths.add_model_folder_path)
        assert callable(folder_paths.get_folder_paths)
        assert callable(folder_paths.get_full_path)
        assert callable(folder_paths.get_filename_list)

    def test_filename_list_cache_is_category_keyed_dict(self, init_horde: None) -> None:
        import folder_paths

        assert isinstance(folder_paths.filename_list_cache, dict), (
            "filename_list_cache is no longer a plain dict; update the embeddings cache invalidation in the bridge"
        )


def _tiny_cpu_patcher() -> Any:
    """Build a ``ModelPatcher`` around a two-linear-layer module, resident and offloaded on the CPU.

    ``ModelPatcher`` only requires a ``torch.nn.Module``; everything the residency accounting touches
    (``model_loaded_weight_memory``, ``model_lowvram``, ``current_weight_patches_uuid``) is attached by its
    constructor. A module this small exercises the same code paths a checkpoint does, on CPU.
    """
    import comfy.model_patcher
    import torch

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


def _strip_patched_weight_marks(patcher: Any) -> int:
    """Delete ``comfy_patched_weights`` from every module, as another patcher's unpatch would.

    ``ModelPatcher.unpatch_model`` with ``unpatch_weights=True`` deletes the attribute from every module of
    the model it shares. Returns how many modules carried the mark.
    """
    marked = 0
    for module in patcher.model.modules():
        if hasattr(module, "comfy_patched_weights"):
            del module.comfy_patched_weights
            marked += 1
    return marked


class TestModelPatcherResidencyPins:
    """The ``ModelPatcher`` residency accounting the worker's cost model and reclaim ladder assume.

    Three behaviors decide what an already-resident model costs to serve again: whether comfy can recognise
    an identical patch set (it cannot, ``add_patches`` rerolls ``patches_uuid`` with no content hash),
    whether an unpatch retracts the accounting unconditionally, and whether a partial unload that freed
    nothing still declares the model lowvram. The last is a latch: it disables ``partially_load``'s
    zero-cost fast return for every later load of that model.
    """

    def test_identical_patches_still_produce_distinct_uuids(self, init_horde: None) -> None:
        """Two clones given byte-identical patches at identical strength do not compare as matching.

        ``patches_uuid`` is a fresh uuid4 per ``add_patches`` call, so it identifies the call rather than
        the patch content. A LoRA-bearing job therefore mismatches the module's recorded
        ``current_weight_patches_uuid`` even when it applies exactly what is already baked in.
        """
        import torch

        patcher = _tiny_cpu_patcher()
        patch_payload = {"0.weight": torch.zeros(8, 8)}

        clone_a = patcher.clone()
        clone_b = patcher.clone()
        assert clone_a.patches_uuid == clone_b.patches_uuid, "a clone must inherit the source patch identity"
        assert patcher.clone_has_same_weights(clone_a), "an unmodified clone must compare as matching"

        assert clone_a.add_patches(patch_payload, 1.0) == ["0.weight"]
        assert clone_b.add_patches(patch_payload, 1.0) == ["0.weight"]

        assert clone_a.patches_uuid != clone_b.patches_uuid, (
            "add_patches now derives patches_uuid from the patch content; the LoRA reload cost the worker "
            "budgets for may no longer be paid on repeat jobs"
        )
        assert len(clone_a.patches) == len(clone_b.patches) == 1
        assert not clone_a.clone_has_same_weights(clone_b), (
            "clone_has_same_weights now recognises equal patch sets across clones; re-check whether a repeat "
            "LoRA job still forces a full unpatch and re-upload"
        )

    def test_unpatch_retracts_accounting_with_an_empty_backup(self, init_horde: None) -> None:
        """A weight-unpatch zeroes the loaded-weight accounting even when there is nothing to restore.

        The retraction is unconditional, so ``partially_load``'s unpatch step gives up the whole resident
        footprint and the following ``load`` re-uploads it, regardless of how little was actually patched.
        """
        import torch

        cpu = torch.device("cpu")
        patcher = _tiny_cpu_patcher()
        patcher.load(cpu, full_load=True)

        assert patcher.model.model_loaded_weight_memory > 0, "a full load must register a resident footprint"
        assert patcher.model.current_weight_patches_uuid == patcher.patches_uuid
        assert patcher.backup == {}, "an unpatched load must not have created weight backups"

        patcher.unpatch_model(cpu, unpatch_weights=True)

        assert patcher.model.model_loaded_weight_memory == 0, (
            "unpatch_model no longer retracts the loaded-weight accounting unconditionally; the cost model "
            "for a repeat LoRA job needs re-deriving"
        )
        assert patcher.model.current_weight_patches_uuid is None
        assert not any(hasattr(module, "comfy_patched_weights") for module in patcher.model.modules()), (
            "unpatch_model no longer clears comfy_patched_weights from the shared modules"
        )

    def test_zero_byte_partial_unload_still_latches_lowvram(self, init_horde: None) -> None:
        """Freeing nothing still sets ``model_lowvram``, because the flag is written outside the free loop.

        ``partially_unload`` only frees modules whose ``comfy_patched_weights`` is truthy, and another
        patcher's unpatch of the shared model deletes that attribute from all of them. The unload then walks
        the whole list, frees zero bytes, and still declares the model lowvram.
        """
        import torch

        cpu = torch.device("cpu")
        patcher = _tiny_cpu_patcher()
        patcher.load(cpu, full_load=True)
        resident_before = patcher.model.model_loaded_weight_memory
        assert resident_before > 0
        assert patcher.model.model_lowvram is False

        assert _strip_patched_weight_marks(patcher) > 0, "a full load must mark its modules as patched"

        freed = patcher.partially_unload(cpu, memory_to_free=1 << 40)

        assert freed == 0, (
            "partially_unload now frees modules whose comfy_patched_weights mark was removed; the "
            "zero-byte-unload latch this pins may no longer exist"
        )
        assert patcher.model.model_lowvram is True, (
            "partially_unload no longer sets model_lowvram unconditionally; the latch is gone and the "
            "worker's assumption that a no-op unload poisons later loads needs revisiting"
        )
        assert patcher.model.model_loaded_weight_memory == resident_before, (
            "the accounting moved without any weights being freed"
        )

    def test_the_lowvram_latch_costs_every_later_load(self, init_horde: None) -> None:
        """Before the latch ``partially_load`` returns free; after it, the same call re-walks ``load``.

        The fast return requires ``model_lowvram`` false and a nonzero resident footprint, so one zero-byte
        partial unload converts every later load of that model into a full re-walk.
        """
        import torch

        cpu = torch.device("cpu")
        patcher = _tiny_cpu_patcher()
        patcher.load(cpu, full_load=True)

        real_load = patcher.load
        load_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def counting_load(*args: Any, **kwargs: Any) -> Any:
            load_calls.append((args, kwargs))
            return real_load(*args, **kwargs)

        # An instance attribute is enough: partially_load reaches load through self.
        patcher.load = counting_load

        assert patcher.patches_uuid == patcher.model.current_weight_patches_uuid
        assert patcher.partially_load(cpu) == 0
        assert load_calls == [], (
            "partially_load no longer short-circuits for an already-resident, uuid-matching model; the "
            "zero-cost warm path this pins is gone"
        )

        _strip_patched_weight_marks(patcher)
        patcher.partially_unload(cpu, memory_to_free=1 << 40)
        assert patcher.model.model_lowvram is True

        patcher.partially_load(cpu)
        assert len(load_calls) == 1, (
            "a latched-lowvram model no longer pays a load() walk on partially_load; the latch's cost is no "
            "longer what the worker's reclaim ladder assumes"
        )

    def test_bypass_lora_loader_signature(self, init_horde: None) -> None:
        """The bypass LoRA loader, which applies a LoRA without touching base weights, still exists."""
        import comfy.sd

        assert callable(comfy.sd.load_bypass_lora_for_models), (
            "comfy.sd.load_bypass_lora_for_models is gone; the no-bake LoRA path it provides has to be "
            "re-sourced before anything can rely on it"
        )
        parameters = list(inspect.signature(comfy.sd.load_bypass_lora_for_models).parameters)
        assert parameters[:5] == ["model", "clip", "lora", "strength_model", "strength_clip"]


class _StubPatcher:
    """The ``.model`` attribute ``free_memory`` reaches through on a loaded entry."""

    def is_dynamic(self) -> bool:
        """Report a static model; dynamic models get their own on-demand freeing branch."""
        return False


class _StubUnloadableModel:
    """A ``LoadedModel`` stand-in exposing only what ``free_memory`` reads, recording its ask."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.currently_used = True
        self.model = _StubPatcher()
        self.unload_asks: list[float] = []

    def is_dead(self) -> bool:
        """Report the entry as live so ``free_memory`` considers it unloadable."""
        return False

    def model_memory(self) -> int:
        """Report a nonzero footprint, as a resident model would."""
        return 1 << 30

    def model_offloaded_memory(self) -> int:
        """Report nothing offloaded, i.e. the whole footprint is on the device."""
        return 0

    def model_unload(self, memory_to_free: float | None = None, unpatch_weights: bool = True) -> bool:
        """Record the amount comfy asked to free and decline, leaving the entry in place."""
        self.unload_asks.append(-1.0 if memory_to_free is None else float(memory_to_free))
        return False


class TestMemoryModeGatePins:
    """Pins the two ComfyUI memory-mode behaviors hordelib's end-of-job eviction is designed around.

    hordelib evicts explicitly at the end of a job (suppressed only by the host's retention grant),
    and relies on ComfyUI running with smart memory enabled so that a granted model survives the
    job's own later loads. Both halves of that rest on the behaviors pinned here.
    """

    def test_end_of_prompt_unload_is_gated_on_disable_smart_memory(
        self,
        comfy_bridge: Comfy_Horde,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The executor unloads everything at the end of a prompt if and only if the mode is set."""
        import comfy.model_management

        graph = _mini_graph()
        output_node_ids = _validate(graph)[2]

        calls: list[bool] = []
        observed: dict[bool, int] = {}
        for disable_smart_memory in (True, False):
            mode = disable_smart_memory
            monkeypatch.setattr(comfy.model_management, "DISABLE_SMART_MEMORY", mode)
            monkeypatch.setattr(comfy.model_management, "unload_all_models", lambda mode=mode: calls.append(mode))

            executor = _build_executor(_StrictRecordingServer())
            run = executor.execute(
                graph,
                f"drift-test-mode-{mode}",
                {"client_id": "drift-test-client"},
                output_node_ids,
            )
            assert run.success is True

            observed[mode] = calls.count(mode)

        assert observed[True] == 1, (
            "the executor no longer unloads all models at the end of a prompt under "
            "DISABLE_SMART_MEMORY; the flag no longer returns the card, so re-derive where hordelib's "
            "end-of-job eviction and the worker's retention grant actuate"
        )
        assert observed[False] == 0, (
            "the executor now unloads all models at the end of a prompt with smart memory enabled; a "
            "retention grant can no longer survive a prompt, so the worker's cross-job residency "
            "assumption has to be re-derived"
        )

    def test_free_memory_frees_by_shortfall_only_with_smart_memory(
        self,
        init_horde: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With smart memory on, ``free_memory`` asks for the shortfall; with it off, for everything.

        The shortfall branch is what lets a retained model survive the loads that follow it in the
        same job; the unconditional branch is why it cannot under ``--disable-smart-memory``.
        """
        import comfy.model_management as mm

        device = mm.get_torch_device()
        stub = _StubUnloadableModel(device)
        mm.current_loaded_models.append(stub)
        try:
            # Smart memory on, no shortfall: comfy computes a non-positive ask and unloads nothing.
            monkeypatch.setattr(mm, "DISABLE_SMART_MEMORY", False)
            mm.free_memory(0, device)
            assert stub.unload_asks == [], (
                "free_memory unloaded a model with smart memory on and no memory shortfall; it no longer "
                "frees by shortfall, so intra-job and cross-job residency can no longer be assumed"
            )

            # Smart memory on, real shortfall: the ask is the shortfall, not everything.
            requested = mm.get_free_memory(device) + (1 << 30)
            mm.free_memory(requested, device)
            assert len(stub.unload_asks) == 1, "free_memory no longer asks a live entry to unload on a shortfall"
            assert 0 < stub.unload_asks[0] <= requested, (
                f"free_memory asked to free {stub.unload_asks[0]} against a shortfall bounded by "
                f"{requested}; the shortfall computation has changed"
            )

            # Smart memory off: the ask is unbounded regardless of what is actually needed.
            stub.unload_asks.clear()
            monkeypatch.setattr(mm, "DISABLE_SMART_MEMORY", True)
            mm.free_memory(0, device)
            assert len(stub.unload_asks) == 1, (
                "free_memory no longer unloads unconditionally under DISABLE_SMART_MEMORY; the "
                "unload-everything behavior hordelib's regime notes describe is gone"
            )
            assert stub.unload_asks[0] > (1 << 40), (
                f"free_memory asked to free only {stub.unload_asks[0]} under DISABLE_SMART_MEMORY; the "
                "branch is no longer unconditional and hordelib's memory-mode reasoning needs re-deriving"
            )
        finally:
            mm.current_loaded_models[:] = [entry for entry in mm.current_loaded_models if entry is not stub]


class TestExecutorCacheReleasePins:
    """Pins the ComfyUI cache internals ``Comfy_Horde._release_executor_caches`` clears, and the cycle it cuts.

    A finished executor's outputs cache and its ``IsChangedCache`` reference each other, so without the release
    everything a run produced waits for a generation-2 collect after the executor is dropped.
    """

    def test_cache_classes_keep_the_entry_dicts_the_release_clears(self, comfy_bridge: Comfy_Horde) -> None:
        """Every entry-holding cache is a ``BasicCache`` with ``cache`` and ``subcaches`` dicts."""
        from comfy_execution import caching

        for cache_class in (caching.HierarchicalCache, caching.LRUCache, caching.RAMPressureCache):
            assert issubclass(cache_class, caching.BasicCache), (
                f"{cache_class.__name__} no longer derives from BasicCache. The executor cache release skips it and "
                "its entries wait for a full collect again"
            )
        assert not issubclass(caching.NullCache, caching.BasicCache), (
            "NullCache now derives from BasicCache. Check that it still holds nothing the release should clear"
        )

        executor = comfy_bridge._get_executor()
        caches = executor.caches
        assert len(caches.all) == 2, (
            f"CacheSet.all now holds {len(caches.all)} caches. Re-check what the release clears"
        )
        assert caches.all[0] is caches.outputs, "CacheSet.all no longer starts with CacheSet.outputs"
        assert caches.all[1] is caches.objects, "CacheSet.all no longer holds CacheSet.objects second"
        for cache in caches.all:
            assert isinstance(cache, caching.BasicCache)
            assert isinstance(cache.cache, dict), (
                "BasicCache.cache is no longer the dict of entries the release clears"
            )
            assert isinstance(cache.subcaches, dict), (
                "BasicCache.subcaches is no longer the dict of subcaches the release clears"
            )
            assert cache.initialized is False, "BasicCache.initialized no longer starts False before set_prompt"

    def test_a_finished_run_leaves_its_outputs_cache_in_a_cycle(self, comfy_bridge: Comfy_Horde) -> None:
        """The edge the release cuts: ``outputs.is_changed_cache.outputs_cache is outputs``."""
        import execution
        from comfy_execution.caching import CacheKeySetInputSignature

        graph = _mini_graph()
        executor = comfy_bridge._get_executor()
        executor.execute(graph, "drift-test-cycle", {"client_id": "drift-test-client"}, _validate(graph)[2])

        outputs = executor.caches.outputs
        assert set(outputs.prompts) == {"drift-test-cycle"}, (
            "BasicCache.prompts no longer keeps the finished run's binding"
        )
        assert outputs.cache, "the outputs cache holds no entries after a run. Re-check what a run leaves behind"

        _dynprompt, cache_key_set, is_changed_cache = outputs.prompts["drift-test-cycle"]
        assert isinstance(is_changed_cache, execution.IsChangedCache), (
            "BasicCache.is_changed_cache is no longer the run's execution.IsChangedCache"
        )
        assert is_changed_cache.outputs_cache is outputs, (
            "IsChangedCache.outputs_cache no longer points back at the outputs cache. The cycle the release cuts "
            "has moved, so find what now keeps a dropped executor's outputs alive"
        )
        assert isinstance(cache_key_set, CacheKeySetInputSignature)
        assert cache_key_set.is_changed_cache is is_changed_cache, (
            "CacheKeySetInputSignature.is_changed_cache no longer holds the run's IsChangedCache"
        )
        assert executor.caches.objects.prompts["drift-test-cycle"][2] is is_changed_cache

        Comfy_Horde._release_executor_caches(executor)

        for cache in executor.caches.all:
            assert cache.cache == {}
            assert cache.subcaches == {}
            assert cache.prompts == {}
        assert is_changed_cache.outputs_cache is None

    def test_a_run_frees_its_outputs_without_a_full_collect(
        self,
        comfy_bridge: Comfy_Horde,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An intermediate output of a finished run is freed by reference counting alone.

        The spaced post-run collect is patched out and the cyclic collector is disabled, so only the release
        can free the output. A control run without the release proves the output is otherwise kept alive by
        the cache cycle, which is what makes the main check meaningful.
        """
        import execution

        from hordelib import comfy_horde

        monkeypatch.setattr(comfy_horde, "_collect_garbage_after_run", lambda: False)
        monkeypatch.setitem(execution.nodes.NODE_CLASS_MAPPINGS, _RECORDING_NODE_CLASS_TYPE, _RecordingImageNode)
        _RecordingImageNode.produced.clear()

        collector_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            with monkeypatch.context() as release_disabled:
                release_disabled.setattr(Comfy_Horde, "_release_executor_caches", staticmethod(lambda executor: None))
                assert comfy_bridge.run_pipeline(_recording_graph(seed=0), {})
            control_output = _RecordingImageNode.produced[-1]
            assert control_output() is not None, (
                "a dropped executor no longer keeps its outputs alive until a full collect. The cache cycle is gone "
                "upstream and Comfy_Horde._release_executor_caches may be redundant"
            )
            gc.collect()
            assert control_output() is None, "the control run's output is held by something besides the cache cycle"

            for seed in (1, 2):
                assert comfy_bridge.run_pipeline(_recording_graph(seed=seed), {})
                run_output = _RecordingImageNode.produced[-1]
                assert run_output() is None, (
                    f"run {seed}'s intermediate output outlived the run. The executor cache release no longer frees "
                    "it by reference counting"
                )
        finally:
            if collector_was_enabled:
                gc.enable()
            _RecordingImageNode.produced.clear()
