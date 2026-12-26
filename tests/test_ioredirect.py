"""Tests for the progress-bar handling of the output collector that wraps ComfyUI's stdout and stderr."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from loguru import logger

from hordelib.utils.ioredirect import OutputCollector


@pytest.fixture
def warnings_and_above() -> Generator[list[str], None, None]:
    """The messages logged at WARNING or above while the test runs."""
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink_id)


@pytest.mark.parametrize(
    "progress_line",
    [
        " 25%|##5       | 2/8 [00:02<00:07,  1.23s/it]",
        " 25%|##5       | 2/8 [00:02<00:07,  0.90it/s]",
    ],
)
def test_a_step_slower_than_the_fixed_rate_is_not_logged_as_a_warning(
    warnings_and_above: list[str],
    monkeypatch: pytest.MonkeyPatch,
    progress_line: str,
) -> None:
    """A step slower than the collector's fixed rate is counted and is not logged at WARNING.

    A large model's ordinary step is slower than that rate, so a warning for it is not evidence of a slowdown.
    """
    import hordelib.comfy_horde as comfy_horde

    monkeypatch.setattr(comfy_horde, "log_free_ram", lambda: None)
    collector = OutputCollector()

    for _ in range(6):
        collector.write(progress_line)

    assert collector.slow_message_count == 5
    assert warnings_and_above == []
