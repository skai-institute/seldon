"""Loading the shipped checkpoint: once, offline, and only the shipped one."""

import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from seldon_modular_model import runtime
from seldon_modular_model.bands import CHECKPOINT_BAND, UNTRAINED_CHECKPOINT_BANDS


def _run(code: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter, so no model is cached yet."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
    )


def test_first_load_needs_no_network():
    result = _run(
        """
        import os, socket
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        def refuse(*args, **kwargs):
            raise OSError("network access attempted")
        socket.socket.connect = refuse
        socket.create_connection = refuse
        from seldon_modular_model import runtime
        loaded = runtime.loaded_model()
        print("loaded", len(set(loaded.band_index.values())))
        """
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "loaded 28" in result.stdout


def test_loaded_band_map_matches_the_static_declaration():
    loaded = runtime.loaded_model()
    primary = {
        name: index
        for name, index in loaded.band_index.items()
        if name in set(CHECKPOINT_BAND.values())
    }
    assert set(primary) == set(CHECKPOINT_BAND.values())
    assert loaded.untrained_bands == UNTRAINED_CHECKPOINT_BANDS


def test_concurrent_first_calls_share_one_model():
    runtime.loaded_model.cache_clear()
    seen = []
    threads = [
        threading.Thread(target=lambda: seen.append(runtime.loaded_model()))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen[0] is seen[1]


def test_load_refuses_when_torch_compilation_is_enabled():
    import os

    env = {k: v for k, v in os.environ.items() if k != "TORCH_COMPILE_DISABLE"}
    result = _run(
        "from seldon_modular_model import runtime; runtime.loaded_model()", env
    )
    assert result.returncode != 0
    assert "TORCH_COMPILE_DISABLE" in result.stderr


def test_thread_count_below_one_is_refused(monkeypatch):
    monkeypatch.setenv("SELDON_TORCH_THREADS", "0")
    with pytest.raises(ValueError, match="SELDON_TORCH_THREADS"):
        runtime.get_settings()


def test_a_checkpoint_with_another_digest_is_refused(tmp_path: Path):
    shipped = runtime.get_settings()
    copy = tmp_path / "best.ckpt"
    shutil.copyfile(shipped.checkpoint_path, copy)
    with copy.open("ab") as handle:
        handle.write(b"\0")
    settings = runtime.Settings(copy, shipped.hparams_path, 1)
    with pytest.raises(runtime.IncompatibleCheckpointError, match="sha256"):
        runtime.load_model(settings)
