"""The app's side of the Mac GPU engines (mac_gpu/child.py; readme §5.3).

Used when three things hold: this is an Apple Silicon Mac, ``allin1_device`` is
not set to ``cpu``, and ``scripts/setup_mac_gpu.py`` has built the separate
environment. Otherwise, and whenever a run here fails, the callers use the
engines the app has always used. The child is started on the first song, keeps
both models loaded, and is let go after IDLE_SECS without work.
"""
from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Dict, Optional

log = logging.getLogger(__name__)

IDLE_SECS = 300.0
TIMEOUT_SECS = 3600.0       # as the Demucs subprocess
CPU_THREADS = 2             # what it takes from the core budget: decode, write

_LOCK = threading.RLock()
_PROC: Optional[subprocess.Popen] = None
_IDLE: Optional[threading.Timer] = None


def env_dir() -> Path:
    from config import DATA_DIR
    return Path(DATA_DIR) / "mac_gpu_env"


def python() -> Path:
    return env_dir() / "bin" / "python"


def ready_file() -> Path:
    """Written last by the setup, holding the installed versions."""
    return env_dir() / "ready.json"


def available() -> bool:
    from config import current_allin1_device
    return current_allin1_device() == "mps" and ready_file().is_file() and python().exists()


def versions() -> Dict[str, str]:
    try:
        return json.loads(ready_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _command() -> list:
    return [str(python()), str(Path(__file__).with_name("child.py"))]


def _stop() -> None:
    global _PROC
    proc, _PROC = _PROC, None
    if proc is None:
        return
    for pipe in (proc.stdin, proc.stdout):
        try:
            pipe.close()
        except OSError:
            pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def close() -> None:
    """Let the child go: idle, or the server is stopping."""
    with _LOCK:
        if _IDLE is not None:
            _IDLE.cancel()
        _stop()


def _ask(request: dict) -> dict:
    """One request, one answer; RuntimeError when it failed. One at a time:
    there is one GPU."""
    global _PROC, _IDLE
    with _LOCK:
        if _IDLE is not None:
            _IDLE.cancel()
        if _PROC is None or _PROC.poll() is not None:
            _stop()
            try:
                _PROC = subprocess.Popen(_command(), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, encoding="utf-8")
            except OSError as exc:
                # Not startable (not executable, a broken environment): the
                # callers fall back on RuntimeError alone, so it must be one.
                raise RuntimeError(f"the Mac GPU engine did not start ({exc})") from exc
        proc = _PROC
        watchdog = threading.Timer(TIMEOUT_SECS, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("the Mac GPU engine stopped")
            answer = json.loads(line)
        except (OSError, ValueError, RuntimeError) as exc:
            _stop()
            raise RuntimeError(f"the Mac GPU engine gave no answer ({exc})") from exc
        finally:
            watchdog.cancel()
        _IDLE = threading.Timer(IDLE_SECS, close)
        _IDLE.daemon = True
        _IDLE.start()
    if not answer.pop("ok", False):
        raise RuntimeError(answer.get("error") or "the Mac GPU engine failed")
    return answer


def separate(audio: Path, out_dir: Path, overlap: float) -> None:
    """The four htdemucs sources as ``out_dir/<source>.wav``."""
    _ask({"op": "separate", "audio": str(Path(audio).resolve()), "out": str(out_dir),
          "overlap": overlap})


def sections(stems: Dict[str, Path], model: str) -> dict:
    """allin1's result for four stems, in the shape allin1_runner.summarise reads."""
    import numpy as np
    with tempfile.TemporaryDirectory(prefix="mac_gpu_") as work:
        out = Path(work) / "result.npz"
        answer = _ask({"op": "sections", "model": model, "out": str(out),
                       "stems": {k: str(Path(v).resolve()) for k, v in stems.items()}})
        with np.load(out) as z:
            data = {k: z[k] for k in z.files}
    return {"bpm": answer["bpm"],
            "segments": [{"start": a, "end": b, "label": c} for a, b, c in answer["segments"]],
            "beats": data["beats"].tolist(), "downbeats": data["downbeats"].tolist(),
            "beat_positions": data["beat_positions"].tolist(),
            "embeddings": data["embeddings"],
            "activations": {k[4:]: v for k, v in data.items() if k.startswith("act_")}}
