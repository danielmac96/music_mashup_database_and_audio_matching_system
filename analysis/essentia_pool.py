"""Essentia in its own processes (readme §2).

Essentia's Python bindings hold the interpreter lock for as long as an
algorithm runs, so analyses on threads take turns however many workers there
are: four songs on four cores took 53.7 s on threads and 19.8 s in processes,
with the same numbers (synthetic audio, 2026-12-30). The rest of the app keeps
its threads, and the database stays in the parent: a child is handed a path and
a list of steps, and hands back their payloads and frames.

The children are spawned as they are first needed, hold no database connection,
and are let go after IDLE_SECS without work, because each keeps Essentia and
TensorFlow loaded. A child that dies takes the pool with it; the caller then
measures that file itself, on its own thread, and the next one starts a fresh
pool. ``analysis_processes`` off keeps everything on threads, as before.
"""
from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Optional

log = logging.getLogger(__name__)

IDLE_SECS = 300.0

_LOCK = threading.Lock()
_POOL: Optional[ProcessPoolExecutor] = None
_BUSY = 0
_TIMER: Optional[threading.Timer] = None
# A child must never open a pool of its own.
_IN_CHILD = False


def enabled() -> bool:
    if _IN_CHILD:
        return False
    from config import current_analysis_processes
    return current_analysis_processes()


def stems_at_once() -> int:
    """Files of ONE song measured together: the cores its worker already holds
    from the core budget (analysis/threads.py), one per child."""
    from analysis.threads import worker_thread_cap
    return min(4, worker_thread_cap()) if enabled() else 1


def size() -> int:
    """The most children that can ever have work: every analysis worker with
    its stems side by side, and a quick look (the mix alone) per quick worker."""
    from analysis.threads import cores
    from config import ANALYSIS_WORKERS, QUICK_WORKERS
    return max(1, min(cores(), int(ANALYSIS_WORKERS) * stems_at_once() + int(QUICK_WORKERS)))


def _init_child(parent: int) -> None:
    global _IN_CHILD
    _IN_CHILD = True
    import signal
    import time
    # Ctrl-C belongs to the server, which closes the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def _watch() -> None:       # a killed server must not leave children behind
        while os.getppid() == parent:
            time.sleep(5)
        os._exit(1)

    if os.name == "posix":
        threading.Thread(target=_watch, daemon=True).start()


def _work(path: str, steps: tuple, want_frames: bool):
    from analysis.essentia_groups import available, compute_steps
    if not available():
        raise RuntimeError("essentia is not installed")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:  # noqa: BLE001 — the pools keep their defaults
        pass
    frames: Optional[dict] = {} if want_frames else None
    return compute_steps(path, steps, frames), frames


def _acquire() -> ProcessPoolExecutor:
    global _POOL, _BUSY, _TIMER
    import multiprocessing as mp
    with _LOCK:
        if _TIMER is not None:
            _TIMER.cancel()
            _TIMER = None
        if _POOL is None:
            # spawn: a fork would copy the server's threads' locks mid-use.
            _POOL = ProcessPoolExecutor(size(), mp_context=mp.get_context("spawn"),
                                        initializer=_init_child, initargs=(os.getpid(),))
        _BUSY += 1
        return _POOL


def _release(pool: ProcessPoolExecutor, broken: bool) -> None:
    global _POOL, _BUSY, _TIMER
    with _LOCK:
        _BUSY -= 1
        if broken and _POOL is pool:
            _POOL = None
        if _BUSY == 0 and _POOL is not None:
            _TIMER = threading.Timer(IDLE_SECS, _close_if_idle)
            _TIMER.daemon = True
            _TIMER.start()
    if broken:
        pool.shutdown(wait=False)


def _close_if_idle() -> None:
    global _POOL
    with _LOCK:
        if _BUSY or _POOL is None:
            return
        pool, _POOL = _POOL, None
    pool.shutdown(wait=False)


def close() -> None:
    """Let the children go (server shutdown)."""
    global _POOL, _TIMER
    with _LOCK:
        pool, _POOL = _POOL, None
        if _TIMER is not None:
            _TIMER.cancel()
            _TIMER = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def run(path, steps: tuple, frames_out: Optional[dict]) -> Optional[dict]:
    """``essentia_groups.compute_steps`` in a child, or None when no child could
    answer (the caller then runs it here)."""
    pool = _acquire()
    broken = False
    try:
        result, frames = pool.submit(_work, str(path), tuple(steps),
                                     frames_out is not None).result()
    except (BrokenProcessPool, CancelledError, RuntimeError) as exc:
        broken = isinstance(exc, BrokenProcessPool)
        log.warning("an analysis process gave no answer for %s (%s); measuring "
                    "it here", os.path.basename(str(path)), exc)
        return None
    finally:
        _release(pool, broken)
    if frames_out is not None and frames:
        frames_out.update(frames)
    return result
