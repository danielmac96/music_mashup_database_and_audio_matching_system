"""Stem separation on the GPU against the CPU, on one song.

    python scripts/bench_demucs_device.py song.mp3            # mps, then cpu
    python scripts/bench_demucs_device.py song.mp3 --devices cuda cpu

Separates the file once per device exactly as the pipeline does
(stems/separate.py, the same threads) into a temporary folder, and prints the
seconds, the real-time factor and how closely each stem matches the last
device's (dB below the stem, higher is closer; Demucs shifts its input at
random, so two CPU runs differ too). Nothing in the library is read or
written."""
import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def match_db(ref, got) -> float:
    import numpy as np
    n = min(len(ref), len(got))
    err = float(np.mean((ref[:n] - got[:n]) ** 2))
    return 10 * float(np.log10((float(np.mean(ref[:n] ** 2)) + 1e-12) / (err + 1e-12)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("--devices", nargs="+", default=["mps", "cpu"],
                    choices=["mps", "cuda", "cpu"])
    args = ap.parse_args(argv)
    if not args.audio.exists():
        ap.error(f"no such file: {args.audio}")
    import soundfile as sf
    import torch
    from demucs.pretrained import get_model
    from config import DEMUCS_MODEL
    from stems.separate import STEM_KINDS, _run_demucs_four, demucs_threads
    get_model(DEMUCS_MODEL)         # downloads on first use, outside the timing
    seen = {"cpu": True, "cuda": torch.cuda.is_available(),
            "mps": torch.backends.mps.is_available()}
    stems, failed = {}, False
    for dev in args.devices:
        if not seen[dev]:
            print(f"{dev}: torch sees no such device here")
            failed = True
            continue
        with tempfile.TemporaryDirectory() as tmp:
            out = {k: Path(tmp) / f"{k}.flac" for k in STEM_KINDS}
            t0 = time.perf_counter()
            res = _run_demucs_four(args.audio, Path(tmp) / "work", out, device=dev)
            secs = time.perf_counter() - t0
            if not res:
                print(f"{dev}: FAILED after {secs:.1f} s")
                failed = True
                continue
            stems[dev] = {k: sf.read(str(out[k]), dtype="float32")[0] for k in STEM_KINDS}
            length = sf.info(str(out["vocals"])).duration
        print(f"{dev}: {secs:.1f} s for {length:.0f} s of audio "
              f"({length / secs:.1f}x real time, {demucs_threads(dev)} CPU threads)")
    if len(stems) > 1:
        *others, ref = stems
        for dev in others:
            print(f"{dev} against {ref}: " + ", ".join(
                f"{k} {match_db(stems[ref][k], stems[dev][k]):.0f} dB" for k in STEM_KINDS))
    return int(failed)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
