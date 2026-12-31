"""The Mac GPU engines, kept loaded in one process (readme §5.3, §5.5).

Run by mac_gpu/client.py under the Python of the separate environment that
``scripts/setup_mac_gpu.py`` builds, because these packages need newer librosa
and numba than the app's pins allow. So this file imports nothing of the app.

One JSON request a line on stdin, one JSON answer a line on stdout; end of
input ends the process. Audio is handed over as files:

  {"op": "separate", "audio", "out", "overlap"}  -> out/{drums,bass,other,vocals}.wav
  {"op": "sections", "stems": {name: path}, "model", "out"} -> out (.npz)
"""
import json
import os
import subprocess
import sys

SR = 44100
SOURCES = ("bass", "drums", "other", "vocals")
MAX_RESIDUAL = 0.1          # as stems/demucs_mps.py: energy the stems may miss
_LOADED = {}


def _demucs():
    if "demucs" not in _LOADED:
        from demucs_mlx.api import Separator
        _LOADED["demucs"] = Separator("htdemucs")
    return _LOADED["demucs"]


def _allin1(name):
    if ("allin1", name) not in _LOADED:
        import mlx.core as mx
        from allin1_mlx.models import load_pretrained_model_mlx
        from allin1_mlx.models.ensemble_mlx import EnsembleMLX
        model = load_pretrained_model_mlx(name)
        if not isinstance(model, EnsembleMLX):
            # 1.0.14's inference passes return_embeddings, which only the
            # ensemble class takes: one fold runs as an ensemble of one.
            model = EnsembleMLX([model])
        mx.eval(model.parameters())
        _LOADED[("allin1", name)] = model
    return _LOADED[("allin1", name)]


def _decode(path):
    """FFmpeg's samples, as Demucs itself reads a song: another decoder may
    keep an MP3's encoder delay, and the stems would sit ~25 ms off the mix."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0",
                          "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         check=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T


def check_sources(mix, sources) -> None:
    """RuntimeError unless the stems are finite and add up to the song."""
    import numpy as np
    if not np.isfinite(sources).all():
        raise RuntimeError("the GPU returned samples that are not finite")
    left = float(np.mean((mix - sources.sum(0)) ** 2))
    if left > MAX_RESIDUAL * float(np.mean(mix ** 2)):
        raise RuntimeError("the GPU's stems do not add up to the song")


def separate(req):
    import numpy as np
    import soundfile as sf
    sep = _demucs()
    sep.update_parameter(overlap=float(req["overlap"]))
    mix = _decode(req["audio"])
    # Demucs' own level step (demucs/separate.py), then its clip rule.
    ref = mix.mean(0)
    mean, std = float(ref.mean()), float(ref.std(ddof=1)) or 1.0
    _, stems = sep.separate_tensor(np.ascontiguousarray((mix - mean) / std, dtype=np.float32))
    names = list(stems)
    out = np.stack([np.asarray(stems[n], dtype=np.float32) for n in names]) * std + mean
    check_sources(mix, out)
    os.makedirs(req["out"], exist_ok=True)
    for name, wav in zip(names, out):
        wav = wav / max(1.01 * float(np.abs(wav).max()), 1.0)
        sf.write(os.path.join(req["out"], f"{name}.wav"), wav.T, SR, subtype="PCM_16")
    return {}


def sections(req):
    import numpy as np
    import soundfile as sf
    from allin1_mlx.helpers import run_inference_mlx_spec
    from allin1_mlx.spectrogram import spectrogram_from_stems
    stems, rate = {}, None
    for name in SOURCES:
        data, sr = sf.read(req["stems"][name], dtype="float32", always_2d=True)
        if rate not in (None, sr):
            raise ValueError("the stems have different sample rates")
        stems[name], rate = data.T, sr
    if rate != SR:
        raise ValueError(f"the stems are at {rate} Hz, not {SR}")
    spec = spectrogram_from_stems(stems, sample_rate=rate, backend="mlx")
    r = run_inference_mlx_spec(path="track", spec=spec, model=_allin1(req["model"]),
                               include_activations=True, include_embeddings=True)
    np.savez(req["out"], beats=np.asarray(r.beats, dtype=np.float64),
             downbeats=np.asarray(r.downbeats, dtype=np.float64),
             beat_positions=np.asarray(r.beat_positions, dtype=np.int64),
             embeddings=r.embeddings,
             **{f"act_{k}": np.asarray(v) for k, v in r.activations.items()})
    return {"bpm": None if r.bpm is None else float(r.bpm),
            "segments": [[float(s.start), float(s.end), str(s.label)] for s in r.segments]}


OPS = {"separate": separate, "sections": sections}


def main():
    # The libraries print; only answers may reach the pipe the app reads.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            answer = {"ok": True, **OPS[req["op"]](req)}
        except Exception as exc:  # noqa: BLE001 — the app falls back and logs it
            answer = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass
        answers.write(json.dumps(answer) + "\n")
        answers.flush()


if __name__ == "__main__":
    main()
