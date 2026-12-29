"""
stems/demucs_mps.py — ``python -m demucs`` for the Apple GPU.

Run as a script by stems/separate.py in place of ``-m demucs`` when the device
is ``mps``; it takes the same arguments. Two differences:

* torch 2.5.1 refuses a convolution on the GPU when any side of its result is
  over 65,536, and htdemucs's outermost time layers are 85,995 samples long
  (343,984 at the output). PYTORCH_ENABLE_MPS_FALLBACK does not help: the
  operator exists, it just raises. ``conv1d`` / ``conv_transpose1d`` below cut
  such a call into pieces along time that give the same samples as one call
  (tests/test_mac_gpu.py), so the work stays on the GPU.
* The result is checked before it is written: a GPU run that is not finite, or
  whose sources do not add up to the song, exits with an error so the caller
  separates on the CPU instead of storing bad stems.
"""
import torch
import torch.nn.functional as F

LIMIT = 1 << 16
# The four sources sum to the mix with a small residual; more than this share
# of the mix's energy left over is a broken run, not a hard song.
MAX_RESIDUAL = 0.5

_conv1d = F.conv1d
_conv_transpose1d = F.conv_transpose1d


def _one(v):
    return int(v[0]) if isinstance(v, (tuple, list)) else v


def conv1d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """F.conv1d, in pieces no longer than LIMIT on either side."""
    s, p, d = _one(stride), _one(padding), _one(dilation)
    span = d * (weight.shape[-1] - 1) + 1
    length = x.shape[-1]
    if x.device.type == "cpu" or isinstance(p, str) or length <= LIMIT:
        return _conv1d(x, weight, bias, stride, padding, dilation, groups)
    total = (length + 2 * p - span) // s + 1
    step = max(1, (LIMIT - span) // s)
    out = []
    for a in range(0, total, step):
        b = min(total, a + step)
        lo, hi = a * s - p, (b - 1) * s - p + span
        piece = x[..., max(0, lo):min(length, hi)].contiguous()
        if lo < 0 or hi > length:
            piece = F.pad(piece, (max(0, -lo), max(0, hi - length)))
        out.append(_conv1d(piece, weight, bias, s, 0, d, groups))
    return torch.cat(out, dim=-1)


def conv_transpose1d(x, weight, bias=None, stride=1, padding=0, output_padding=0,
                     groups=1, dilation=1):
    """F.conv_transpose1d by overlap-add, in pieces no longer than LIMIT."""
    s, p, op, d = _one(stride), _one(padding), _one(output_padding), _one(dilation)
    span = d * (weight.shape[-1] - 1) + 1
    length = x.shape[-1]
    full = (length - 1) * s + span
    if x.device.type == "cpu" or max(length, full + op) <= LIMIT:
        return _conv_transpose1d(x, weight, bias, stride, padding, output_padding,
                                 groups, dilation)
    step = max(1, (LIMIT - span) // s)
    out = x.new_zeros((*x.shape[:-2], weight.shape[1] * groups, full + op))
    for a in range(0, length, step):
        piece = _conv_transpose1d(x[..., a:a + step].contiguous(), weight, None,
                                  s, 0, 0, groups, d)
        out[..., a * s:a * s + piece.shape[-1]] += piece
    if bias is not None:
        out += bias[:, None]
    return out[..., p:full + op - p]


def check_sources(mix, sources) -> None:
    """RuntimeError unless ``sources`` (source, channel, time) are finite and
    add up to ``mix`` (channel, time)."""
    if not torch.isfinite(mix).all():
        return                      # a silent file: Demucs' own division by 0
    if not torch.isfinite(sources).all():
        raise RuntimeError("the GPU returned samples that are not finite")
    left = float((mix - sources.sum(0)).pow(2).mean())
    if left > MAX_RESIDUAL * float(mix.pow(2).mean()):
        raise RuntimeError("the GPU's stems do not add up to the song")


def main(argv=None) -> None:
    import demucs.separate as ds
    F.conv1d, F.conv_transpose1d = conv1d, conv_transpose1d
    apply_model = ds.apply_model

    def checked(model, mix, **kw):
        out = apply_model(model, mix, **kw)
        check_sources(mix[0].cpu(), out[0].cpu())
        return out

    ds.apply_model = checked
    ds.main(argv)


if __name__ == "__main__":
    main()
