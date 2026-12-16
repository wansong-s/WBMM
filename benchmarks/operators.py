"""Frozen weight preparation, the DW baseline and untimed correctness checks."""

import torch
import torch.nn.functional as F


def make_weight(channels, size, seed, device, dtype):
    gen = torch.Generator().manual_seed(seed + size)
    table = torch.randn(channels, (2 * size - 1) ** 2, generator=gen) * 0.02
    return table.to(device=device, dtype=dtype)


def position_index(w, device):
    p = torch.arange(w * w, device=device)
    encoded = (p // w) * (2 * w - 1) + p % w
    return (encoded[:, None] - encoded[None, :] + (w - 1) * (2 * w)).flatten()


def expand(table, index, w):
    return table.index_select(1, index).view(table.size(0), w * w, w * w)


def pack14(table):
    """Pack one 27x27 relative table per channel for contiguous 16-lane reads.

    Fix input x and shift the read origin by input y. The resulting 14
    consecutive rows cover every output y. Only 14 lanes of each row are live.
    This is a one-time weight transform, independent of activation values.
    """
    if table.ndim != 2 or table.shape[1] != 729:
        raise ValueError("Expected [C,729] for a 14x14 window")
    ix = torch.arange(14, device=table.device)[:, None, None]
    t = torch.arange(27, device=table.device)[None, :, None]
    ox = torch.arange(16, device=table.device)[None, None, :]
    offsets = (26 - t) * 27 + ix + 13 - ox.clamp_max(13)
    packed = table.index_select(1, offsets.flatten()).view(-1, 14, 27, 16)
    packed[..., 14:].zero_()
    return packed


def pad(x, w):
    h, width = x.shape[-2:]
    if h % w or width % w:
        return F.pad(x, (0, -width % w, 0, -h % w))
    return x


def depthwise(channels, kernel, seed, device, dtype, *, bias=False):
    """Native per-channel convolution, initialized identically across execution modes."""
    if kernel <= 0 or kernel % 2 == 0:
        raise ValueError("The depthwise side must be positive and odd")
    # Construct on CPU without advancing the model or input RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed((seed + kernel) % (2**63))
        conv = torch.nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels, bias=bias)
    return conv.eval().requires_grad_(False).to(device=device, dtype=dtype)


def reference(x, matrix, w):
    """Untimed numerical oracle only. Unfold also covers partial border windows."""
    b, c, h, width = x.shape
    z = pad(x, w).unfold(2, w, w).unfold(3, w, w)
    nh, nw = z.shape[2:4]
    packed = z.transpose(0, 1).reshape(c, -1, w * w)
    out = torch.bmm(packed, matrix)
    out = out.view(c, b, nh, nw, w, w).permute(1, 0, 2, 4, 3, 5)
    return out.reshape(b, c, nh * w, nw * w)[:, :, :h, :width]


TOLERANCES = {"fp32": (2e-5, 1e-4), "fp16": (0.003, 0.003), "bf16": (0.02, 0.02), "tf32": (0.004, 0.004)}


def check(x, y, weight, size, precision, *, dw=False):
    """Check every element with bounded scratch space, including large batches."""
    if y.shape != x.shape or y.device != x.device or y.dtype != x.dtype or not y.is_contiguous():
        raise AssertionError("Wrong output shape, device, dtype or NCHW contiguity")
    atol, rtol = TOLERANCES[precision]
    most = torch.zeros((), dtype=torch.float32, device=x.device)
    bad = torch.zeros((), dtype=torch.bool, device=x.device)
    if not dw:
        matrix = expand(weight, position_index(size, x.device), size)
    step = max(1, (8 * 1024 * 1024) // x[0].numel())
    for start in range(0, x.size(0), step):
        sl = slice(start, start + step)
        if dw:
            target = F.conv2d(x[sl], weight, padding=size // 2, groups=x.size(1))
        else:
            target = reference(x[sl], matrix, size)
        delta = (y[sl].float() - target.float()).abs()
        most = torch.maximum(most, delta.amax())
        bad.logical_or_(~(delta <= (atol + rtol * target.float().abs())).all())
    err = most.item()
    if bad.item() or not torch.isfinite(most).item():
        raise AssertionError(f"Output mismatch, max_abs={err:.6g}, atol={atol}, rtol={rtol}")
    return err
