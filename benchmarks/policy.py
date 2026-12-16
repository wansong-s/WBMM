"""Shape policy and bounded 14x14 tuning candidates. This module also works without PyTorch."""

from dataclasses import dataclass


def _ceil(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class Schedule:
    layout: str
    name: str
    kernel: str
    grid: tuple
    meta: tuple
    warps: int
    stages: int = 1

    @property
    def label(self):
        return f"{self.layout}/{self.name}"


def prepared_elements(c, window):
    """Extra storage needed for one prepared relative table, in elements."""
    return c * (14 * 27 * 16 if window == 14 else window**4)


def _packed(prefix, tf32, m, *, span=False, pairs=False, stages=2):
    _, rows, c, _, _ = prefix
    kind = "pairs" if pairs else "linear"
    name = f"span14-{kind}-{m}x128-4w-{stages}s" if span else f"packed14-{m}x128-4w"
    return Schedule("P", name, "packed14", (_ceil(rows, m), 2, c), prefix + (tf32, m, span, pairs), 4, stages)


def _band(prefix, tf32, fold, m, k, packed):
    _, rows, c, _, _ = prefix
    warps = 2 if m == 16 and fold == 4 else 4
    return Schedule(
        "P" if packed else "R",
        f"band14-f{fold}-{m}x{k}-{warps}w",
        "band14",
        (_ceil(rows, m // fold), 1, c),
        prefix + (tf32, m, fold, k, packed),
        warps,
        2,
    )


def _fold(prefix, tf32, k, warps, linear=False):
    tag = "flat14" if linear else "fold14"
    return Schedule(
        "R",
        f"{tag}-16x16x{k}-{warps}w",
        "fold14",
        (1, 1, prefix[2]),
        prefix + (tf32, 16, 16, k, linear),
        warps,
    )


def candidates(plan, *, allow_packed=False):
    """Always test the initial tile first. Explicitly opt into a new weight allocation."""
    choices = [plan]
    if plan.kernel not in ("packed14", "row14", "fold14", "stripe14"):
        return tuple(choices)
    prefix, tf32 = plan.meta[:5], plan.meta[5]
    _, rows, c, _, _ = prefix
    if plan.kernel == "packed14":
        # V6 picked 64x128 on both GPUs. Concentrate trials near that tile.
        choices.extend(
            (
                _packed(prefix, tf32, 64, span=True),
                _packed(prefix, tf32, 64, span=True, pairs=True),
                _packed(prefix, tf32, 64, span=True, stages=1),
                _packed(prefix, tf32, 32),
            )
        )
    elif plan.kernel == "row14":
        m, warps = (16, 2) if rows <= 4 else (32, 4)
        for k in (16, 32):
            choices.append(
                Schedule(
                    "R",
                    f"row14-{m}x{k}-{warps}w",
                    "row14",
                    (_ceil(rows, m // 4), 1, c),
                    prefix + (tf32, m, k),
                    warps,
                )
            )
        # Try a looped implementation in addition to the unrolled baseline.
        wide_m = 64 if rows > 8 else m
        choices.append(_band(prefix, tf32, 4, wide_m, 16, False))
        if allow_packed:
            choices.append(_band(prefix, tf32, 4, wide_m, 16, True))
            choices.append(_band(prefix, tf32, 4, m, 32, True))
            if rows > 4:
                choices.append(_band(prefix, tf32, 2, 32, 16, True))
                choices.append(_packed(prefix, tf32, 16, span=True))
    elif plan.kernel == "fold14":
        choices.extend(
            _fold(prefix, tf32, k, warps, linear)
            for k, warps, linear in (
                (32, 1, False),
                (64, 2, False),
                (32, 2, False),
                (32, 1, True),
                (64, 2, True),
            )
        )
    elif plan.kernel == "stripe14":
        for m, warps in ((16, 2), (32, 4), (64, 4)):
            if m <= 2 * rows:
                choices.append(
                    Schedule(
                        "R",
                        f"stripe14-{m}-{warps}w",
                        "stripe14",
                        (_ceil(rows, m), 2, c),
                        prefix + (tf32, m),
                        warps,
                        2,
                    )
                )
        if tf32 and plan.meta[-1] == 32:
            # The one-stage version reduces register pressure on SM120.
            choices.append(Schedule("R", "stripe14-32-4w-1s", "stripe14", plan.grid, plan.meta, 4, 1))
        if allow_packed:
            m = 32 if rows <= 32 else 64
            choices.extend(
                (
                    _packed(prefix, tf32, m),
                    _packed(prefix, tf32, m, span=True),
                    _packed(prefix, tf32, m, span=True, pairs=True),
                )
            )
    return tuple(dict.fromkeys(choices))


def select_schedule(
    shape, window, *, graph=False, tf32=False, has_bias=False, dense_input=False, allow_cache=True, sm=None
):
    """Select a single Triton launch, including grid and constexpr arguments.

    A10G and RTX 5090 sweeps inform the initial tiles. A user-supplied dense matrix may lack relative symmetry.
    """
    b, c, h, w = shape
    if not 1 <= window <= 32 or min(shape) <= 0 or c > 65535:
        raise ValueError("Expected positive NCHW, C <= 65535 and a window side of 1 to 32")
    rows = b * _ceil(h, window) * _ceil(w, window)
    if rows > 2**31 - 128:
        raise ValueError("Too many windows per channel")
    wide = (b + 128) * c * (h + window) * (w + window) >= 2**31
    full = h % window == 0 and w % window == 0
    prefix = (has_bias, rows, c, h, w)
    m = 16 if rows <= 16 else (32 if rows <= 32 else 64)
    warps = 2 if m == 16 else 4

    crop = window == 14 and h == w == 7 and not dense_input
    if (window == 7 or crop) and not wide:
        dense = dense_input or (not crop and allow_cache and (rows <= 4 or (graph and rows <= 64)))
        vector = rows <= 4 and not tf32
        if vector:
            # There is no row mask in the unrolled vector loop.
            m = 2 if rows % 2 == 0 and c >= 128 else 1
            warps = 4
        op = "mv" if vector else "dot"
        return Schedule(
            "M" if dense else "R",
            ("crop14-" if crop else "") + f"lanes7-{op}{m}-{warps}w",
            "window7",
            (_ceil(rows, m), 1, c),
            prefix + (dense, tf32, m, vector, 27 if crop else 13),
            warps,
        )

    if window == 14 and full and not wide:
        if not dense_input and allow_cache and rows >= 64:
            # All 40 large FP16/TF32 results across A10G and RTX 5090
            # used the two-stripe tile, including widths 14 and 56.
            return _packed(prefix, tf32, 64)
        if dense_input:
            m, n = (64, 128) if w == 28 else (32, 256)
            return Schedule(
                "M",
                f"dense14-{m}x{n}-4w",
                "dense14",
                (_ceil(rows, m), _ceil(196, n), c),
                prefix + (tf32, m, n),
                4,
                2,
            )
        if rows == 1:
            # An unspecified target uses the portable preview schedule.
            prefer64 = not tf32 if sm == 86 else graph
            return _fold(prefix, tf32, 64, 2) if prefer64 else _fold(prefix, tf32, 32, 1)
        if rows <= 16:
            m, warps = (16, 2) if rows <= 4 else (32, 4)
            # The two devices preferred different reduction lengths.
            k = 32 if sm == 120 else 16
            return Schedule(
                "R",
                f"row14-{m}x{k}-{warps}w",
                "row14",
                (_ceil(rows, m // 4), 1, c),
                prefix + (tf32, m, k),
                warps,
            )
        m = 32 if rows < 64 else 64
        return Schedule("R", f"stripe14-{m}-4w", "stripe14", (_ceil(rows, m), 2, c), prefix + (tf32, m), 4, 2)

    # Mask partial windows, support large NCHW offsets and respect the cache cap.
    k = 16 if window == 14 and rows < 32 else 32
    return Schedule(
        "M" if dense_input else "R",
        f"dot-{m}x64x{k}-{warps}w",
        "_window_dot",
        (_ceil(rows, m), _ceil(window**2, 64), c),
        prefix + (window, dense_input, tf32, wide, m, 64, k),
        warps,
        2,
    )
