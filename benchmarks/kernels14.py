"""Full 14x14 windows. Each kernel reads NCHW and writes its final output."""

import triton
import triton.language as tl

from .kernels import _finish


@triton.jit
def _base(m, c, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    nh, nw = H // 14, W // 14
    batch = m // (nh * nw)
    top, left = (m // nw % nh) * 14, (m % nw) * 14
    return ((batch * C + c) * H + top) * W + left


@triton.jit
def fold14(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
    FOLD: tl.constexpr,
    BK: tl.constexpr,
    LINEAR: tl.constexpr,
):
    # For very few windows a product [windows,196] @ [196,196]
    # leaves most of a tensor-core row tile unused. Fold output rows
    # into that tile. This uses the relative table directly and only
    # works for R. A general dense M need not have the same symmetry.
    #
    # For output row r, input iy = r + t - 13 gives weight row t.
    # Flatten the 27 x 14 band tightly. Only six of the 384 K slots
    # are padding, compared with 70 for a 16-wide input pitch.
    tl.static_assert(BM == 16 and FOLD == 16)
    tl.static_assert(ROWS == 1)
    c = tl.program_id(2)
    r = tl.arange(0, 16)
    col = tl.arange(0, 16)
    base = c * 196
    acc = tl.zeros((16, 16), tl.float32)
    for step in tl.static_range(384 // BK):
        k = step * BK + tl.arange(0, BK)
        if LINEAR:
            # H=W=14, so crossing a row boundary is a unit-stride load.
            # The six padded k values map past the last input for every r.
            idx = (r[:, None] - 13) * 14 + k[None, :]
            x = tl.load(X + base + idx, (idx >= 0) & (idx < 196), other=0.0)
            v = tl.minimum(k, 377)
            src = v + (v // 14) * 13
        else:
            t, ix = k // 14, k % 14
            iy = r[:, None] + t[None, :] - 13
            x = tl.load(X + base + iy * 14 + ix[None, :], (iy >= 0) & (iy < 14), other=0.0)
            src = tl.minimum(t, 26) * 27 + ix
        # Reverse output columns for ascending table reads.
        wt = tl.load(T + c * 729 + src[:, None] + tl.minimum(col, 13)[None, :])
        acc = tl.dot(tl.tensor.to(x, T.dtype.element_ty), wt, acc, allow_tf32=TF32)
    out = base + r[:, None] * 14 + (13 - col)[None, :]
    tl.store(Y + out, _finish(acc, T, BIAS, c, HAS_BIAS), (r[:, None] < 14) & (col[None, :] < 14))


@triton.jit
def stripe14(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
):
    # Two equal seven-row stripes. Decode a pair of input rows with
    # shifts and masks instead of dividing a running index by 14.
    c = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    base = _base(m, c, C, H, W)
    n = tl.arange(0, 128)
    ny = tl.program_id(1) * 7 + n // 16
    nx = n % 16
    write = (n < 112) & (nx < 14)
    # Unused weight lanes alias a valid address. Their input is zero
    # or their store is masked. No padded 196x196 matrix is allocated.
    sy = tl.minimum(ny, 13)
    sx = tl.minimum(nx, 13)
    # Reflect the destination through the center so R can be
    # addressed as src + dst, with ascending addresses along x.
    dst = sy * 27 + sx
    out = (13 - ny) * W + 13 - nx
    lane = tl.arange(0, 32)
    ix = lane % 16
    acc = tl.zeros((BM, 128), tl.float32)
    for pair in range(7):
        iy = pair * 2 + lane // 16
        addr = base[:, None] + (iy * W + ix)[None, :]
        x = tl.load(X + addr, (m[:, None] < ROWS) & (ix[None, :] < 14), other=0.0)
        src = iy * 27 + tl.minimum(ix, 13)
        idx = c * 729 + src[:, None] + dst[None, :]
        wt = tl.load(T + idx)
        acc = tl.dot(tl.tensor.to(x, T.dtype.element_ty), wt, acc, allow_tf32=TF32)
    result = _finish(acc, T, BIAS, c, HAS_BIAS)
    tl.store(Y + base[:, None] + out[None, :], result, (m[:, None] < ROWS) & write[None, :])


@triton.jit
def row14(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # Four neighboring outputs share a relative filter. Put their offsets
    # on the left of the dot product, leaving the cell origins on the right.
    # Round 238 input terms up to the next BK boundary.
    c = tl.program_id(2)
    lane = tl.arange(0, BM)
    m = tl.program_id(0) * (BM // 4) + lane // 4
    base = _base(m, c, C, H, W)
    n = tl.arange(0, 64)
    # Four rows at a time. Pack the 17x14 source span as 238 terms.
    # The last band overlaps the preceding band by two rows. Only the
    # nonoverlapping half is written, so every output has one owner.
    ry = lane % 4
    band, col = n // 16, n % 16
    origin = tl.minimum(4 * band, 10)
    dst = (10 - origin) * 27 + tl.minimum(col, 13)
    out = (base + ry * W)[:, None] + (origin * W + 13 - col)[None, :]
    write = (col[None, :] < 14) & ((band[None, :] < 3) | (ry[:, None] >= 2))
    acc = tl.zeros((BM, 64), tl.float32)
    for step in tl.static_range((238 + BK - 1) // BK):
        k = step * BK + tl.arange(0, BK)
        t, u = k // 14, k % 14
        iy = ry[:, None] + t[None, :] - 3
        valid = (iy >= 0) & (iy < 14)
        offset = iy * W + u[None, :]
        src = tl.minimum(t, 16) * 27 + u
        if ROWS % (BM // 4):
            valid = valid & (m[:, None] < ROWS)
        x = tl.load(X + base[:, None] + offset, valid, other=0.0)
        # Aliased lanes have zero input or a masked store. Every table
        # access stays in this channel's 27x27 table, including padding.
        weight = tl.load(T + c * 729 + src[:, None] + dst[None, :])
        acc = tl.dot(tl.tensor.to(x, T.dtype.element_ty), weight, acc, allow_tf32=TF32)
    tl.store(Y + out, _finish(acc, T, BIAS, c, HAS_BIAS), write & (m[:, None] < ROWS))


@triton.jit
def dense14(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Dense M may contain unrelated weights. Keep the contiguous 196
    # stride, reuse a window across a wide output tile and peel the last
    # four input terms. Tiling across windows is fastest varying for L2.
    c = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    base = _base(m, c, C, H, W)
    matrix = T + c * 38416
    acc = tl.zeros((BM, BN), tl.float32)
    for s in range(6):
        k = s * 32 + tl.arange(0, 32)
        addr = base[:, None] + ((k // 14) * W + k % 14)[None, :]
        if ROWS % BM == 0:
            x = tl.load(X + addr)
        else:
            x = tl.load(X + addr, m[:, None] < ROWS, other=0.0)
        wt = tl.load(matrix + k[:, None] * 196 + n[None, :], n[None, :] < 196, other=0.0)
        acc = tl.dot(tl.tensor.to(x, T.dtype.element_ty), wt, acc, allow_tf32=TF32)

    # The final submatrix uses a 16-term MMA with only four live inputs.
    j = tl.arange(0, 16)
    a = tl.load(
        X + base[:, None] + (13 * W + 10) + j[None, :], (m[:, None] < ROWS) & (j[None, :] < 4), other=0.0
    )
    w = tl.load(
        matrix + (192 + j[:, None]) * 196 + n[None, :], (j[:, None] < 4) & (n[None, :] < 196), other=0.0
    )
    acc = tl.dot(tl.tensor.to(a, T.dtype.element_ty), w, acc, allow_tf32=TF32)
    out = base[:, None] + ((n // 14) * W + n % 14)[None, :]
    tl.store(Y + out, _finish(acc, T, BIAS, c, HAS_BIAS), (m[:, None] < ROWS) & (n[None, :] < 196))


@triton.jit
def _packed_dot(T, x, acc, first, n, TF32: tl.constexpr):
    # All 16 lanes are defined in P, even the two unused output columns.
    wt = tl.load(T + first[:, None] + n[None, :])
    return tl.dot(x, wt, acc, allow_tf32=TF32)


@triton.jit
def band14(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
    F: tl.constexpr,
    BK: tl.constexpr,
    PACKED: tl.constexpr,
):
    # A row in A owns one of F vertical offsets in a window. Only the
    # origin of the output band is needed to index the weights in B.
    # iy = t + r - F + 1, oy = origin + r
    # R row = 14 - F + t - origin, P row = 12 + F - t + origin.
    tl.static_assert(F == 2 or F == 4)
    BN: tl.constexpr = 256 // F
    NT: tl.constexpr = 13 + F
    c = tl.program_id(2)
    lane = tl.arange(0, BM)
    m = tl.program_id(0) * (BM // F) + lane // F
    r = lane % F
    base = _base(m, c, C, H, W)
    n = tl.arange(0, BN)
    band, column = n // 16, n % 16
    origin = tl.minimum(band * F, 14 - F)
    if PACKED:
        # The low four bits of the column tile index select an aligned
        # 16-element row in P. Lanes 14 and 15 are padded.
        dst = origin * 16 + column
        ox = column
    else:
        dst = (14 - F - origin) * 27 + tl.minimum(column, 13)
        ox = 13 - column
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(tl.cdiv(NT * 14, BK)):
        k = step * BK + tl.arange(0, BK)
        t, ix = k // 14, k % 14
        iy = r[:, None] + t[None, :] - (F - 1)
        valid = (iy >= 0) & (iy < 14)
        if ROWS % (BM // F):
            valid = valid & (m[:, None] < ROWS)
        a = tl.load(X + base[:, None] + iy * W + ix[None, :], valid, other=0.0)
        # For t >= NT, iy >= 14 for all rows. Alias unused weights safely.
        tt = tl.minimum(t, NT - 1)
        if PACKED:
            src = c * 6048 + (ix * 27 + NT - 1 - tt) * 16
        else:
            src = c * 729 + tt * 27 + ix
        wt = tl.load(T + src[:, None] + dst[None, :])
        acc = tl.dot(tl.tensor.to(a, T.dtype.element_ty), wt, acc, allow_tf32=TF32)

    # With F=4 the last band starts at 10 and owns only rows 12,13.
    # With F=2 the eighth band is empty.
    y = r[:, None] + origin[None, :]
    valid = (m[:, None] < ROWS) & (column[None, :] < 14)
    valid = valid & (y >= (band * F)[None, :])
    tl.store(Y + base[:, None] + y * W + ox[None, :], _finish(acc, T, BIAS, c, HAS_BIAS), valid)


@triton.jit
def packed14(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
    SPAN: tl.constexpr,
    PAIRS: tl.constexpr,
):
    # P[c, ix, 13-iy+oy, ox] equals R[c, 13+iy-oy, 13+ix-ox].
    # Both load strategies consume the same compact buffer.
    c = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    base = _base(m, c, C, H, W)
    half = tl.program_id(1)
    n = tl.arange(0, 128)
    if SPAN:
        # Read contiguous 8-row spans at 0 and 6. Each owns seven
        # rows. All loads stay within the same 14-row slice of P.
        start = c * 6048 + half * 96
        columns = n
        oy = half * 6 + n // 16
        owned = (n >= half * 16) & (n < 112 + half * 16)
    else:
        # Previous winning schedule. The last row aliases a safe
        # address and its store is masked.
        start = c * 6048
        columns = half * 112 + tl.minimum(n // 16, 6) * 16 + n % 16
        oy = columns // 16
        owned = n < 112
    acc = tl.zeros((BM, 128), tl.float32)
    steps: tl.constexpr = 7 if PAIRS else 6
    for step in range(steps):
        lane = tl.arange(0, 32)
        if PAIRS:
            # Two input rows per iteration. The two masked columns of
            # each row make the reduction regular and remove the tail.
            iy, ix = step * 2 + lane // 16, lane % 16
            mask = ix[None, :] < 14
            if ROWS % BM:
                mask = mask & (m[:, None] < ROWS)
            x = tl.load(X + base[:, None] + (iy * W + ix)[None, :], mask, other=0.0)
            ix = tl.minimum(ix, 13)
        else:
            k = step * 32 + lane
            iy, ix = k // 14, k % 14
            if W == 14:
                offset = k
            else:
                offset = iy * W + ix
            if ROWS % BM:
                x = tl.load(X + base[:, None] + offset[None, :], m[:, None] < ROWS, other=0.0)
            else:
                x = tl.load(X + base[:, None] + offset[None, :])
        first = start + (ix * 27 + 13 - iy) * 16
        acc = _packed_dot(T, tl.tensor.to(x, T.dtype.element_ty), acc, first, columns, TF32)
    if not PAIRS:
        j = tl.arange(0, 16)
        x = tl.load(
            X + base[:, None] + 13 * W + 10 + j[None, :], (m[:, None] < ROWS) & (j[None, :] < 4), other=0.0
        )
        first = start + (10 + tl.minimum(j, 3)) * 432
        acc = _packed_dot(T, tl.tensor.to(x, T.dtype.element_ty), acc, first, columns, TF32)
    ox = n % 16
    live = (m[:, None] < ROWS) & (owned & (ox < 14))[None, :]
    out = base[:, None] + (oy * W + ox)[None, :]
    tl.store(Y + out, _finish(acc, T, BIAS, c, HAS_BIAS), live)
