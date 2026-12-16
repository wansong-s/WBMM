"""Single-launch WBMM on NCHW. Each program owns disjoint output elements."""

import triton
import triton.language as tl


@triton.jit
def _finish(acc, T, BIAS, c, HAS_BIAS: tl.constexpr):
    # Match matmul output rounding before adding the folded BN bias, even
    # when the surrounding model uses float32 residuals with half weights.
    if HAS_BIAS:
        out = tl.tensor.to(acc, T.dtype.element_ty)
        return tl.tensor.to(out, tl.float32) + tl.load(BIAS + c)
    else:
        return acc


@triton.jit
def _weights(T, channel, k, n, WS: tl.constexpr, DENSE: tl.constexpr):
    # k is the input position and n is the output position. The sign matters.
    d = WS * WS
    if DENSE:
        offset = channel * (d * d) + k[:, None] * d + n[None, :]
    else:
        pitch = 2 * WS - 1
        src = (k // WS) * pitch + k % WS
        dst = (n // WS) * pitch + n % WS
        center = (WS - 1) * (pitch + 1)
        offset = channel * (pitch * pitch) + center + src[:, None] - dst[None, :]
    return tl.load(T + offset, (k[:, None] < d) & (n[None, :] < d), other=0.0)


@triton.jit
def _window_dot(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    WS: tl.constexpr,
    DENSE: tl.constexpr,
    TF32: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # m indexes (batch, window row, window column). Channel is the BMM batch.
    c = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    nh = tl.cdiv(H, WS)
    nw = tl.cdiv(W, WS)
    b = m // (nh * nw)
    top = (m // nw % nh) * WS
    left = (m % nw) * WS
    if WIDE:
        b = tl.tensor.to(b, tl.int64)
    base = ((b * C + c) * H + top) * W + left
    d = WS * WS
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for step in range(tl.cdiv(d, BK)):
        k = step * BK + tl.arange(0, BK)
        ix = base[:, None] + ((k // WS) * W + k % WS)[None, :]
        valid = (m[:, None] < ROWS) & (k[None, :] < d)
        if H % WS != 0:
            valid = valid & (top[:, None] + k[None, :] // WS < H)
        if W % WS != 0:
            valid = valid & (left[:, None] + k[None, :] % WS < W)
        a = tl.load(X + ix, valid, other=0.0)
        weight = _weights(T, c, k, n, WS, DENSE)
        acc = tl.dot(tl.tensor.to(a, T.dtype.element_ty), weight, acc, allow_tf32=TF32)

    out = base[:, None] + ((n // WS) * W + n % WS)[None, :]
    write = (m[:, None] < ROWS) & (n[None, :] < d)
    if H % WS != 0:
        write = write & (top[:, None] + n[None, :] // WS < H)
    if W % WS != 0:
        write = write & (left[:, None] + n[None, :] % WS < W)
    tl.store(Y + out, _finish(acc, T, BIAS, c, HAS_BIAS), write)


@triton.jit
def _base7(m, c, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    nh, nw = tl.cdiv(H, 7), tl.cdiv(W, 7)
    b = m // (nh * nw)
    top, left = (m // nw % nh) * 7, (m % nw) * 7
    base = ((b * C + c) * H + top) * W + left
    return base, top, left


@triton.jit
def window7(
    X,
    T,
    Y,
    BIAS,
    HAS_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    DENSE: tl.constexpr,
    TF32: tl.constexpr,
    BM: tl.constexpr,
    VECTOR: tl.constexpr,
    PITCH: tl.constexpr,
):
    # Encode the 49 pixels on an 8x8 logical grid so that coordinate
    # decoding is shifts and masks. No padded input, matrix or output buffer.
    c = tl.program_id(2)
    u = tl.arange(0, 64)
    i, j = u // 8, u % 8
    live = (i < 7) & (j < 7)
    linear = i * W + j
    if DENSE:
        q = i * 7 + j
        offset = c * 2401 + q[:, None] * 49 + q[None, :]
    else:
        # A single 7x7 map inside a 14x14 window uses just the central
        # offsets of R. Out-of-map positions multiply zero and need no lanes.
        q = i * PITCH + j
        area = PITCH * PITCH
        offset = c * area + area // 2 + q[:, None] - q[None, :]
    wt = tl.load(T + offset, live[:, None] & live[None, :], other=0.0)
    if VECTOR:
        # Reuse the loaded weights for one or two independent windows.
        # This avoids padding a short batch of products to a 16-row MMA.
        matrix = tl.tensor.to(wt, tl.float32)
        for lane in tl.static_range(BM):
            m = tl.program_id(0) * BM + lane
            base, top, left = _base7(m, c, C, H, W)
            valid = live
            if H % 7 != 0:
                valid = valid & (i + top < H)
            if W % 7 != 0:
                valid = valid & (j + left < W)
            a = tl.load(X + base + linear, valid, other=0.0)
            a = tl.tensor.to(a, T.dtype.element_ty)
            result = tl.sum(tl.tensor.to(a, tl.float32)[:, None] * matrix, axis=0)
            tl.store(Y + base + linear, _finish(result, T, BIAS, c, HAS_BIAS), valid)
    else:
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        base, top, left = _base7(m, c, C, H, W)
        idx = base[:, None] + linear[None, :]
        mask = (m[:, None] < ROWS) & live[None, :]
        if H % 7 != 0:
            mask = mask & (i[None, :] + top[:, None] < H)
        if W % 7 != 0:
            mask = mask & (j[None, :] + left[:, None] < W)
        a = tl.load(X + idx, mask, other=0.0)
        result = tl.dot(tl.tensor.to(a, T.dtype.element_ty), wt, allow_tf32=TF32)
        tl.store(Y + idx, _finish(result, T, BIAS, c, HAS_BIAS), mask)
