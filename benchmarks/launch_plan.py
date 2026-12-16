"""Inference-only launch plans. A plan never owns an input, output, stream or weight."""

import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch

# Use the graph schedule for warmup, checks and capture. Replay runs no Python dispatch.
GRAPH = ContextVar("triton_graph_warmup", default=False)


@contextmanager
def graph_warmup():
    token = GRAPH.set(True)
    try:
        yield
    finally:
        GRAPH.reset(token)


class Launch:
    """Reuse a compiled Triton grid for the same validated shape/device/dtype.

    All pointer arguments precede all constexpr arguments. Use Triton's
    compiled[grid] API so it still looks up the current stream on each call.
    A JIT launch is always used for non-16-byte-aligned views.
    """

    def __init__(self, kernel, grid, meta, warps, stages=1):
        self.grid = tuple(grid) + (1,) * (3 - len(grid))
        self.kernel = kernel
        self.jit = kernel[self.grid]
        self.meta = tuple(meta)
        self.warps = warps
        self.stages = stages
        self.bound = None
        self.fast = (
            os.getenv("TRITON_INTERPRET") != "1"
            and os.getenv("WBMM_FAST_LAUNCH", "1") != "0"
            and getattr(torch.version, "hip", None) is None
        )

    def __call__(self, x, weight, out, bias):
        # All kernels have the same four-pointer ABI. Avoid a generator
        # and a temporary args tuple on the hot Eager path.
        aligned = (
            self.fast
            and x.is_cuda
            and ((x.data_ptr() | weight.data_ptr() | out.data_ptr() | bias.data_ptr()) & 15) == 0
        )
        bound = self.bound
        if aligned and bound is not None:
            run, extra = bound
            run(x, weight, out, bias, *extra)
            return
        args = (x, weight, out, bias)
        compiled = self.jit(*args, *self.meta, num_warps=self.warps, num_stages=self.stages)
        if aligned and compiled is not None and hasattr(compiled, "__getitem__"):
            # Older launchers take tensors only. Newer launchers include
            # constexpr parameters in their signature. Unknown ABI -> JIT.
            sig = getattr(getattr(compiled, "src", None), "signature", None)
            if sig is None:
                import triton

                if not triton.__version__.startswith("2.3."):
                    self.fast = False
                    return
                extra = ()
            elif len(sig) == len(args):
                extra = ()
            elif len(sig) == len(args) + len(self.meta) and all(
                ty == "constexpr" for ty in list(sig.values())[len(args) :]
            ):
                extra = self.meta
            else:
                self.fast = False
                return
            self.bound = compiled[self.grid], extra
