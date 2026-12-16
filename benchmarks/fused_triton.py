"""Frozen WBMM inference. Prepare once and launch one Triton kernel per forward."""

from functools import lru_cache

import torch

from . import kernels, kernels14
from .launch_plan import GRAPH, Launch
from .operators import expand, pack14, position_index
from .policy import prepared_elements, select_schedule

_KERNELS = {
    fn.__name__: fn
    for fn in (
        kernels._window_dot,
        kernels.window7,
        kernels14.fold14,
        kernels14.row14,
        kernels14.stripe14,
        kernels14.dense14,
        kernels14.packed14,
        kernels14.band14,
    )
}


class MatrixBudget:
    """One allocation budget per operator or per model adapter, in forward order."""

    def __init__(self, mib=256):
        if mib < 0:
            raise ValueError("Use a nonnegative preparation budget")
        self.limit = int(mib * 2**20)
        self.used = 0

    def fits(self, size):
        return self.used + size <= self.limit

    def retain(self, tensor):
        size = tensor.numel() * tensor.element_size()
        if not self.fits(size):
            raise RuntimeError("WBMM matrix cache budget exceeded")
        self.used += size


@lru_cache(maxsize=512)
def launch_for(schedule, device, x_dtype, wt_dtype, bias_dtype):
    # A compiled launcher is specialized to the pointer types and device.
    # It does not retain the actual input, output, weights or stream.
    return Launch(_KERNELS[schedule.kernel], schedule.grid, schedule.meta, schedule.warps, schedule.stages)


def _validate(x, weight, window, bias):
    if not x.is_cuda or x.ndim != 4 or not x.is_contiguous() or min(x.shape) < 1:
        raise ValueError("Expected nonempty contiguous CUDA NCHW")
    if not isinstance(window, int) or not 1 <= window <= 32:
        raise ValueError("Expected a square window with side 1 to 32")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Use float16, bfloat16 or float32 weights")
    if x.dtype not in (torch.float32, weight.dtype):
        raise ValueError("Input must match weight dtype or use float32 storage")
    c, d = x.shape[1], window * window
    dense = weight.ndim == 3
    expected = (c, d, d) if dense else (c, (2 * window - 1) ** 2)
    if tuple(weight.shape) != expected or weight.numel() >= 2**31 or c > 65535:
        raise ValueError(f"Expected weights {expected}, <2^31 elements, C <= 65535")
    if bias is not None and (bias.shape != (c,) or bias.dtype not in (torch.float32, weight.dtype)):
        raise ValueError("Bias must have shape [C] and float32 or weight dtype")
    for t in (x, weight, bias):
        if t is not None:
            if not t.is_contiguous() or t.device != x.device:
                raise ValueError("Contiguous tensors on one device required")
            if torch.is_grad_enabled() and t.requires_grad:
                raise RuntimeError("Use no_grad or inference_mode for WBMM inference")


class PreparedWBMM:
    """Bind frozen R [C,(2s-1)^2] or M [C,s²,s²] and optional [C] bias.

    Rebuild after weight changes. Reuse across calls on the same CUDA device.
    The graph context selects the schedule during warmup and capture.
    """

    def __init__(self, weight, window=7, bias=None, *, cache_mib=256, budget=None, tune=False):
        self.weight, self.window, self.bias = weight, window, bias
        self.budget = MatrixBudget(cache_mib) if budget is None else budget
        self.tune = tune
        self.matrix = None
        self.key = self.plan = self.launch = None
        self.active = weight

    @property
    def matrix_mib(self):
        if self.matrix is None:
            return 0.0
        return self.matrix.numel() * self.matrix.element_size() / 2**20

    def _bind(self, x, graph, tf32):
        weight, window, bias = self.weight, self.window, self.bias
        _validate(x, weight, window, bias)
        elements = prepared_elements(x.shape[1], window)
        fits = self.matrix is not None or self.budget.fits(elements * weight.element_size())
        can_prepare = elements < 2**31 and fits
        major, minor = torch.cuda.get_device_capability(x.device)
        plan = select_schedule(
            tuple(x.shape),
            window,
            graph=graph,
            tf32=tf32,
            has_bias=bias is not None,
            dense_input=weight.ndim == 3,
            allow_cache=can_prepare,
            sm=10 * major + minor,
        )
        prepared = self.matrix

        def resolve(layout):
            nonlocal prepared
            if layout == "R" or weight.ndim == 3:
                return weight
            if prepared is None:
                if not can_prepare:
                    raise RuntimeError("WBMM weight preparation exceeds the requested budget")
                prepared = (
                    pack14(weight)
                    if layout == "P"
                    else expand(weight, position_index(window, weight.device), window)
                )
            return prepared

        if self.tune and window == 14:
            from .tuning import tune14

            plan = tune14(
                plan, x, resolve, bias, graph, launch_for, allow_packed=can_prepare and weight.ndim == 2
            )
        active = resolve(plan.layout)
        # A P trial may lose to R. Only a retained weight consumes budget.
        if self.matrix is None and prepared is not None and active is prepared:
            self.budget.retain(prepared)
            self.matrix = prepared
        self.launch = launch_for(plan, x.device, x.dtype, weight.dtype, None if bias is None else bias.dtype)
        self.active, self.plan = active, plan

    def bind_eager(self, x):
        """Create a fixed-buffer Eager callable after this shape has been warmed.

        Keep x, weights, precision and CUDA device fixed. Input contents can
        change in place. Return None when the general launcher is required.
        The compiled launcher still looks up the current stream each call.
        """
        if self.key is None or self.launch.bound is None or not self.launch.fast:
            return None
        shape, dtype, graph, tf32 = self.key
        if (
            graph
            or x.device != self.weight.device
            or x.shape != shape
            or x.dtype != dtype
            or not x.is_contiguous()
        ):
            return None
        weight = self.active
        bias = self.bias if self.bias is not None else weight
        address = x.data_ptr()
        if (address | weight.data_ptr() | bias.data_ptr()) & 15:
            return None
        run, extra = self.launch.bound
        launch = self.launch
        device_index = x.device.index
        empty_like = torch.empty_like
        out_type = bias.dtype
        check_tf32 = weight.dtype == torch.float32

        def fixed():
            if torch.is_grad_enabled() or torch.cuda.current_device() != device_index:
                raise RuntimeError("Use the original CUDA device with gradients disabled")
            if x.data_ptr() != address or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
                raise RuntimeError("Eager source storage or metadata changed. Recreate Execution.")
            if check_tf32 and torch.backends.cuda.matmul.allow_tf32 != tf32:
                raise RuntimeError("Precision changed. Recreate Execution.")
            # As in normal Eager inference each call returns fresh storage.
            out = empty_like(x, dtype=out_type)
            if out.data_ptr() & 15:
                launch(x, weight, out, bias)
            else:
                run(x, weight, out, bias, *extra)
            return out

        return fixed

    def __call__(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("Use torch.no_grad() or torch.inference_mode() for WBMM inference")
        device = x.device
        if device != self.weight.device or not x.is_cuda or torch.cuda.current_device() != device.index:
            raise ValueError("Use the CUDA device holding the prepared weights")
        if not x.is_contiguous():
            x = x.contiguous()
        graph = GRAPH.get()
        tf32 = self.weight.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32
        key = (x.shape, x.dtype, graph, tf32)
        if self.key != key:
            self._bind(x, graph, tf32)
            self.key = key
        weight, bias = self.active, self.bias
        out = torch.empty_like(x, dtype=weight.dtype if bias is None else bias.dtype)
        # The bias-free specialization never reads its last pointer.
        self.launch(x, weight, out, weight if bias is None else bias)
        return out


def fused_wbmm(x, weight, window=7, *, bias=None):
    """One-off inference. Use PreparedWBMM to reuse a matrix across calls."""
    if not x.is_cuda:
        raise ValueError("Expected a CUDA input")
    with torch.cuda.device(x.device):
        return PreparedWBMM(weight, window, bias)(x)
