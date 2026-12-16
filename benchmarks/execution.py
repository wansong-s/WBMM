"""Matched fixed-buffer Eager and CUDA Graph execution for inference."""

import math
import time
from statistics import median

import torch

from .common import input_copy
from .launch_plan import graph_warmup


class Execution:
    """Own one source tensor. Change its values in place, never its storage.

    A replay returns views of the captured output. Clone any values that
    must survive another invocation. The optional copy is a graph node.
    """

    def __init__(self, operation, x, mode, refresh="none", *, track_capture=False):
        self.operation = operation
        self.source = x
        self.copy = input_copy(mode, refresh)
        self.static = x.clone() if self.copy else x
        self.graph = None
        self.capture_peak_allocated_mib = ""
        self.fixed = None
        if mode == "graph":
            if not x.is_cuda:
                raise ValueError("CUDA Graph requires CUDA")
            with torch.cuda.device(x.device), graph_warmup():
                # Compile and prepare any frozen matrix before capture.
                operation(self.static)
                current = torch.cuda.current_stream(x.device)
                side = torch.cuda.Stream(device=x.device)
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    for _ in range(3):
                        operation(self.static)
                current.wait_stream(side)
                self.graph = torch.cuda.CUDAGraph()
                # Exclude compilation, tuning and warmup. Some intermediates
                # are freed during capture and absent from replay counters.
                if track_capture:
                    torch.cuda.synchronize(x.device)
                    torch.cuda.reset_peak_memory_stats(x.device)
                with torch.cuda.graph(self.graph, stream=side):
                    if self.copy:
                        self.static.copy_(x)
                    self.output = operation(self.static)
                if track_capture:
                    torch.cuda.synchronize(x.device)
                    self.capture_peak_allocated_mib = torch.cuda.max_memory_allocated(x.device) / 2**20
        else:
            operation(self.static)
            bind = getattr(operation, "bind_eager", None)
            if bind is not None:
                self.fixed = bind(self.static)

    def __call__(self):
        if self.graph is not None:
            self.graph.replay()
            return self.output
        if self.copy:
            self.static.copy_(self.source)
        if self.fixed is not None:
            return self.fixed()
        return self.operation(self.static)

    def timed_call(self):
        return self.graph.replay if self.graph is not None else self

    def validate(self, compare):
        # Negation and restoration are exact for the finite synthetic inputs.
        # A stale replay or a captured copy reading the wrong buffer fails here.
        self.source.neg_()
        try:
            changed = compare(self.source, self())
        finally:
            self.source.neg_()
        return max(changed, compare(self.source, self()))


def _events(call, iters, repeats):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    end.record()
    end.synchronize()
    for _ in range(repeats):
        begin.record()
        for _ in range(iters):
            call()
        end.record()
        end.synchronize()
        yield [begin.elapsed_time(end) / iters]


def _wall(call, iters, repeats, device):
    for _ in range(repeats):
        sample = []
        for _ in range(iters):
            start = time.perf_counter()
            call()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            sample.append(1000 * (time.perf_counter() - start))
        yield sample


def measure(call, x, args, *, events=False):
    """CUDA-event means for small ops. Synchronized wall latency for networks."""
    gpu = x.is_cuda
    for _ in range(args.warmup):
        call()
    if gpu:
        torch.cuda.synchronize(x.device)
        resident = torch.cuda.memory_allocated(x.device)
        torch.cuda.reset_peak_memory_stats(x.device)
    iters, repeats = args.benchmark_iters, args.num_runs
    if events and gpu:
        runs = list(_events(call, iters, repeats))
    else:
        runs = list(_wall(call, iters, repeats, x.device))
    ms = sorted(s for run in runs for s in run)
    if not all(math.isfinite(s) and s > 0 for s in ms):
        raise RuntimeError("Invalid timing interval. Increase --benchmark-iters.")
    peak = torch.cuda.max_memory_allocated(x.device) if gpu else None
    mid = median(ms)
    return dict(
        status="ok",
        fps=1000.0 * x.shape[0] / mid,
        median_ms_batch=mid,
        p90_ms_batch=ms[math.ceil(0.9 * len(ms)) - 1],
        resident_allocated_mib=resident / 2**20 if gpu else "",
        peak_allocated_mib=peak / 2**20 if gpu else "",
        extra_peak_mib=(peak - resident) / 2**20 if gpu else "",
        run_medians_ms="|".join(f"{median(t):.7f}" for t in runs),
    )


def set_precision(precision, device):
    if device.type == "cuda" and precision in ("tf32", "bf16"):
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("Use SM80 or later for TF32 or BF16")
    torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
    torch.backends.cudnn.allow_tf32 = precision == "tf32"
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)
