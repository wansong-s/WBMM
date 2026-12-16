"""Optional, bounded 14x14 tile selection. Only schedule metadata survives."""

from functools import partial
from statistics import median
from warnings import warn

import torch

from .policy import candidates

# Avoid retaining model activations or graph pools across benchmark rows.
_selected = {}


def _group(run, count):
    for _ in range(count):
        run()


def _graph_call(run, count, stream):
    """Capture only precompiled, allocation-free launches on a private stream.

    No model activations are allocated here. Avoid a device-wide cache flush
    and a Python garbage collection pass for every candidate. The final
    workload graph still uses the standard torch.cuda.graph context.
    """
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _group(run, 2)
        stream.synchronize()
        graph.capture_begin()
        try:
            _group(run, count)
        finally:
            graph.capture_end()
    return graph.replay


def _pick(timings):
    # Median of interleaved trials. Keep the shape policy on a near tie.
    estimates = {p: median(samples) for p, samples in timings.items()}
    first = next(iter(estimates))
    base = min((p for p in estimates if p.layout == first.layout), key=estimates.get)
    if estimates[base] >= 0.98 * estimates[first]:
        base = first
    best = min(estimates, key=estimates.get)
    # A new persistent P allocation must save at least 5% over the chosen R.
    if best.layout != first.layout and estimates[best] < 0.95 * estimates[base]:
        return best
    return base


def tune14(plan, x, resolve, bias, graph, launch_for, *, allow_packed=False):
    """Select a tile before capture. Resolve a new P tensor only if needed."""
    choices = candidates(plan, allow_packed=allow_packed)
    if len(choices) == 1:
        return plan
    weight = resolve(plan.layout)
    bdtype = None if bias is None else bias.dtype
    signature = (x.device, x.dtype, weight.dtype, bdtype)
    ptr = weight if bias is None else bias
    key = (choices, graph, signature, (x.data_ptr() | weight.data_ptr() | ptr.data_ptr()) % 16)
    if key in _selected:
        return _selected[key]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the tuned WBMM shape before CUDA Graph capture")

    # All candidates write into the same fresh buffer. The public forward
    # still allocates and returns its own output. Normal checks also run on
    # the chosen kernel, including changed-input replay.
    out = torch.empty_like(x, dtype=weight.dtype if bias is None else bias.dtype)
    count = 12 if x.numel() < 2**22 else 4
    calls = {}
    stream = torch.cuda.Stream(device=x.device) if graph else None
    unavailable = set()
    for choice in choices:
        if choice.layout in unavailable:
            continue
        launch = launch_for(choice, *signature)
        try:
            active = resolve(choice.layout)
        except torch.cuda.OutOfMemoryError:
            if choice.layout == plan.layout:
                raise
            unavailable.add(choice.layout)
            warn("Insufficient space for optional WBMM packed trials. Keeping R.", RuntimeWarning)
            continue
        # A candidate missing a store must not inherit the previous result.
        out[:1].fill_(float("nan"))
        run = partial(launch, x, active, out, active if bias is None else bias)
        try:
            run()
        except Exception as exc:
            if choice == plan or type(exc).__name__ not in ("OutOfResources", "CompilationError"):
                raise
            warn(f"Skipping unavailable Triton tile {choice.name}: {exc}", RuntimeWarning)
            continue
        # Reject a bad alternative before timing it. Limit temporary storage
        # to the first image. The regular benchmark checks the full result.
        if choice == plan:
            baseline = out[:1].clone()
        else:
            tol = {torch.float16: 0.003, torch.bfloat16: 0.02}.get(
                weight.dtype, 0.004 if plan.meta[5] else 0.0002
            )
            if not torch.allclose(out[:1], baseline, rtol=tol, atol=tol):
                warn(f"Rejected inconsistent Triton tile {choice.name}", RuntimeWarning)
                continue
        calls[choice] = _graph_call(run, count, stream) if graph else partial(_group, run, count)

    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    timings = {p: [] for p in calls}
    order = list(calls)
    for call in calls.values():
        call()
    for _ in range(5):
        for choice in order:
            begin.record()
            calls[choice]()
            end.record()
            end.synchronize()
            timings[choice].append(begin.elapsed_time(end))
        order = order[1:] + order[:1]
    best = _pick(timings)
    if len(_selected) >= 512:
        _selected.pop(next(iter(_selected)))
    _selected[key] = best
    return best
