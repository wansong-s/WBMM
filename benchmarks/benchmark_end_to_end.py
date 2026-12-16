"""Complete WBMM network throughput on seeded images, with optional released weights.

Adapted for WBMM from the RAGC benchmark suite (Apache-2.0).
Run from the repository root with python -m benchmarks.benchmark_end_to_end.
"""

import argparse
import csv
import gc
import json
import os
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from .common import (
    EXECUTIONS,
    REFRESH,
    add_comparison_options,
    add_policy_options,
    check_comparison_options,
    check_policy_options,
    configure,
    execution_modes,
    input_copy,
    method_fields,
    method_label,
    positive,
    record_failure,
    record_ratios,
    result_text,
    shape,
    speed_fields,
    variants,
    version,
)

TASK_SIZES = {"classification": (224, 224), "segmentation": (512, 512), "detection": (800, 1344)}
MODELS = ("wbmm_p", "wbmm_n", "wbmm_t", "wbmm_s")
FIELDS = (
    "task",
    "model",
    "backend",
    "operator",
    "method",
    "dw_kernel",
    "scope",
    "execution",
    "graph_coverage",
    "input_copy",
    "precision",
    "batch_size",
    "height",
    "width",
    "fps",
    "median_ms_batch",
    "p90_ms_batch",
    "status",
    "error",
    "wbmm_sites",
    "dw_sites",
    "unchanged_3x3",
    "schedule",
    "checked_against",
    "window",
    "resident_allocated_mib",
    "peak_allocated_mib",
    "capture_peak_allocated_mib",
    "extra_peak_mib",
    "max_abs_error",
    "rel_l2",
    "weights",
    "matrix_cache_mib",
    "bbox_rois",
    "mask_rois",
    "score_thr",
    "detections_per_image",
    "seed",
    "warmup",
    "iterations",
    "repeats",
    "device",
    "run_medians_ms",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="validate and measure")
    action.add_argument("--dry-run", action="store_true", help="preview only (default)")
    action.add_argument("--check-only", action="store_true", help="validate each forward without timing")
    p.add_argument("--task", choices=("all", *TASK_SIZES), default="all")
    p.add_argument("--model", choices=MODELS, default="wbmm_t")
    weights = p.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="local weights, one task per checkpoint")
    weights.add_argument("--pretrained", action="store_true", help="download the released task weights")
    add_comparison_options(p)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--execution", choices=EXECUTIONS)
    p.add_argument("--input-refresh", choices=REFRESH, default="none")
    p.add_argument("--precisions", "--precision", nargs="+", choices=("fp16", "fp32", "bf16", "tf32"))
    p.add_argument("--batch-sizes", "--batch-size", type=positive, nargs="+", default=[1])
    images = p.add_mutually_exclusive_group()
    images.add_argument(
        "--image-sizes",
        "--input-sizes",
        type=shape,
        nargs="+",
        metavar="S|HxW",
        help="one or more full image sizes, e.g. 224 384 512x768",
    )
    images.add_argument(
        "--image-size",
        "--input-size",
        nargs="+",
        metavar="SIDE",
        help="one square side, HxW or a single H W pair",
    )
    p.add_argument("--detector-scope", choices=("fixed-roi", "full", "both"), default="both")
    p.add_argument("--bbox-rois", type=positive, default=1000, help="fixed box count or RPN cap per image")
    p.add_argument("--mask-rois", type=positive, default=100, help="fixed mask count or final cap per image")
    p.add_argument(
        "--score-thr", type=float, default=0.0, help="full detection. Use 0.05 for the COCO config threshold"
    )
    p.add_argument("--seg-output", choices=("labels", "logits"), default="labels")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--benchmark-iters", "--iterations", type=positive, default=20)
    p.add_argument("--num-runs", "--repeats", type=positive, default=3)
    p.add_argument("--cpu-threads", type=positive, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("output/end_to_end"))
    add_policy_options(p)
    a = p.parse_args(argv)
    check_policy_options(p, a)
    check_comparison_options(p, a)
    if a.image_size:
        try:
            if len(a.image_size) == 1:
                dims = shape(a.image_size[0])
            elif len(a.image_size) == 2:
                dims = tuple(map(positive, a.image_size))
            else:
                p.error("for a sweep use --image-sizes 224 384 512x768")
        except (ValueError, argparse.ArgumentTypeError):
            p.error("use --image-size S, --image-size H W or --image-sizes S HxW")
        a.image_sizes = [dims]
    if a.image_sizes:
        a.image_sizes = list(dict.fromkeys(a.image_sizes))
    del a.image_size
    if a.task != "classification" and a.model not in ("wbmm_t", "wbmm_s"):
        p.error("use wbmm_t or wbmm_s for segmentation, detection or all")
    if a.checkpoint and a.task == "all":
        p.error("select a single --task for a local checkpoint")
    if a.pretrained and a.window_sizes != [7]:
        p.error("released weights use 7x7. Omit --pretrained to sweep multiple windows")
    if a.checkpoint and len(a.window_sizes) != 1:
        p.error("a local checkpoint requires a single matching --window-size")
    if a.model in ("wbmm_p", "wbmm_n") and min(a.window_sizes) < 3 and (a.checkpoint or a.methods != ["dw"]):
        p.error("P/N need window side >= 3 for the final-stage DW5 branch")
    if a.warmup < 0 or not 0 <= a.score_thr <= 1 or not 0 <= a.seed < 2**32:
        p.error("warmup must be nonnegative, seed in [0, 2^32) and score-thr in [0,1]")
    if (a.run or a.check_only) and os.getenv("TRITON_INTERPRET") == "1" and "wbmm" in a.methods:
        p.error("Unset TRITON_INTERPRET for GPU benchmarks")
    return a


def cases(a):
    tasks = TASK_SIZES.keys() if a.task == "all" else [a.task]
    for task in tasks:
        scopes = ["logits"] if task == "classification" else [a.seg_output]
        if task == "detection":
            scopes = ["fixed-roi", "full"] if a.detector_scope == "both" else [a.detector_scope]
        for h, w in a.image_sizes or [TASK_SIZES[task]]:
            for precision in a.precisions:
                for batch in a.batch_sizes:
                    yield task, precision, batch, h, w, scopes


def make_row(a, task, precision, batch, h, w, scope, mode, key, side, kernel):
    detection = task == "detection"
    full = detection and scope == "full"
    graph = mode == "graph"
    coverage = ("backbone_fpn_rpn" if full else "whole_forward") if graph else "none"
    copied = input_copy(mode, a.input_refresh)
    weights = str(a.checkpoint) if a.checkpoint else ("pretrained" if a.pretrained else "random")
    # P/N collapse extra spatial kernels at S4, valid for one full final window.
    skip = bool(side and a.model in ("wbmm_p", "wbmm_n") and any((dim + 31) // 32 != side for dim in (h, w)))
    return dict(
        task=task,
        model=a.model,
        backend="triton" if key == "wbmm" else "native",
        **method_fields(key, side, kernel),
        weights=weights + "+random_dw" if key == "dw" else weights,
        scope=scope,
        execution="hybrid" if graph and full else mode,
        graph_coverage=coverage,
        input_copy=copied,
        precision="amp_" + precision if precision in ("fp16", "bf16") else precision,
        batch_size=batch,
        height=h,
        width=w,
        status="skipped_shape" if skip else "planned",
        error="P/N need a single complete stage-4 window. Use T/S for arbitrary shapes." if skip else "",
        seed=a.seed,
        bbox_rois=a.bbox_rois if detection else "",
        mask_rois=a.mask_rois if detection else "",
        score_thr=a.score_thr if full else "",
        warmup=a.warmup,
        iterations=a.benchmark_iters,
        repeats=a.num_runs,
        device=a.device,
    )


def describe(row):
    return (
        "{task} {scope} {model} {execution} {precision} B={batch_size} {height}x{width} copy={input_copy} "
    ).format(**row) + method_label(row)


def _tensors(y):
    import torch

    if isinstance(y, torch.Tensor):
        yield y
    elif isinstance(y, (list, tuple)):
        for z in y:
            yield from _tensors(z)


def _finite(y):
    import torch

    found = False
    for tensor in _tensors(y):
        found = True
        if tensor.is_floating_point():
            for part in tensor.reshape(-1).split(4194304):
                if not torch.isfinite(part).all().item():
                    raise ValueError("model returned non-finite values")
    if not found:
        raise ValueError("model returned no tensors")


def _validate_output(row, actual):
    batch, h, w = row["batch_size"], row["height"], row["width"]
    if row["scope"] == "full":
        if len(actual) != batch:
            raise ValueError("wrong number of detector outputs")
        _finite(actual)
        counts = []
        for boxes, scores, labels, masks in actual:
            n = len(scores)
            if boxes.shape != (n, 4) or labels.shape != (n,) or masks.shape != (n, h, w):
                raise ValueError("unexpected final box, label or mask shape")
            counts.append(n)
        row["detections_per_image"] = "|".join(str(c) for c in counts)
        if not all(counts):
            print("Warning: zero detections in at least one image. Some mask work may be skipped.")
        return
    _finite(actual)
    if row["task"] == "classification":
        ok = actual.shape == (batch, 1000)
    elif row["task"] == "segmentation":
        shape = (batch, 150, h, w) if row["scope"] == "logits" else (batch, h, w)
        ok = actual.shape == shape
    else:
        rpn, boxes, masks = actual
        ok = (
            len(rpn) == 2
            and len(rpn[0]) == len(rpn[1]) == 5
            and len(boxes) == len(masks) == 3
            and all(
                c.shape == (batch * row["bbox_rois"], 81) and d.shape == (batch * row["bbox_rois"], 320)
                for c, d in boxes
            )
            and all(m.shape == (batch * row["mask_rois"], 80, 28, 28) for m in masks)
        )
    if not ok:
        raise ValueError("unexpected model output shape")


def _probe(fn, image):
    y = fn(image)
    _finite(y)
    return tuple(t.detach().cpu() for t in _tensors(y))


def compare_probe(row, actual, reference, precision):
    """Report peak absolute error and relative L2 over all logits/FPN tensors."""
    if len(actual) != len(reference):
        raise AssertionError("Unexpected probe output count")
    peak = energy = error = 0.0
    for a, b in zip(actual, reference, strict=True):
        if a.shape != b.shape:
            raise AssertionError("Probe shape mismatch")
        for x, y in zip(a.reshape(-1).split(1048576), b.reshape(-1).split(1048576), strict=True):
            delta = x.float() - y.float()
            peak = max(peak, float(delta.abs().amax()))
            energy += float(y.float().square().sum())
            error += float(delta.square().sum())
    rel = (error / max(energy, 1.0e-12)) ** 0.5
    row.update(max_abs_error=peak, rel_l2=rel)
    limit = {"fp32": 0.0005, "tf32": 0.015, "fp16": 0.02, "bf16": 0.08}[precision]
    if rel > limit and peak > limit:
        raise AssertionError(
            f"WBMM network output differs from the PyTorch reference (relative L2 {rel:g}, max {peak:g})"
        )


def _check_replay(execution, forward, precision):
    import torch

    tol = {"fp32": 0.0002, "tf32": 0.004, "fp16": 0.006, "bf16": 0.04}[precision]

    def compare(x, y):
        expected = forward(x)
        torch.testing.assert_close(y, expected, atol=tol, rtol=tol)
        return 0

    execution.validate(compare)


def _run_one(a, row, model, bb, image, mode, precision, dtype, sources):
    from .execution import Execution, measure
    from .launch_plan import graph_warmup
    from .model_variants import check_mixers, make_workload, schedules, use_backend

    forward, finish, probe = make_workload(model, image, row["task"], row["scope"], a)
    with (
        use_backend(
            bb,
            method=row["operator"],
            dtype=dtype,
            cache_mib=a.cache_mib,
            tune=a.tune,
            device=image.device,
            dw_kernel=row["dw_kernel"],
            sources=sources,
            seed=a.seed,
        ) as desc,
        graph_warmup() if mode == "graph" else nullcontext(),
    ):
        with check_mixers(desc, dtype, precision == "tf32"):
            reference = _probe(probe, image)
        if row["operator"] == "dw":
            row["checked_against"] = "depthwise_conv2d+shape+finite"
        else:
            compare_probe(row, _probe(probe, image), reference, precision)
            row["checked_against"] = (
                "torch/FPN+mixers" if row["task"] == "detection" else "torch/logits+mixers"
            )
        del reference

        operation = Execution(forward, image, mode, a.input_refresh, track_capture=not a.check_only)
        row["capture_peak_allocated_mib"] = operation.capture_peak_allocated_mib
        if mode == "graph":
            _check_replay(operation, forward, precision)
        sample = operation()
        _validate_output(row, finish(sample) if finish else sample)
        del sample
        row["matrix_cache_mib"] = sum(getattr(op, "matrix_mib", 0.0) for _, _, _, op in desc)
        row["schedule"] = schedules(desc)
        if a.check_only:
            row["status"] = "checked"
            return
        if finish is None:
            call = operation.timed_call()
        else:

            def call():
                return finish(operation())

        row.update(measure(call, image, a))


def _rows(a, item):
    task, prec, batch, h, w, scopes = item
    for key, side, kernel in variants(a):
        for scope in scopes:
            for mode in execution_modes(a.execution):
                yield mode, make_row(a, task, prec, batch, h, w, scope, mode, key, side, kernel)


def _case(a, item, rows, device, torch, model, bank):
    from .execution import set_precision
    from .model_variants import sites

    task, precision, batch, h, w, scopes = item
    dtype = set_precision(precision, device)
    bb = model if task == "classification" else model.backbone
    n_w = len(sites(bb))
    n_d = sum(len(stage) for stage in bb.stages) - n_w
    image = torch.randn(batch, 3, h, w, generator=torch.Generator().manual_seed(a.seed)).to(device)
    amp = precision in ("fp16", "bf16")

    def autocast():
        return torch.autocast(device.type, dtype=dtype) if amp else nullcontext()

    baselines = {}
    with torch.no_grad():
        for mode, row in rows:
            if row["status"] != "planned":
                _report(row, a)
                continue
            side = row["window"]
            row.update(wbmm_sites=n_w if side else 0, dw_sites=0 if side else n_w, unchanged_3x3=n_d)
            sources = bank.get(side)
            try:
                with autocast():
                    _run_one(a, row, model, bb, image, mode, precision, dtype, sources)
                record_ratios(row, baselines)
            except Exception as exc:
                record_failure(row, exc, torch)
            _report(row, a)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def _report(row, a):
    print(describe(row), result_text(row, a), row.get("detections_per_image", ""), flush=True)


def main(argv=None):
    a = parse_args(argv)
    if not (a.run or a.check_only):
        ready = skipped = 0
        for item in cases(a):
            for _, row in _rows(a, item):
                _report(row, a)
                if row["status"] == "planned":
                    ready += 1
                else:
                    skipped += 1
        print(f"{ready} runnable rows, {skipped} skipped. Use --run or --check-only.")
        return int(not ready)

    import torch

    device = configure(a, torch)
    a.device = str(device)
    output = a.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    meta = dict(
        vars(a),
        torch_version=torch.__version__,
        torchvision_version=version("torchvision"),
        triton_version=version("triton"),
        timm_version=version("timm"),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        input="seeded_synthetic",
        sizes=TASK_SIZES,
        timing="synchronized wall clock per batch",
        python=sys.version,
        fast_launch=os.getenv("WBMM_FAST_LAUNCH", "1") != "0",
        schedule_policy=("tune14" if a.tune else "shape") if "wbmm" in a.methods else "native",
    )
    (output / "config.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Fixed synthetic input. {meta['gpu'] or 'CPU'}  torch={torch.__version__}")
    if a.task in ("all", "detection") and a.detector_scope != "fixed-roi" and a.execution != "eager":
        print("Full detection uses a captured backbone, FPN and RPN. Dynamic work stays timed in Eager.")
    from .model_variants import prepare_task

    failed = passed = skipped = 0
    active_task = model = bank = None
    with (output / "fps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + speed_fields(a))
        writer.writeheader()
        for item in cases(a):
            rows = list(_rows(a, item))
            try:
                if item[0] != active_task:
                    active_task = model = bank = None
                    gc.collect()
                    model, bank = prepare_task(a, item[0], device)
                    active_task = item[0]
                _case(a, item, rows, device, torch, model, bank)
            except Exception as exc:
                for _, row in rows:
                    if row["status"] == "planned":
                        record_failure(row, exc, torch)
                        _report(row, a)
            for _, row in rows:
                writer.writerow(row)
                if row["status"] in ("ok", "checked"):
                    passed += 1
                elif row["status"] == "skipped_shape":
                    skipped += 1
                else:
                    failed += 1
            f.flush()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(
        f"{passed} passed, {failed} failed, {skipped} skipped. Results saved to {output / 'fps.csv'}",
        flush=True,
    )
    return int(bool(failed) or not passed)


if __name__ == "__main__":
    sys.exit(main())
