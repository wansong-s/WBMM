"""WBMM operator benchmark. Run python -m benchmarks.benchmark_wbmm --help."""

import argparse
import csv
import itertools
import json
import os
import sys
from datetime import datetime, timezone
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
from .policy import prepared_elements, select_schedule

FIELDS = (
    "batch",
    "channels",
    "height",
    "width",
    "precision",
    "execution",
    "input_copy",
    "operator",
    "method",
    "dw_kernel",
    "window",
    "padded",
    "windows_per_channel",
    "fps",
    "median_ms_batch",
    "p90_ms_batch",
    "resident_allocated_mib",
    "peak_allocated_mib",
    "capture_peak_allocated_mib",
    "extra_peak_mib",
    "max_abs_error",
    "status",
    "error",
    "schedule",
    "run_medians_ms",
    "matrix_cache_mib",
    "selected_layout",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="validate and time each operator")
    action.add_argument("--check-only", action="store_true", help="check outputs without timing")
    action.add_argument("--dry-run", action="store_true", help="list tasks without torch or CUDA (default)")
    p.add_argument("--execution", choices=EXECUTIONS, help="default both on CUDA, eager on CPU")
    p.add_argument(
        "--input-refresh",
        choices=REFRESH,
        default="none",
        help="include a device input copy in these timed modes (default none)",
    )
    p.add_argument("--batch-sizes", "--batches", type=positive, nargs="+", help="CUDA default 1 32 128")
    p.add_argument(
        "--feature-sizes",
        "--sizes",
        type=shape,
        nargs="+",
        help="e.g. 56 28x56 (defaults depend on the window)",
    )
    p.add_argument("--channels", type=positive, default=256, help="default 256")
    add_comparison_options(p, operators=True)
    p.add_argument(
        "--pad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include non-divisible maps with zero padding and cropping (default on)",
    )
    p.add_argument(
        "--precisions",
        choices=("fp32", "tf32", "fp16", "bf16"),
        nargs="+",
        help="CUDA default fp16, CPU default fp32",
    )
    add_policy_options(p, operators=True)
    p.add_argument("--warmup", type=positive, default=10, help="warm-up calls (default 10)")
    p.add_argument(
        "--benchmark-iters",
        "--iterations",
        type=positive,
        default=50,
        help="timed calls per run (default 50)",
    )
    p.add_argument("--num-runs", "--repeats", type=positive, default=5, help="default 5")
    p.add_argument("--device", default="cuda:0", help="CUDA device index, cuda:N or cpu")
    p.add_argument("--cpu-threads", type=positive, default=4)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", default="output/wbmm", help="parent of a unique run directory")
    a = p.parse_args(argv)
    a.dry_run = not (a.run or a.check_only)
    check_policy_options(p, a)
    check_comparison_options(p, a)
    if a.feature_sizes:
        a.feature_sizes = list(dict.fromkeys(a.feature_sizes))
    if not 0 <= a.seed < 2**63 - 2048:
        p.error("use a seed in [0, 2^63-2048)")
    if a.channels > 65535:
        p.error("use at most 65535 channels")
    return a


def groups(a):
    """Match by input, then evaluate each DW kernel once for all requested windows."""
    defaults = {7: (7, 14, 28, 56), 14: (14, 28, 56)}
    sizes = a.feature_sizes or list(
        dict.fromkeys((v, v) for s in a.window_sizes for v in defaults.get(s, (56,)))
    )
    for batch, (h, w), precision in itertools.product(a.batch_sizes, sizes, a.precisions):
        rows = []
        for key, side, kernel in variants(a):
            if not a.feature_sizes and side and h not in defaults.get(side, (56,)):
                continue
            padded = bool(side and (h % side or w % side))
            skip = padded and not a.pad
            for mode in execution_modes(a.execution):
                schedule, layout = "", ""
                if not skip and key == "wbmm":
                    elements = prepared_elements(a.channels, side)
                    size = elements * (2 if precision in ("fp16", "bf16") else 4)
                    plan = select_schedule(
                        (batch, a.channels, h, w),
                        side,
                        graph=mode == "graph",
                        tf32=precision == "tf32",
                        allow_cache=elements < 2**31 and size <= a.cache_mib * 2**20,
                    )
                    schedule, layout = plan.name, plan.layout
                elif key == "dw":
                    schedule = "conv2d"
                rows.append(
                    dict(
                        batch=batch,
                        channels=a.channels,
                        height=h,
                        width=w,
                        padded=padded,
                        windows_per_channel=batch * ((h + side - 1) // side) * ((w + side - 1) // side)
                        if side
                        else "",
                        precision=precision,
                        execution=mode,
                        input_copy=input_copy(mode, a.input_refresh),
                        **method_fields(key, side, kernel),
                        schedule=schedule,
                        selected_layout=layout,
                        status="skipped_shape" if skip else "planned",
                        error="Not divisible by window. Use --pad." if skip else "",
                    )
                )
        yield rows


def report(r, a):
    label = "{execution} {precision} B={batch} C={channels} {height}x{width} ".format(**r) + method_label(r)
    if r["selected_layout"]:
        label += " [{selected_layout}/{schedule}]".format(**r)
    if r["padded"] and r["status"] != "skipped_shape":
        label += " padded"
    print(label, result_text(r, a), flush=True)


def measure_row(a, r, x):
    from .execution import Execution, measure
    from .operators import check, depthwise, make_weight

    key = r["operator"]
    s = r["dw_kernel"] or r["window"]
    r["matrix_cache_mib"] = 0.0
    if key == "dw":
        op = depthwise(a.channels, s, a.seed, x.device, x.dtype)
        weight = op.weight
    else:
        weight = make_weight(a.channels, s, a.seed, x.device, x.dtype)
        from .fused_triton import PreparedWBMM

        op = PreparedWBMM(weight, s, cache_mib=a.cache_mib, tune=a.tune)
    call = Execution(op, x, r["execution"], a.input_refresh, track_capture=not a.check_only)
    r["capture_peak_allocated_mib"] = call.capture_peak_allocated_mib
    if key == "wbmm":
        r.update(schedule=op.plan.name, selected_layout=op.plan.layout, matrix_cache_mib=op.matrix_mib)

    def compare(z, y, weight=weight):
        return check(z, y, weight, s, r["precision"], dw=key == "dw")

    r["max_abs_error"] = call.validate(compare)
    del compare, weight
    if a.check_only:
        r["status"] = "checked"
        return
    r.update(measure(call.timed_call(), x, a, events=True))


def run_group(a, rows, device, torch):
    first = rows[0]
    if not any(r["status"] == "planned" for r in rows):
        return
    precision = first["precision"]
    from .execution import set_precision

    try:
        dtype = set_precision(precision, device)
        gen = torch.Generator(device=device).manual_seed(a.seed)
        x = torch.randn(
            first["batch"],
            a.channels,
            first["height"],
            first["width"],
            device=device,
            dtype=dtype,
            generator=gen,
        )
    except Exception as exc:
        for r in rows:
            if r["status"] == "planned":
                record_failure(r, exc, torch)
        return
    baselines = {}
    for r in rows:
        if r["status"] != "planned":
            continue
        try:
            measure_row(a, r, x)
            record_ratios(r, baselines)
        except Exception as exc:
            record_failure(r, exc, torch)
        if device.type == "cuda" and r["status"] not in ("checked", "ok"):
            torch.cuda.empty_cache()


def main(argv=None):
    a = parse_args(argv)
    if a.dry_run:
        total = skipped = 0
        for rows in groups(a):
            for row in rows:
                report(row, a)
                total += 1
                skipped += int(row["status"] == "skipped_shape")
        print(f"{total - skipped} runnable rows, {skipped} skipped. Use --run or --check-only.")
        return 0 if total > skipped else 1

    if os.environ.get("TRITON_INTERPRET") == "1" and "wbmm" in a.methods:
        sys.exit("Unset TRITON_INTERPRET for GPU checks and timings.")
    import torch

    device = configure(a, torch)
    gpu = device.type == "cuda"
    now = datetime.now(timezone.utc)
    directory = Path(a.output_dir) / now.strftime("%Y%m%dT%H%M%S_%fZ")
    directory.mkdir(parents=True)
    env = dict(
        utc=now.isoformat(),
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        triton=version("triton"),
        execution=a.execution,
        schedule_policy=("tune14" if a.tune else "shape") if "wbmm" in a.methods else "native",
        timing="cuda_event_run_means" if gpu else "per_call_wall",
        fast_launch=os.getenv("WBMM_FAST_LAUNCH", "1") != "0",
        gpu=torch.cuda.get_device_name(device) if gpu else "CPU",
        capability=torch.cuda.get_device_capability(device) if gpu else None,
        args=vars(a),
    )
    (directory / "config.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    path = directory / "results.csv"
    print(f"{env['gpu']} | {a.execution} | {path}", flush=True)
    passed = failed = skipped = 0
    with path.open("w", newline="", encoding="utf-8") as out, torch.inference_mode():
        writer = csv.DictWriter(out, fieldnames=FIELDS + speed_fields(a))
        writer.writeheader()
        for rows in groups(a):
            run_group(a, rows, device, torch)
            for r in rows:
                writer.writerow(r)
                report(r, a)
                if r["status"] in ("ok", "checked"):
                    passed += 1
                elif r["status"] == "skipped_shape":
                    skipped += 1
                else:
                    failed += 1
            out.flush()
    print(f"{passed} passed, {failed} failed, {skipped} skipped. Results saved to {path}")
    return int(failed > 0 or passed == 0)


if __name__ == "__main__":
    sys.exit(main())
