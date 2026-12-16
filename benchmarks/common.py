"""Shared command-line helpers. Planning does not require PyTorch."""

import argparse
import sys
from importlib import metadata

EXECUTIONS = ("eager", "graph", "both")
REFRESH = ("none", "both", "graph")


def execution_modes(execution):
    return EXECUTIONS[:2] if execution == "both" else (execution,)


def input_copy(mode, refresh):
    if refresh not in REFRESH or mode not in EXECUTIONS[:2]:
        raise ValueError("Unknown execution or refresh policy")
    return refresh == "both" or (refresh == "graph" and mode == "graph")


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def record_failure(r, exc, torch):
    r["status"] = (
        "oom"
        if isinstance(exc, torch.cuda.OutOfMemoryError)
        else "mismatch"
        if isinstance(exc, AssertionError)
        else "missing_dependency"
        if isinstance(exc, ImportError)
        else "error"
    )
    r["error"] = f"{type(exc).__name__} " + " ".join(str(exc).split())


def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def parse_device(parser, device):
    if device.isdigit():
        device = "cuda:" + device
    if device not in ("cuda", "cpu") and not (device.startswith("cuda:") and device[5:].isdigit()):
        parser.error("use cuda:N or cpu")
    return device


def configure(a, torch):
    device = torch.device(a.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            sys.exit("Select a visible NVIDIA GPU or use --device cpu --methods dw for a CPU smoke test.")
        device = torch.device("cuda", device.index or 0)
        torch.cuda.set_device(device)
    torch.set_num_threads(a.cpu_threads)
    torch.backends.cudnn.benchmark = False
    return device


def add_policy_options(parser, *, operators=False):
    parser.add_argument(
        "--cache-mib",
        "--auto-cache-mib",
        type=int,
        default=256,
        help="MiB for optional prepared Triton weights per operator or model (0 uses R)",
    )
    parser.add_argument(
        "--tune", action="store_true", help="select a 14x14 Triton tile and weight layout before timing"
    )
    if operators:
        parser.add_argument(
            "--compare-v1", "--compare-v2", action="store_true", dest="legacy", help=argparse.SUPPRESS
        )


def check_policy_options(parser, args):
    if getattr(args, "legacy", False):
        print("Version comparison flags ignored. One Triton result per case.", file=sys.stderr)
    vars(args).pop("legacy", None)
    if args.cache_mib < 0:
        parser.error("--cache-mib must be nonnegative")
    args.device = parse_device(parser, args.device)
    cpu = args.device == "cpu"
    args.execution = args.execution or ("eager" if cpu else "both")
    args.precisions = list(dict.fromkeys(args.precisions or (["fp32"] if cpu else ["fp16"])))
    args.batch_sizes = list(dict.fromkeys(args.batch_sizes or ([1] if cpu else [1, 32, 128])))
    if cpu and (args.execution != "eager" or args.precisions != ["fp32"]):
        parser.error("CPU supports only PyTorch Eager FP32")


# Shared vocabulary for operator and full-network experiments. No torch import
# here so the CLI can list methods and check an experiment on a login node.
METHODS = {
    "wbmm": ("WBMM-Triton", "one fused Triton kernel per WBMM site on CUDA"),
    "dw": ("DW-Std", "native depthwise Conv2d, groups=C, stride 1, same padding"),
}
ALIASES = {
    "triton": "wbmm",
    "fused": "wbmm",
    "fused-auto": "wbmm",
    "wbmm-triton": "wbmm",
    "dwconv": "dw",
    "dw-std": "dw",
}


def method_list():
    return "\n".join(
        [
            "Available methods for operators, classification, segmentation and detection",
            *(f"  {key:7s} {label:13s} {description}" for key, (label, description) in METHODS.items()),
            "  all     all applicable methods, with duplicate cases removed",
            "Use --window-sizes 7 14 for WBMM and --dw-kernels 5 13 for DW.",
            "Use --feature-sizes 14 28 56 for operators or --image-sizes 224 384 512x768 for networks.",
            "The terminal shows peak CUDA allocation by default. Use --no-memory to hide it.",
        ]
    )


class _ListMethods(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print(method_list())
        parser.exit()


def shape(value):
    parts = value.lower().replace("×", "x").replace("*", "x").split("x")
    if len(parts) == 1:
        parts *= 2
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("use a positive side or HxW")
    return tuple(map(positive, parts))


def square(value):
    h, w = shape(value)
    if h != w:
        raise argparse.ArgumentTypeError("expected a square side such as 7 or 7x7")
    return h


def add_comparison_options(parser, *, operators=False):
    parser.add_argument(
        "--list-methods",
        "--list-operators",
        action=_ListMethods,
        nargs=0,
        help="show available operators and exit",
    )
    parser.add_argument(
        "--methods",
        "--operators",
        type=str.lower,
        nargs="+",
        metavar="METHOD",
        help="wbmm (Triton, default), dw or all",
    )
    parser.add_argument(
        "--window-sizes",
        "--window-size",
        "--windows",
        type=square,
        nargs="+",
        default=[7, 14] if operators else [7],
        help="square WBMM windows, e.g. 7 14 or 7x7 14x14",
    )
    parser.add_argument(
        "--dw-kernels",
        "--dw-kernel-sizes",
        "--dw-kernel",
        type=square,
        nargs="+",
        help="add native depthwise kernels, e.g. 5 13 (positive odd sides)",
    )
    parser.add_argument(
        "--memory",
        "--show-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="show timed CUDA peak in the terminal, CSV always retains memory statistics",
    )


def check_comparison_options(parser, a):
    requested = a.methods or ["wbmm"]
    available = []
    for raw in requested:
        key = ALIASES.get(raw, raw)
        if key not in METHODS and key != "all":
            parser.error(f"Unknown method {raw!r}. Choose wbmm (Triton), dw or all")
        available.extend(METHODS if key == "all" else [key])
    if a.dw_kernels:
        available.append("dw")
    a.methods = list(dict.fromkeys(available))
    if "wbmm" in a.methods and a.device == "cpu":
        parser.error(
            "WBMM requires CUDA and Triton. Use --device cpu --methods dw or preview with --dry-run on the default device."
        )
    a.dw_kernels = list(dict.fromkeys(a.dw_kernels or [5, 13])) if "dw" in a.methods else []
    a.window_sizes = list(dict.fromkeys(a.window_sizes))
    if max(a.window_sizes) > 32:
        parser.error("window sides must be in [1,32]")
    if any(k % 2 == 0 for k in a.dw_kernels):
        parser.error("depthwise kernel sizes must be positive odd numbers")


def variants(a):
    """Run each DW baseline once, then one Triton operator per window."""
    for k in a.dw_kernels:
        yield "dw", None, k
    if "wbmm" in a.methods:
        for s in a.window_sizes:
            yield "wbmm", s, None


def method_fields(key, window, kernel):
    return dict(operator=key, method=METHODS[key][0], window=window or "", dw_kernel=kernel or "")


def method_label(row):
    side = row["dw_kernel"] or row["window"]
    return f"{row['method']} {side}x{side}"


def speed_fields(a):
    return tuple(f"speedup_vs_dw{k}" for k in a.dw_kernels)


def record_ratios(row, baselines):
    """The caller creates one dictionary per input shape, precision and batch."""
    if row["status"] != "ok":
        return
    key = (row.get("scope"), row["execution"], row["input_copy"])
    data = baselines.setdefault(key, {})
    if row["operator"] == "dw":
        data[row["dw_kernel"]] = row["fps"]
    else:
        for kernel, baseline in data.items():
            row[f"speedup_vs_dw{kernel}"] = row["fps"] / baseline


def result_text(row, a):
    if row["status"] != "ok":
        return " ".join((row["status"], row.get("error", ""))).strip()
    out = [f"{row['fps']:.2f} FPS", f"{row['median_ms_batch']:.5f} ms/batch"]
    if a.memory and row.get("peak_allocated_mib", "") != "":
        out.append(f"peak={row['peak_allocated_mib']:.2f} MiB")
        if row.get("capture_peak_allocated_mib", "") != "":
            out.append(f"capture={row['capture_peak_allocated_mib']:.2f} MiB")
        if row.get("operator") == "wbmm" and "matrix_cache_mib" in row:
            out.append(f"prepared={row['matrix_cache_mib']:.2f} MiB")
    for k in a.dw_kernels:
        field = f"speedup_vs_dw{k}"
        if field in row:
            out.append(f"{row[field]:.3f}x vs DW{k}")
    return "  ".join(out)
