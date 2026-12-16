"""Reversible WBMM inference adapter for the published WBMM models."""

from contextlib import contextmanager, redirect_stdout
from io import StringIO

import torch
from torch import nn

from .operators import depthwise, expand, position_index, reference


def _dense_backbone(net):
    # Use the repository's dense [W,D,W] first stage and expose all four
    # normalized features. The adapters below handle bottom/right padding.
    import wbmm_reparam as wb

    del net.head, net.norm
    net.output_mode = "features"
    net.for_pretrain, net.for_downstream = False, True
    net.out_channels = tuple(stage[0].se.input_channels for stage in net.stages)
    for i, c in enumerate(net.out_channels):
        net.add_module(f"norm{i}", wb.LayerNorm(c, eps=1e-6, data_format="channels_first"))
    return net


def _compact_deploy(bb):
    # Dense checkpoints are exactly expandable from their relative offsets.
    # Recover a single representative per offset and verify the entire matrix.
    for _, _, block in sites(bb):
        op = block.dwconv
        w = op.window_size[0]
        delta = torch.arange(1 - w, w)

        def positions(d, w=w):
            t = d.clamp_min(0)
            return (t[:, None] * w + t[None, :]).flatten()

        table = op.M_fused[:, positions(delta), positions(-delta)].contiguous()
        index = position_index(w, table.device)
        if not torch.equal(expand(table, index, w), op.M_fused):
            raise ValueError("The loaded matrix is not a WBMM relative-position expansion")
        del op.M_fused
        op.register_buffer("R_fused", table)
        op.register_buffer("relative_position_index", index.view(w * w, w * w))


def build_network(args, task, *, window=None, backbone_only=False):
    """Build once on CPU, load strictly, then fold BN and inner shortcuts once."""
    import wbmm_reparam as wb
    from reparameterize import probe_checkpoint_format, reparameterize_model

    name = args.model if task == "classification" else args.model + "_dense"
    with redirect_stdout(StringIO()):
        bb = getattr(wb, name)(window_size=(window or args.window_sizes[0],) * 2)
    if backbone_only:
        return reparameterize_model(bb.eval(), cache=False)
    if task == "classification":
        model = bb
    else:
        from .native_dense import CascadeMaskRCNN, UPerNet

        _dense_backbone(bb)
        if task == "segmentation":
            model = UPerNet(bb)
        else:
            model = CascadeMaskRCNN(bb, args.bbox_rois, args.mask_rois, args.score_thr)
    model.eval()
    if args.pretrained or args.checkpoint:
        from .weights import load_weights

        state = load_weights(args, task)
        fmt = probe_checkpoint_format(state)
        if fmt != "plain":
            if task != "classification":
                raise ValueError("Use original task weights for dense prediction")
            reparameterize_model(bb, cache=fmt == "deploy_cache")
        model.load_state_dict(state, strict=True)
        if fmt == "deploy_cache":
            _compact_deploy(bb)
        del state
    reparameterize_model(bb, cache=False)
    return model.eval()


def sites(backbone):
    found = []
    for i, stage in enumerate(backbone.stages):
        for j, block in enumerate(stage):
            if hasattr(block.dwconv, "bias_fused"):
                found.append((i, j, block))
            elif not (isinstance(block.dwconv, nn.Conv2d) and block.dwconv.kernel_size == (3, 3)):
                raise ValueError("Expected a deployed WBMM or original 3x3 block")
    if not found:
        raise ValueError("No deployed WBMM blocks found")
    return found


def prepare_task(args, task, device):
    """One common network, a CPU bank of W sites, and no idle WBMM weights on the GPU."""
    needs_windows = any(key != "dw" for key in args.methods)
    windows = args.window_sizes if needs_windows or args.checkpoint else [7]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        model = build_network(args, task, window=windows[0])
        bb = model if task == "classification" else model.backbone
        locations = sites(bb)
        bank = {windows[0]: {(i, j): block.dwconv for i, j, block in locations}}
        # Only random-weight sweeps can use multiple window sizes. Keep all
        # non-W blocks, the stem, and task heads identical across the sweep.
        for side in windows[1:]:
            torch.random.default_generator.manual_seed(args.seed)
            other = build_network(args, task, window=side, backbone_only=True)
            bank[side] = {(i, j): block.dwconv for i, j, block in sites(other)}
            del other
    # Keep the originals and any inactive alternatives on CPU. Each context
    # below installs only the weights of the method currently being measured.
    try:
        for _, _, block in locations:
            block.dwconv = nn.Identity()
        model.to(device).eval()
    finally:
        for i, j, block in locations:
            block.dwconv = bank[windows[0]][i, j]
    return model, bank


class _FusedWindow(nn.Module):
    def __init__(self, table, bias, w, budget, tune):
        super().__init__()
        from .fused_triton import PreparedWBMM

        self.op = PreparedWBMM(table, w, bias, budget=budget, tune=tune)

    def forward(self, x):
        return self.op(x)

    @property
    def matrix_mib(self):
        return self.op.matrix_mib


@contextmanager
def use_backend(
    backbone,
    *,
    dtype=torch.float32,
    cache_mib=256,
    method="wbmm",
    tune=False,
    sources=None,
    device=None,
    dw_kernel=None,
    seed=42,
):
    """Temporarily replace only W blocks. Restore all original modules on exit."""
    if backbone.training or torch.is_grad_enabled():
        raise RuntimeError("Use eval() and disable gradients before binding WBMM")
    if device is None:
        device = next(backbone.parameters()).device
    if method not in ("wbmm", "dw"):
        raise ValueError(f"Unknown method {method}")
    if method == "wbmm":
        if device.type != "cuda":
            raise ValueError("WBMM requires CUDA and Triton")
        from .fused_triton import MatrixBudget

        budget = MatrixBudget(cache_mib)
    desc, restore = [], []
    try:
        for i, j, block in sites(backbone):
            original = block.dwconv
            source = original if sources is None else sources[i, j]
            if method == "dw":
                channels = source.bias_fused.numel()
                op = depthwise(channels, dw_kernel, seed + 1000 * i + j, device, dtype, bias=True)
            else:
                if not hasattr(source, "R_fused"):
                    raise ValueError("Prepare a compact deploy backbone with cache=False")
                h, w = source.window_size
                if h != w:
                    raise ValueError("The benchmark expects square windows")
                table = source.R_fused.to(device=device, dtype=dtype).contiguous()
                bias = source.bias_fused.to(device).contiguous()
                op = _FusedWindow(table, bias, w, budget, tune)
                del table, bias
            desc.append((i, block, source, op))
            restore.append((block, original))
            block.dwconv = op.eval()
        yield desc
    finally:
        for block, original in restore:
            block.dwconv = original


def schedules(desc):
    names = []
    for stage, _, _, op in desc:
        if isinstance(op, _FusedWindow):
            name = op.op.plan.label
        else:
            name = f"dw{op.kernel_size[0]}"
        item = f"S{stage + 1}-{name}"
        if item not in names:
            names.append(item)
    return "|".join(names)


@contextmanager
def check_mixers(desc, dtype, tf32):
    """Validate sites and propagate the independent oracle for one reference probe.

    Only temporary hooks see the reference. They are removed before the
    ordinary Triton probe, any graph capture and all timed forwards.
    """
    hooks, seen = [], set()
    atol, rtol = {torch.float16: (0.006, 0.008), torch.bfloat16: (0.05, 0.05)}.get(
        dtype, (0.01, 0.01) if tf32 else (0.0002, 0.0002)
    )

    def hook_for(original, index):
        def check(module, inputs, output):
            x = inputs[0][:1]
            if isinstance(module, nn.Conv2d):
                if module.groups != x.shape[1] or module.in_channels != module.out_channels:
                    raise AssertionError("Expected one filter per channel")
                expected = torch.nn.functional.conv2d(
                    x, module.weight, module.bias, padding=module.kernel_size[0] // 2, groups=x.shape[1]
                )
            else:
                w = original.window_size[0]
                table = original.R_fused.to(device=x.device, dtype=dtype)
                m = expand(table, position_index(w, x.device), w)
                bias = original.bias_fused.to(x.device).view(1, -1, 1, 1)
                expected = reference(inputs[0].to(dtype), m, w) + bias
            torch.testing.assert_close(
                output[:1], expected[:1], atol=atol, rtol=rtol, msg=lambda m: f"Mixer site {index}: {m}"
            )
            seen.add(index)
            if isinstance(module, _FusedWindow):
                return expected.contiguous()

        return check

    try:
        for idx, (_, _, orig, op) in enumerate(desc):
            hooks.append(op.register_forward_hook(hook_for(orig, idx)))
        yield
        if len(seen) != len(desc):
            raise AssertionError("Some mixer sites did not run")
    finally:
        for hook in hooks:
            hook.remove()


def make_workload(model, image, task, scope, args):
    """Return the graph-safe forward, optional dynamic suffix, and output probe."""
    if task == "classification":
        return model, None, model
    if task == "segmentation":
        if scope == "labels":

            def labels(x):
                return model(x).argmax(dim=1)

            return labels, None, model
        return model, None, model
    if scope == "fixed-roi":
        from .fixed_roi import fixed_detector_forward

        fn = fixed_detector_forward(model, image, args.bbox_rois, args.mask_rois, args.seed)
        return fn, None, model.extract_feat
    return model.prefix, lambda state: model.finish(state, image.shape[-2:]), model.extract_feat
