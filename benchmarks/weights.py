"""Load the released WBMM tensors into the benchmark's inference modules."""

import re

import torch


def filename(task, name):
    return {
        "classification": f"{name}_in1k_224_w7.pth",
        "detection": f"casc_mask_rcnn_{name}_coco_w7.pth",
        "segmentation": f"upernet_{name}_ade20k_w7.pth",
    }[task]


def _translate(name):
    if name.startswith("decode_head."):
        name = name[len("decode_head.") :]
        src, _, rest = name.partition(".")
        target = {
            "psp_modules": "ppm",
            "bottleneck": "ppm_fuse",
            "lateral_convs": "lateral",
            "fpn_convs": "fpn",
            "fpn_bottleneck": "fuse",
            "conv_seg": "classifier.1",
        }[src]
        return (target + "." + rest).replace(".conv.", ".0.").replace(".bn.", ".1.")
    if name.startswith("neck."):
        return (
            name.replace(".lateral_convs.", ".laterals.")
            .replace(".fpn_convs.", ".smooth.")
            .replace(".conv.", ".")
        )
    if name.startswith("rpn_head."):
        return (
            name.replace(".rpn_conv.", ".shared.").replace(".rpn_cls.", ".cls.").replace(".rpn_reg.", ".reg.")
        )
    if name.startswith("roi_head.bbox_head."):
        return (
            name.replace(".shared_fcs.0.", ".fc.")
            .replace(".shared_convs.", ".convs.")
            .replace(".fc_cls.", ".cls.")
            .replace(".fc_reg.", ".reg.")
            .replace(".conv.", ".0.")
            .replace(".bn.", ".1.")
        )
    if name.startswith("roi_head.mask_head."):
        name = re.sub(r"\.convs\.(\d+)\.conv\.", lambda m: f".{2 * int(m[1])}.", name)
        return name.replace(".upsample.", ".8.").replace(".conv_logits.", ".10.")
    return name


def load_weights(args, task):
    if args.pretrained:
        name = filename(task, args.model)
        src = "https://huggingface.co/wansong-s/WBMM/resolve/main/" + name
        obj = torch.hub.load_state_dict_from_url(src, map_location="cpu", weights_only=True)
    else:
        obj = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = obj.get("model", obj.get("state_dict", obj))
    mapped = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        # The segmentation auxiliary head only participates in training.
        if task == "segmentation" and key.startswith("auxiliary_head."):
            continue
        key = _translate(key)
        if key in mapped:
            raise ValueError(f"Ambiguous parameter {key}")
        mapped[key] = value
    return mapped
