"""PyTorch and torchvision task heads for WBMM inference.

Mirror the repo's ADE20K UPerNet and COCO Cascade Mask R-CNN inference
topologies. See segmentation/configs and detection/configs.
Adapted for WBMM from the RAGC benchmark suite (Apache-2.0).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _conv(cin, cout, size=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, size, padding=size // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
    )


def _resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class UPerNet(nn.Module):
    """WBMM, pyramid pooling, top-down FPN, UPer fusion and 150-way logits."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        dims = self.backbone.out_channels
        self.ppm = nn.ModuleList(
            [nn.Sequential(nn.AdaptiveAvgPool2d(s), _conv(dims[3], 512, 1)) for s in (1, 2, 3, 6)]
        )
        self.ppm_fuse = _conv(dims[3] + 4 * 512, 512)
        self.lateral = nn.ModuleList([_conv(d, 512, 1) for d in dims[:3]])
        self.fpn = nn.ModuleList([_conv(512, 512) for _ in dims[:3]])
        self.fuse = _conv(4 * 512, 512)
        self.classifier = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(512, 150, 1))

    def forward(self, x):
        features = self.backbone(x)
        deepest = features[-1]
        pooled = [deepest] + [_resize(m(deepest), deepest.shape[-2:]) for m in self.ppm]
        pyramid = [m(f) for m, f in zip(self.lateral, features, strict=False)]
        pyramid.append(self.ppm_fuse(torch.cat(pooled, dim=1)))
        for i in (2, 1, 0):
            pyramid[i] = pyramid[i] + _resize(pyramid[i + 1], pyramid[i].shape[-2:])
        levels = [m(f) for m, f in zip(self.fpn, pyramid, strict=False)] + [pyramid[-1]]
        merged = torch.cat([levels[0]] + [_resize(f, levels[0].shape[-2:]) for f in levels[1:]], 1)
        logits = self.classifier(self.fuse(merged))
        return _resize(logits, x.shape[-2:])


class FPN(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.laterals = nn.ModuleList([nn.Conv2d(d, 256, 1) for d in dims])
        self.smooth = nn.ModuleList([nn.Conv2d(256, 256, 3, padding=1) for _ in dims])

    def forward(self, features):
        levels = [m(x) for m, x in zip(self.laterals, features, strict=True)]
        for i in (2, 1, 0):
            levels[i] = levels[i] + F.interpolate(levels[i + 1], size=levels[i].shape[-2:], mode="nearest")
        out = tuple(m(x) for m, x in zip(self.smooth, levels, strict=True))
        return out + (F.max_pool2d(out[-1], 1, stride=2),)


class RPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Conv2d(256, 256, 3, padding=1)
        self.cls = nn.Conv2d(256, 3, 1)
        self.reg = nn.Conv2d(256, 12, 1)

    def forward(self, features):
        hidden = [F.relu(self.shared(f)) for f in features]
        return tuple(self.cls(x) for x in hidden), tuple(self.reg(x) for x in hidden)


class RoIExtractor(nn.Module):
    num_inputs = 4
    out_channels = 256

    def __init__(self, size):
        super().__init__()
        from torchvision.ops import RoIAlign

        self.roi_layers = nn.ModuleList(
            [RoIAlign((size, size), 1.0 / s, sampling_ratio=0, aligned=True) for s in (4, 8, 16, 32)]
        )

    def map_roi_levels(self, rois, num_levels):
        wh = (rois[:, 3:5] - rois[:, 1:3]).clamp_min(0)
        side = torch.sqrt(wh[:, 0] * wh[:, 1])
        return torch.floor(torch.log2(side / 56 + 1e-6)).clamp(0, num_levels - 1).long()

    def forward(self, features, rois):
        levels = self.map_roi_levels(rois, self.num_inputs)
        out = features[0].new_empty((rois.shape[0], 256, *self.roi_layers[0].output_size))
        with torch.autocast(features[0].device.type, enabled=False):
            for i, pool in enumerate(self.roi_layers):
                ids = (levels == i).nonzero(as_tuple=True)[0]
                if ids.numel():
                    y = pool(features[i].float(), rois[ids].float())
                    out.index_copy_(0, ids, y.to(out.dtype))
        return out


class BoxHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(*[_conv(256, 256) for _ in range(4)])
        self.fc = nn.Linear(256 * 7 * 7, 1024)
        self.cls, self.reg = nn.Linear(1024, 81), nn.Linear(1024, 80 * 4)

    def forward(self, x):
        y = F.relu(self.fc(self.convs(x).flatten(1)))
        return self.cls(y), self.reg(y)


def _mask_head():
    layers = []
    for _ in range(4):
        layers.extend([nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True)])
    return nn.Sequential(
        *layers, nn.ConvTranspose2d(256, 256, 2, stride=2), nn.ReLU(inplace=True), nn.Conv2d(256, 80, 1)
    )


class CascadeHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.bbox_roi_extractor = nn.ModuleList([RoIExtractor(7) for _ in range(3)])
        self.mask_roi_extractor = nn.ModuleList([RoIExtractor(14) for _ in range(3)])
        self.bbox_head = nn.ModuleList([BoxHead() for _ in range(3)])
        self.mask_head = nn.ModuleList([_mask_head() for _ in range(3)])


def _decode(boxes, deltas, size, scale=1.0, size_scale=1.0):
    h, w = size
    half = (boxes[..., 2:] - boxes[..., :2]) * 0.5
    center = boxes[..., :2] + half + deltas[..., :2] * (2 * scale) * half
    log_limit = math.log(1000 / 16)
    extent = half * (deltas[..., 2:] * size_scale).clamp(-log_limit, log_limit).exp()
    corners = torch.cat((center - extent, center + extent), dim=-1)
    corners[..., 0::2].clamp_(0, w)
    corners[..., 1::2].clamp_(0, h)
    return corners


def _proposals(scores, deltas, index, size, limit):
    from torchvision.ops import batched_nms

    boxes, conf, levels = [], [], []
    for level, (cls, reg) in enumerate(zip(scores, deltas, strict=True)):
        stride = 4 << level
        width = cls.shape[-1]
        logits = cls[index].float().permute(1, 2, 0).reshape(-1)
        vals, ids = logits.topk(min(1000, logits.numel()))
        delta = reg[index].float().permute(1, 2, 0).reshape(-1, 4)[ids]
        # Generate only the selected anchors. The base ratios are 0.5, 1, 2.
        pos = ids // 3
        center = torch.stack((pos % width, pos // width), dim=1).float() * stride
        ratio = torch.exp2(((ids % 3).float() - 1) * 0.5)
        radius = torch.stack((1 / ratio, ratio), dim=1) * (stride * 4)
        anchor = torch.cat((center - radius, center + radius), 1)
        boxes.append(_decode(anchor, delta, size))
        conf.append(vals.sigmoid())
        levels.append(torch.full_like(ids, level))
    boxes, conf, levels = torch.cat(boxes), torch.cat(conf), torch.cat(levels)
    valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
    boxes, conf, levels = boxes[valid], conf[valid], levels[valid]
    return boxes[batched_nms(boxes, conf, levels, 0.7)[:limit]]


def _rois(boxes):
    return torch.cat([torch.cat([b.new_full((len(b), 1), i), b], 1) for i, b in enumerate(boxes)])


def _paste(masks, boxes, size):
    """Return full-resolution instance masks with bounded grid workspace."""
    h, w = size
    if len(boxes) == 0:
        return torch.empty((0, h, w), device=boxes.device, dtype=torch.bool)
    xx = torch.arange(w, device=boxes.device, dtype=torch.float32) + 0.5
    yy = torch.arange(h, device=boxes.device, dtype=torch.float32) + 0.5
    chunk = max(1, 8000000 // (h * w))
    output = []
    for b, m in zip(boxes.split(chunk), masks.split(chunk), strict=True):
        wh = (b[:, 2:] - b[:, :2]).clamp_min(1e-6)
        x = 2 * (xx - b[:, 0:1]) / wh[:, 0:1] - 1
        y = 2 * (yy - b[:, 1:2]) / wh[:, 1:2] - 1
        grid = torch.stack((x[:, None, :].expand(-1, h, -1), y[:, :, None].expand(-1, -1, w)), -1)
        output.append(F.grid_sample(m[:, None], grid, align_corners=False)[:, 0] >= 0.5)
    return torch.cat(output, 0)


class CascadeMaskRCNN(nn.Module):
    """Three-stage class-specific Cascade Mask R-CNN with a 5-level RPN."""

    def __init__(self, backbone, bbox_rois=1000, mask_rois=100, score_thr=0.0):
        super().__init__()
        self.backbone = backbone
        self.neck = FPN(self.backbone.out_channels)
        self.rpn_head = RPN()
        self.roi_head = CascadeHeads()
        self.bbox_rois, self.mask_rois, self.score_thr = bbox_rois, mask_rois, score_thr

    def extract_feat(self, image):
        return self.neck(self.backbone(image))

    def prefix(self, image):
        features = self.extract_feat(image)
        return features, self.rpn_head(features)

    def finish(self, state, size):
        from torchvision.ops import batched_nms

        features, (scores, deltas) = state
        batch = features[0].shape[0]
        boxes = [_proposals(scores, deltas, i, size, self.bbox_rois) for i in range(batch)]
        counts = [len(b) for b in boxes]
        heads = self.roi_head
        logits = []
        for stage, std in enumerate((0.1, 0.05, 0.033)):
            rois = _rois(boxes)
            pooled = heads.bbox_roi_extractor[stage](features, rois)
            cls, delta = heads.bbox_head[stage](pooled)
            del pooled
            logits.append(cls.float())
            delta = delta.float().view(-1, 80, 4)
            if stage < 2:
                best = cls[:, :80].argmax(1)
                pick = delta[torch.arange(len(best), device=best.device), best]
                boxes = _decode(rois[:, 1:], pick, size, std, 2 * std).split(counts)
        prob = (sum(logits) / 3).softmax(1)[:, :80]
        dets, labels, conf = [], [], []
        for b, p, d in zip(boxes, prob.split(counts), delta.split(counts), strict=True):
            row, label = (p > self.score_thr).nonzero(as_tuple=True)
            rect = _decode(b[row], d[row, label], size, 0.033, 0.067)
            values = p[row, label]
            kept = batched_nms(rect, values, label, 0.5)[: self.mask_rois]
            dets.append(rect[kept])
            labels.append(label[kept])
            conf.append(values[kept])
        if sum(map(len, dets)):
            rois = _rois(dets)
            label = torch.cat(labels)
            index = torch.arange(len(label), device=label.device)
            ensemble = 0.0
            for pool, head in zip(heads.mask_roi_extractor, heads.mask_head, strict=True):
                ensemble = ensemble + head(pool(features, rois))[index, label].float().sigmoid()
            masks = (ensemble / 3).split([len(b) for b in dets])
        else:
            masks = [d.new_empty((0, 28, 28)) for d in dets]
        return tuple(
            (b, s, label, _paste(m, b, size))
            for b, s, label, m in zip(dets, conf, labels, masks, strict=True)
        )

    def forward(self, image):
        return self.finish(self.prefix(image), image.shape[-2:])
