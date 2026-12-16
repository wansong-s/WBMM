"""Fixed-proposal Cascade Mask R-CNN forward for paired Eager and Graph timing."""

import torch


def fixed_boxes(image_shape, count, seed):
    batch, _, height, width = image_shape
    rng = torch.Generator().manual_seed(seed)
    sides = torch.tensor((64.0, 128.0, 256.0, 512.0))[torch.arange(count) % 4]
    sides = sides.clamp(max=0.8 * min(height, width))[:, None]
    top_left = torch.rand(batch, count, 2, generator=rng) * (torch.tensor((width, height)) - sides)
    batch_index = torch.arange(batch, dtype=torch.float32)[:, None, None].expand(-1, count, -1)
    return torch.cat((batch_index, top_left, top_left + sides), dim=-1)


class FixedRoIAlign:
    def __init__(self, extractor, rois, device):
        # Use the configured FPN mapping once, before capture or timing.
        levels = extractor.map_roi_levels(rois, extractor.num_inputs)
        self.shape = (rois.shape[0], extractor.out_channels, *extractor.roi_layers[0].output_size)
        self.routes = []
        for level, layer in enumerate(extractor.roi_layers):
            indices = (levels == level).nonzero(as_tuple=True)[0]
            if indices.numel():
                self.routes.append((level, layer, indices.to(device), rois[indices].to(device)))

    def __call__(self, features):
        output = features[0].new_empty(self.shape)
        # Match MMDetection's force_fp32 on legacy RoIAlign.
        with torch.autocast(output.device.type, enabled=False):
            for level, layer, indices, boxes in self.routes:
                aligned = layer(features[level].float(), boxes)
                output.index_copy_(0, indices, aligned.to(output.dtype))
        return output


def fixed_detector_forward(detector, image, bbox_rois, mask_rois, seed):
    boxes = fixed_boxes(image.shape, max(bbox_rois, mask_rois), seed)
    bbox_boxes = boxes[:, :bbox_rois].reshape(-1, 5)
    mask_boxes = boxes[:, :mask_rois].reshape(-1, 5)
    head = detector.roi_head
    bbox_stages = tuple(
        zip(
            head.bbox_head,
            (FixedRoIAlign(extractor, bbox_boxes, image.device) for extractor in head.bbox_roi_extractor),
            strict=True,
        )
    )
    mask_stages = tuple(
        zip(
            head.mask_head,
            (FixedRoIAlign(extractor, mask_boxes, image.device) for extractor in head.mask_roi_extractor),
            strict=True,
        )
    )

    def forward(x):
        features = detector.extract_feat(x)
        rpn_outputs = detector.rpn_head(features)
        bbox_outputs = tuple(stage(pool(features)) for stage, pool in bbox_stages)
        mask_outputs = tuple(stage(pool(features)) for stage, pool in mask_stages)
        return rpn_outputs, bbox_outputs, mask_outputs

    return forward
