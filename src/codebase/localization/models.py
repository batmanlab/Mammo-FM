"""VersaMammo localization heads over the strictly loaded Mammo-FM B5 encoder.

Architecture source: fuxianghuang1/VersaMammo commit
22c47132236545e5b94a49b4f8e8d0e38605b3a3, downstream/Segment/
UNetEfficientNetB5.py and downstream/Detection/Faster_R_CNN_FPN.py.

The requested adaptation is Mammo-FM initialization and 1520 H x 912 W images.
Encoder padding, decoder layers, FPN, anchors, RoIAlign and detector defaults are
preserved. ``upstream_lp`` also preserves the upstream frozen random FPN and
training-mode BatchNorm statistics. Other freeze modes are explicit deviations.
No public Mammo-FM inference-mode feature method is used during training.
"""

from collections import OrderedDict
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool


REFERENCE_COMMIT = "22c47132236545e5b94a49b4f8e8d0e38605b3a3"
INPUT_HEIGHT_WIDTH = (1520, 912)
FREEZE_MODES = ("upstream_lp", "encoder_only", "full")
STAGE_SLICES = ((0, 3), (3, 8), (8, 13), (13, 20), (20, 27), (27, 36), (36, 39))
STAGE_CHANNELS = (24, 40, 64, 128, 176, 304, 512)
DECODER_CHANNELS = (
    (512, 256, 512), (1024, 152, 304), (608, 88, 176), (352, 64, 128),
    (256, 32, 64), (128, 20, 40), (80, 12, 24), (48, 24, 48),
)
Checkpoint = Optional[Union[str, Path]]


def _resolve_encoder(checkpoint: Checkpoint, encoder: Optional[nn.Module]) -> nn.Module:
    if encoder is not None:
        if checkpoint is not None:
            raise ValueError("Provide a checkpoint or an injected encoder, not both")
        return encoder
    if checkpoint is None:
        raise ValueError("A Mammo-FM checkpoint is required")
    # This loader checks complete encoder keys and tensor shapes, and never
    # downloads pretrained weights. It requires PyTorch >= 2.6.
    from mammofm._model import load_encoder

    return load_encoder(checkpoint, device="cpu").image_encoder


def _check_freeze_mode(mode: str) -> None:
    if mode not in FREEZE_MODES:
        raise ValueError(f"freeze_mode must be one of {FREEZE_MODES}, got {mode!r}")


class B5Features(nn.Module):
    """The seven upstream B5 stages, including every U-Net skip connection."""

    def __init__(self, image_encoder: nn.Module):
        super().__init__()
        self.image_encoder = image_encoder
        if len(image_encoder._blocks) != 39:
            raise ValueError("VersaMammo heads require the 39-block EfficientNet-B5 encoder")
        stem = image_encoder._conv_stem
        if (stem.in_channels, stem.out_channels) != (3, 48):
            raise ValueError("Expected the three-channel EfficientNet-B5 stem")
        channels = tuple(image_encoder._blocks[end - 1]._project_conv.out_channels
                         for _, end in STAGE_SLICES)
        if channels != STAGE_CHANNELS:
            raise ValueError(f"Wrong EfficientNet stage channels: {channels}")

    def forward(self, x: torch.Tensor):
        encoder = self.image_encoder
        x = encoder._swish(encoder._bn0(encoder._conv_stem(x)))
        outputs = [x]
        for start, end in STAGE_SLICES:
            for index in range(start, end):
                # Exactly the default block invocation of upstream Sequential:
                # no drop_connect_rate argument, no post-block 2048-channel head.
                x = encoder._blocks[index](x)
            outputs.append(x)
        return outputs


class UNetEfficientNetB5(nn.Module):
    def __init__(self, image_encoder: nn.Module, freeze_mode: str = "upstream_lp"):
        super().__init__()
        _check_freeze_mode(freeze_mode)
        self.freeze_mode = freeze_mode
        self.encoder = B5Features(image_encoder)
        self.pool = nn.MaxPool2d(2, 2)
        for number, channels in zip(range(8, 0, -1), DECODER_CHANNELS):
            setattr(self, f"decoder{number}", self.decoder_block(*channels))
        self.final_conv = nn.Conv2d(48, 1, kernel_size=1)
        self.requires_grad_(True)
        if freeze_mode != "full":
            self.encoder.requires_grad_(False)
        # load_encoder returns eval(); restore upstream constructor/train behavior.
        # Parameter freezing deliberately does not freeze BatchNorm statistics.
        self.train()

    @staticmethod
    def decoder_block(in_channels: int, mid_channels: int, out_channels: int):
        return nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Expected a B x 3 x H x W image tensor")
        features = self.encoder(x)
        decoded = self.decoder8(self.pool(features[7]))
        for number in range(7, 0, -1):
            skip = features[number]
            decoded = F.interpolate(decoded, size=skip.shape[2:], mode="bilinear")
            decoded = getattr(self, f"decoder{number}")(torch.cat([decoded, skip], dim=1))
        return torch.sigmoid(F.interpolate(self.final_conv(decoded), size=x.shape[2:], mode="bilinear"))


class B5BackboneWithFPN(nn.Module):
    def __init__(self, image_encoder: nn.Module):
        super().__init__()
        self.encoder = B5Features(image_encoder)
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[40, 64, 176, 512],
            out_channels=256,
            extra_blocks=LastLevelMaxPool(),
            norm_layer=nn.BatchNorm2d,
        )
        self.out_channels = 256

    def forward(self, x: torch.Tensor):
        features = self.encoder(x)
        selected = OrderedDict((str(index), features[stage])
                               for index, stage in enumerate((2, 3, 5, 7)))
        return self.fpn(selected)


class FixedMammogramTransform(GeneralizedRCNNTransform):
    """Keep the requested portrait geometry in training and evaluation alike.

    Standard RCNN normalization, 32-pixel batch padding and box postprocessing
    remain intact. Incoming images have already received upstream dataset
    normalization; retaining RCNN normalization reproduces that upstream choice.
    """

    def __init__(self, image_mean, image_std):
        super().__init__(
            min_size=INPUT_HEIGHT_WIDTH[1], max_size=INPUT_HEIGHT_WIDTH[0],
            image_mean=image_mean, image_std=image_std, size_divisible=32,
        )

    @staticmethod
    def _validate_shape(image):
        expected = (3,) + INPUT_HEIGHT_WIDTH
        if tuple(image.shape) != expected:
            raise ValueError(f"Detection requires C x H x W = {expected}, got {tuple(image.shape)}")

    def normalize(self, image):
        self._validate_shape(image)
        return super().normalize(image)

    def resize(self, image, target=None):
        self._validate_shape(image)
        return image, target


def build_segmentation(checkpoint: Checkpoint, freeze_mode: str = "upstream_lp", *,
                       encoder: Optional[nn.Module] = None) -> UNetEfficientNetB5:
    """Build the binary U-Net head over a checkpoint or an injected encoder."""
    _check_freeze_mode(freeze_mode)
    return UNetEfficientNetB5(_resolve_encoder(checkpoint, encoder), freeze_mode)


def build_detection(checkpoint: Checkpoint, freeze_mode: str = "upstream_lp", *,
                    encoder: Optional[nn.Module] = None) -> FasterRCNN:
    """Build the upstream FasterRCNN/FPN head with fixed 1520 H x 912 W input.

    upstream_lp: freeze encoder AND randomly initialized FPN, as upstream does.
    encoder_only: train the FPN and detector while freezing image encoder weights.
    full: train all connected parameters. BatchNorm follows model.train()/eval().
    """
    _check_freeze_mode(freeze_mode)
    backbone = B5BackboneWithFPN(_resolve_encoder(checkpoint, encoder))
    model = FasterRCNN(
        backbone,
        min_size=912, max_size=1520, num_classes=2,
        rpn_anchor_generator=AnchorGenerator(
            sizes=((32, 64, 128),) * 5,
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        ),
        box_roi_pool=MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"], output_size=7, sampling_ratio=2,
        ),
        # Explicitly pin torchvision 0.20.1 defaults used by the source release.
        rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=2000, rpn_post_nms_top_n_test=1000,
        rpn_nms_thresh=0.7, rpn_fg_iou_thresh=0.7, rpn_bg_iou_thresh=0.3,
        rpn_batch_size_per_image=256, rpn_positive_fraction=0.5, rpn_score_thresh=0.0,
        box_score_thresh=0.05, box_nms_thresh=0.5, box_detections_per_img=100,
        box_fg_iou_thresh=0.5, box_bg_iou_thresh=0.5,
        box_batch_size_per_image=512, box_positive_fraction=0.25,
        bbox_reg_weights=None,
    )
    model.transform = FixedMammogramTransform(model.transform.image_mean, model.transform.image_std)
    model.freeze_mode = freeze_mode
    model.requires_grad_(True)
    if freeze_mode == "upstream_lp":
        model.backbone.requires_grad_(False)
    elif freeze_mode == "encoder_only":
        model.backbone.encoder.requires_grad_(False)
    model.train()
    return model


def load_localizer(checkpoint: Union[str, Path], task: str, dataset: str) -> nn.Module:
    """Strictly restore the encoder and head together from a trained checkpoint."""
    from mammofm._model import _image_encoder, _read_checkpoint, _strict_load

    builders = {"segmentation": build_segmentation, "detection": build_detection}
    state, config = _read_checkpoint(checkpoint)
    expected = {"task": task, "dataset": dataset, "shape_hw": list(INPUT_HEIGHT_WIDTH)}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Expected {key}={value!r}, received {config.get(key)!r}")
    model = builders[task](None, freeze_mode=config["freeze_mode"], encoder=_image_encoder())
    _strict_load(model, state)
    return model.eval()
