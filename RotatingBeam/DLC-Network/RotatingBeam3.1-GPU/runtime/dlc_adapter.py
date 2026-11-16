"""Register the faithful inference graph with DeepLabCut's public model registries.

SPDX-License-Identifier: LGPL-3.0-only. See NOTICE.md.
Import before constructing a DLC model or opening its GUI.
"""
from deeplabcut.pose_estimation_pytorch.models.backbones import BACKBONES, BaseBackbone
from deeplabcut.pose_estimation_pytorch.models.heads import HEADS, BaseHead
from deeplabcut.pose_estimation_pytorch.models.predictors import PREDICTORS, BasePredictor

from model import OriginalResNet50, decode


@BACKBONES.register_module
class RotatingBeamTFGraph(BaseBackbone):
    """Keep the entire verified graph together, including both output heads."""

    def __init__(self, joints=19, pretrained=False):
        if pretrained:
            raise ValueError("Use the supplied adapted snapshot, not ImageNet weights")
        super().__init__(stride=8)
        self.network = OriginalResNet50(joints=joints)

    def forward(self, x):
        if x.is_cuda:
            # Normal DLC startup is a different process from the installer.
            # Enforce strict FP32 here too, before any CUDA convolution executes.
            from infer import select_device
            select_device("cuda")
        probabilities, offsets = self.network(x.float())
        return {"heatmap": probabilities, "locref": offsets}


@HEADS.register_module
class RotatingBeamOutput(BaseHead):
    def __init__(self, **kwargs):
        super().__init__(stride=1, **kwargs)

    def forward(self, features):
        return features

    def get_loss(self, outputs, targets):
        raise RuntimeError("This project packages an inference adaptation; retraining is unsupported")


@PREDICTORS.register_module
class RotatingBeamPredictor(BasePredictor):
    def __init__(self, locref_std=7.2801):
        super().__init__()
        self.locref_std = locref_std

    def forward(self, stride, outputs):
        poses = decode(outputs["heatmap"], outputs["locref"], std=self.locref_std, stride=stride)
        return {"poses": poses[:, None, :, :]}


@PREDICTORS.register_module
class RotatingBeamDecoder(BasePredictor):
    def __init__(self, locref_std=7.2801):
        super().__init__()
        self.locref_std = locref_std

    def forward(self, stride, outputs):
        return {"poses": decode(outputs["heatmap"], outputs["locref"],
                                std=self.locref_std, stride=stride)[:, None]}
