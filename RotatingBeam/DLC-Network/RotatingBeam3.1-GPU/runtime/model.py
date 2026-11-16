"""Inference-only reproduction of the original DLC TF-Slim ResNet-50 graph.

SPDX-License-Identifier: LGPL-3.0-only
Based on DeepLabCut (A. & M. W. Mathis Labs) and TF-Slim (TensorFlow Authors).
Source details, notices, and separate checkpoint licensing: NOTICE.md.
"""
import torch
from torch import nn
from torch.nn import functional as F


def stable_sigmoid(logits):
    """Avoid positive float32 reciprocal rounding that can tie neighboring peaks."""
    return torch.where(logits >= 0, 1 - torch.sigmoid(-logits), torch.sigmoid(logits))


class ConvBN(nn.Module):
    def __init__(self, cin, cout, kernel, scope, stride=1, rate=1, activation=True):
        super().__init__()
        self.tf_scope = scope
        self.activation = activation
        # TF-Slim conv2d_same explicitly uses symmetric padding for strided
        # convolutions. This differs from generic TF SAME on even input sizes.
        self.conv = nn.Conv2d(cin, cout, kernel, stride=stride,
                              padding=rate * (kernel // 2), dilation=rate, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=1e-5)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x) if self.activation else x


class Unit(nn.Module):
    def __init__(self, cin, depth, bottleneck, stride, rate, scope):
        super().__init__()
        self.stride = stride
        self.shortcut = (ConvBN(cin, depth, 1, scope + "/shortcut", stride=stride,
                                activation=False) if cin != depth else None)
        self.conv1 = ConvBN(cin, bottleneck, 1, scope + "/conv1")
        self.conv2 = ConvBN(bottleneck, bottleneck, 3, scope + "/conv2",
                            stride=stride, rate=rate)
        self.conv3 = ConvBN(bottleneck, depth, 1, scope + "/conv3", activation=False)

    def forward(self, x):
        shortcut = self.shortcut(x) if self.shortcut is not None else x[:, :, ::self.stride, ::self.stride]
        return F.relu(shortcut + self.conv3(self.conv2(self.conv1(x))))


class Head(nn.Module):
    def __init__(self, channels, scope):
        super().__init__()
        self.tf_scope = scope
        self.conv = nn.ConvTranspose2d(2048, channels, 3, stride=2, padding=0, bias=True)

    def forward(self, x):
        h, w = x.shape[-2:]
        # TF transposed SAME for an even 2x output crops the final row/column.
        # padding=1/output_padding=1 would shift the feature grid by one cell.
        return self.conv(x)[:, :, :h * 2, :w * 2]


class OriginalResNet50(nn.Module):
    """TF-Slim bottleneck placement, dilation, and learned BatchNorm statistics.

    Always use eval()/inference_mode(). This is not the DLC 3 ResNet50-GN model.
    Input is NCHW RGB float32 in the original 0..255 pixel range.
    """
    def __init__(self, joints=19):
        super().__init__()
        self.register_buffer("mean_pixel", torch.tensor([123.68, 116.779, 103.939]).view(1, 3, 1, 1))
        self.root = ConvBN(3, 64, 7, "resnet_v1_50/conv1", stride=2)
        self.units = nn.ModuleList()
        cin, current_stride, rate = 64, 1, 1
        for block, (count, bottleneck) in enumerate(zip([3, 4, 6, 3], [64, 128, 256, 512]), 1):
            for unit in range(1, count + 1):
                # TF-Slim strides at the LAST unit, unlike torchvision's ResNet.
                nominal_stride = 2 if unit == count and block < 4 else 1
                stride = 1 if current_stride == 4 else nominal_stride
                scope = f"resnet_v1_50/block{block}/unit_{unit}/bottleneck_v1"
                self.units.append(Unit(cin, bottleneck * 4, bottleneck, stride, rate, scope))
                cin = bottleneck * 4
                if current_stride == 4:
                    rate *= nominal_stride
                else:
                    current_stride *= nominal_stride
        self.part = Head(joints, "pose/part_pred/block4")
        self.locref = Head(joints * 2, "pose/locref_pred/block4")

    def forward(self, rgb):
        x = self.root(rgb - self.mean_pixel)
        h, w = x.shape[-2:]
        # Max-pool uses generic TF SAME (asymmetric when the input is even).
        ph = max(((h + 1) // 2 - 1) * 2 + 3 - h, 0)
        pw = max(((w + 1) // 2 - 1) * 2 + 3 - w, 0)
        x = F.max_pool2d(F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2),
                               value=float("-inf")), 3, stride=2)
        for unit in self.units:
            x = unit(x)
        return stable_sigmoid(self.part(x)), self.locref(x)


def decode(probabilities, locref, std=7.2801, stride=8):
    """Original single-animal heatmap argmax plus x/y location refinement."""
    n, joints, height, width = probabilities.shape
    scores, indices = probabilities.reshape(n, joints, -1).max(dim=2)
    offsets = locref.reshape(n, joints, 2, height * width).gather(
        3, indices[:, :, None, None].expand(-1, -1, 2, 1)).squeeze(-1) * std
    xx = (indices % width) * stride + stride / 2 + offsets[:, :, 0]
    yy = (indices // width) * stride + stride / 2 + offsets[:, :, 1]
    return torch.stack((xx, yy, scores), dim=-1)
