"""
视频张量处理函数（改编自 salesforce@LAVIS）。
提供视频裁剪（crop、center_crop、resized_crop）、resize、to_tensor（uint8 -> float，T H W C -> C T H W）、
归一化、水平翻转等操作，输入输出均为 (C, T, H, W) 格式。

Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import warnings

import torch


def _is_tensor_video_clip(clip):
    """检查 clip 是否为 4D 张量 (C, T, H, W)，否则抛出异常。"""
    if not torch.is_tensor(clip):
        raise TypeError("clip should be Tensor. Got %s" % type(clip))
    if not clip.ndimension() == 4:
        raise ValueError("clip should be 4D. Got %dD" % clip.dim())
    return True


def crop(clip, i, j, h, w):
    """从 (i, j) 开始裁剪 h×w 区域，返回 (C, T, h, w)。"""
    if len(clip.size()) != 4:
        raise ValueError("clip should be a 4D tensor")
    return clip[..., i : i + h, j : j + w]


def resize(clip, target_size, interpolation_mode):
    """将视频 resize 到 target_size (height, width)，使用指定插值模式。"""
    if len(target_size) != 2:
        raise ValueError(
            f"target size should be tuple (height, width), instead got {target_size}"
        )
    return torch.nn.functional.interpolate(
        clip, size=target_size, mode=interpolation_mode, align_corners=False
    )


def resized_crop(clip, i, j, h, w, size, interpolation_mode="bilinear"):
    """先裁剪 (i, j) 开始的 h×w 区域，再 resize 到 size (height, width)。"""
    if not _is_tensor_video_clip(clip):
        raise ValueError("clip should be a 4D torch.tensor")
    clip = crop(clip, i, j, h, w)
    clip = resize(clip, size, interpolation_mode)
    return clip


def center_crop(clip, crop_size):
    """中心裁剪：计算中心位置 (i, j) 后裁剪 crop_size (th, tw) 区域。"""
    if not _is_tensor_video_clip(clip):
        raise ValueError("clip should be a 4D torch.tensor")
    h, w = clip.size(-2), clip.size(-1)
    th, tw = crop_size
    if h < th or w < tw:
        raise ValueError("height and width must be no smaller than crop_size")
    i = int(round((h - th) / 2.0))
    j = int(round((w - tw) / 2.0))
    return crop(clip, i, j, th, tw)


def to_tensor(clip):
    """将 uint8 的 (T, H, W, C) 转为 float 的 (C, T, H, W)，并除以 255.0 归一化到 [0, 1]。"""
    _is_tensor_video_clip(clip)
    if not clip.dtype == torch.uint8:
        raise TypeError(
            "clip tensor should have data type uint8. Got %s" % str(clip.dtype)
        )
    return clip.float().permute(3, 0, 1, 2) / 255.0


def normalize(clip, mean, std, inplace=False):
    """对 (C, T, H, W) 视频按 mean/std 做逐通道归一化：(clip - mean) / std；inplace 控制是否原地修改。"""
    if not _is_tensor_video_clip(clip):
        raise ValueError("clip should be a 4D torch.tensor")
    if not inplace:
        clip = clip.clone()
    mean = torch.as_tensor(mean, dtype=clip.dtype, device=clip.device)
    std = torch.as_tensor(std, dtype=clip.dtype, device=clip.device)
    clip.sub_(mean[:, None, None, None]).div_(std[:, None, None, None])
    return clip


def hflip(clip):
    """水平翻转：对最后一维（宽度）做 flip，返回 (C, T, H, W)。"""
    if not _is_tensor_video_clip(clip):
        raise ValueError("clip should be a 4D torch.tensor")
    return clip.flip(-1)
