"""
视频与人脸加载与 Alpro 视频处理器（改编自 salesforce@LAVIS）。
提供 load_video（decord 采样帧）、load_face（.npy 人脸序列采样）、AlproVideoBaseProcessor、
ToUint8/ToTHWC/ResizeVideo，以及 AlproVideoTrainProcessor（RandomResizedCrop + 归一化）、
AlproVideoEvalProcessor（无随机裁剪，仅 resize/ToTensor/归一化）。

Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import cv2
import decord
import numpy as np
import random as rnd
from omegaconf import OmegaConf

import torch
from torchvision import transforms

from decord import VideoReader
from my_affectgpt.processors import transforms_video
from my_affectgpt.processors.base_processor import BaseProcessor
from my_affectgpt.processors.randaugment import VideoRandomAugment
from my_affectgpt.processors import functional_video as F
from my_affectgpt.common.registry import registry


MAX_INT = registry.get("MAX_INT")
decord.bridge.set_bridge("torch")


def load_video(video_path, n_frms=MAX_INT, height=-1, width=-1, sampling="uniform", return_msg=False):
    """
    用 decord 读取视频并采样 n_frms 帧，返回 (C, T, H, W)。
    sampling: "uniform" 均匀采样，"headtail" 前一半与后一半各随机采一半；不足 n_frms 时用最后一帧填充。
    return_msg 为 True 时额外返回采样时间点描述字符串。
    """
    decord.bridge.set_bridge("torch")
    vr = VideoReader(uri=video_path, height=height, width=width)

    vlen = len(vr)
    start, end = 0, vlen
    n_frms_update = min(n_frms, vlen)

    if sampling == "uniform":
        indices = np.arange(start, end, vlen / n_frms_update).astype(int).tolist()
    elif sampling == "headtail":
        indices_h = sorted(rnd.sample(range(vlen // 2), n_frms_update // 2))
        indices_t = sorted(rnd.sample(range(vlen // 2, vlen), n_frms_update // 2))
        indices = indices_h + indices_t
    else:
        raise NotImplementedError

    while len(indices) < n_frms:
        indices.append(indices[-1])

    temp_frms = vr.get_batch(indices)
    tensor_frms = torch.from_numpy(temp_frms) if type(temp_frms) is not torch.Tensor else temp_frms
    frms = tensor_frms.permute(3, 0, 1, 2).float()

    if not return_msg:
        return frms

    fps = float(vr.get_avg_fps())
    sec = ", ".join([str(round(f / fps, 1)) for f in indices])
    msg = f"The video contains {len(indices)} frames sampled at {sec} seconds. "
    return frms, msg


def _load_face_raw_fallback(face_npy, face_h=112, face_w=112, face_c=3):
    """当 np.load 因 shape 不一致失败时，从 .npy 原始字节按 (N, H, W, C) 解析并返回数组。"""
    with open(face_npy, "rb") as f:
        magic = f.read(6)
        if magic != b'\x93NUMPY':
            raise ValueError("Not a valid .npy file")
        f.read(2)
        header_len = int.from_bytes(f.read(2), "little")
        f.read(header_len)
        data_offset = 10 + header_len
        pad = (64 - (data_offset % 64)) % 64
        f.seek(data_offset + pad)
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    elem_per_face = face_h * face_w * face_c
    n = len(raw) // elem_per_face
    if n == 0:
        raise ValueError(f"Not enough data: {len(raw)} bytes")
    arr = raw[:n * elem_per_face].reshape(n, face_h, face_w, face_c).copy()
    return arr


def load_face(face_npy, n_frms=MAX_INT, height=-1, width=-1, sampling="uniform", return_msg=False):
    """
    从 .npy 加载人脸序列，按 height/width resize，再按 sampling 采样 n_frms 帧，返回 (C, T, H, W)。
    np.load 失败时使用 _load_face_raw_fallback；不足 n_frms 时用最后一帧填充。
    """
    try:
        faces = np.load(face_npy)
    except Exception:
        faces = _load_face_raw_fallback(face_npy)
    faces = [cv2.resize(face, (width, height)) for face in faces]

    vlen = len(faces)
    start, end = 0, vlen
    n_frms_update = min(n_frms, vlen)

    if sampling == "uniform":
        indices = np.arange(start, end, vlen / n_frms_update).astype(int).tolist()
    elif sampling == "headtail":
        indices_h = sorted(rnd.sample(range(vlen // 2), n_frms_update // 2))
        indices_t = sorted(rnd.sample(range(vlen // 2, vlen), n_frms_update // 2))
        indices = indices_h + indices_t
    else:
        raise NotImplementedError

    while len(indices) < n_frms:
        indices.append(indices[-1])

    temp_frms = np.array(faces)[indices]
    tensor_frms = torch.from_numpy(temp_frms) if type(temp_frms) is not torch.Tensor else temp_frms
    frms = tensor_frms.permute(3, 0, 1, 2).float()

    if not return_msg:
        return frms

    msg = "We read faces in this time."
    return frms, msg


class AlproVideoBaseProcessor(BaseProcessor):
    """Alpro 视频处理器基类：默认 BLIP mean/std、NormalizeVideo 与 n_frms。"""

    def __init__(self, mean=None, std=None, n_frms=MAX_INT):
        if mean is None:
            mean = (0.48145466, 0.4578275, 0.40821073)
        if std is None:
            std = (0.26862954, 0.26130258, 0.27577711)
        self.normalize = transforms_video.NormalizeVideo(mean, std)
        self.n_frms = n_frms


class ToUint8(object):
    """将张量转为 uint8 类型。"""

    def __init__(self):
        pass

    def __call__(self, tensor):
        return tensor.to(torch.uint8)

    def __repr__(self):
        return self.__class__.__name__


class ToTHWC(object):
    """将 (C, T, H, W) 转为 (T, H, W, C)。"""

    def __init__(self):
        pass

    def __call__(self, tensor):
        return tensor.permute(1, 2, 3, 0)

    def __repr__(self):
        return self.__class__.__name__


class ResizeVideo(object):
    """将 (C, T, H, W) 视频 resize 到 target_size (height, width)。"""

    def __init__(self, target_size, interpolation_mode="bilinear"):
        self.target_size = target_size
        self.interpolation_mode = interpolation_mode

    def __call__(self, clip):
        return F.resize(clip, self.target_size, self.interpolation_mode)

    def __repr__(self):
        return self.__class__.__name__ + "(resize_size={0})".format(self.target_size)


@registry.register_processor("alpro_video_train")
class AlproVideoTrainProcessor(AlproVideoBaseProcessor):
    """训练阶段：load_video(headtail) -> RandomResizedCrop -> ToTHWC -> ToUint8 -> ToTensorVideo -> normalize，输出 (C, T, size, size)。"""

    def __init__(
        self,
        image_size=384,
        mean=None,
        std=None,
        min_scale=0.5,
        max_scale=1.0,
        n_frms=MAX_INT,
    ):
        super().__init__(mean=mean, std=std, n_frms=n_frms)
        self.image_size = image_size
        self.transform = transforms.Compose(
            [
                transforms_video.RandomResizedCropVideo(
                    image_size,
                    scale=(min_scale, max_scale),
                    interpolation_mode="bicubic",
                ),
                ToTHWC(),
                ToUint8(),
                transforms_video.ToTensorVideo(),
                self.normalize,
            ]
        )

    def __call__(self, vpath):
        clip = load_video(
            video_path=vpath,
            n_frms=self.n_frms,
            height=self.image_size,
            width=self.image_size,
            sampling="headtail",
        )

        return self.transform(clip)

    @classmethod
    def from_config(cls, cfg=None):
        if cfg is None:
            cfg = OmegaConf.create()
        image_size = cfg.get("image_size", 256)
        mean = cfg.get("mean", None)
        std = cfg.get("std", None)
        min_scale = cfg.get("min_scale", 0.5)
        max_scale = cfg.get("max_scale", 1.0)
        n_frms = cfg.get("n_frms", MAX_INT)
        return cls(
            image_size=image_size,
            mean=mean,
            std=std,
            min_scale=min_scale,
            max_scale=max_scale,
            n_frms=n_frms,
        )


@registry.register_processor("alpro_video_eval")
class AlproVideoEvalProcessor(AlproVideoBaseProcessor):
    """评估阶段：load_video 时已按 image_size resize，无随机裁剪；ToUint8 -> ToTHWC -> ToTensorVideo -> normalize，输出 (C, T, size, size)。"""

    def __init__(self, image_size=256, mean=None, std=None, n_frms=MAX_INT):
        super().__init__(mean=mean, std=std, n_frms=n_frms)
        self.image_size = image_size
        self.transform = transforms.Compose(
            [
                ToUint8(),
                ToTHWC(),
                transforms_video.ToTensorVideo(),
                self.normalize,
            ]
        )

    def __call__(self, vpath):
        clip = load_video(
            video_path=vpath,
            n_frms=self.n_frms,
            height=self.image_size,
            width=self.image_size,
        )

        return self.transform(clip)

    @classmethod
    def from_config(cls, cfg=None):
        if cfg is None:
            cfg = OmegaConf.create()
        image_size = cfg.get("image_size", 256)
        mean = cfg.get("mean", None)
        std = cfg.get("std", None)
        n_frms = cfg.get("n_frms", MAX_INT)
        return cls(image_size=image_size, mean=mean, std=std, n_frms=n_frms)
