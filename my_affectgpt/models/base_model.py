"""
模型基类与分布式工具（改编自 salesforce@LAVIS）。
提供 BaseModel（加载 checkpoint、参数量统计）、BaseEncoder、SharedQueueMixin、
MomentumDistilationMixin、GatherLayer 以及 all_gather / concat_all_gather / tile 等工具。

Adapted from salesforce@LAVIS. Below is the original copyright:
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import logging
import os

import numpy as np
import torch
import torch.nn as nn
from my_affectgpt.common.dist_utils import download_cached_file, is_dist_avail_and_initialized
from my_affectgpt.common.utils import get_abs_path, is_url
from omegaconf import OmegaConf


class BaseModel(nn.Module):
    """模型基类：设备属性、从 URL 或本地路径加载 checkpoint、按配置加载、参数量统计等。"""

    def __init__(self):
        super().__init__()

    @property
    def device(self):
        """返回模型第一个参数所在设备（如 cuda:0）。"""
        return list(self.parameters())[0].device

    def load_checkpoint(self, url_or_filename):
        """
        从微调 checkpoint 加载权重。
        要求 checkpoint 的 key 与当前模型一致（不强制 strict，会打印 missing_keys）。
        """
        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        # checkpoint 可能包在 "model" 键下
        if "model" in checkpoint.keys():
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        msg = self.load_state_dict(state_dict, strict=False)

        logging.info("Missing keys {}".format(msg.missing_keys))
        logging.info("load checkpoint from %s" % url_or_filename)

        return msg

    def load_checkpoint_from_config(self, cfg, **kwargs):
        """
        按配置加载 checkpoint：load_finetuned 为 True 时加载微调权重，否则加载预训练权重并调用 load_from_pretrained。
        """
        load_finetuned = cfg.get("load_finetuned", True)
        if load_finetuned:
            finetune_path = cfg.get("finetuned", None)
            assert (
                finetune_path is not None
            ), "Found load_finetuned is True, but finetune_path is None."
            self.load_checkpoint(url_or_filename=finetune_path)
        else:
            pretrain_path = cfg.get("pretrained", None)
            assert pretrain_path is not None, "Found load_finetuned is False, but pretrain_path is None."
            self.load_from_pretrained(url_or_filename=pretrain_path, **kwargs)

    def before_evaluation(self, **kwargs):
        """评估前的钩子，子类可重写。"""
        pass

    def show_n_params(self, return_str=True):
        """统计模型参数量；return_str 为 True 时返回如 '1.2M'/'350.0K'，否则返回整数。"""
        tot = 0
        for p in self.parameters():
            w = 1
            for x in p.shape:
                w *= x
            tot += w
        if return_str:
            if tot >= 1e6:
                return "{:.1f}M".format(tot / 1e6)
            else:
                return "{:.1f}K".format(tot / 1e3)
        else:
            return tot


class BaseEncoder(nn.Module):
    """编码器基类（如 ViT、TimeSformer 等），子类需实现 forward_features。"""

    def __init__(self):
        super().__init__()

    def forward_features(self, samples, **kwargs):
        """从 samples 提取特征，子类必须实现。"""
        raise NotImplementedError

    @property
    def device(self):
        """返回编码器第一个参数所在设备。"""
        return list(self.parameters())[0].device


class SharedQueueMixin:
    """共享队列 Mixin：在分布式下将当前 batch 的 image/text 特征入队并覆盖 ptr 位置（FIFO）。"""

    @torch.no_grad()
    def _dequeue_and_enqueue(self, image_feat, text_feat, idxs=None):
        # 先 all_gather 再更新队列
        image_feats = concat_all_gather(image_feat)
        text_feats = concat_all_gather(text_feat)

        batch_size = image_feats.shape[0]

        ptr = int(self.queue_ptr)
        assert self.queue_size % batch_size == 0  # 便于整除更新

        # 在 ptr 处覆盖旧键（出队并入队）
        self.image_queue[:, ptr : ptr + batch_size] = image_feats.T
        self.text_queue[:, ptr : ptr + batch_size] = text_feats.T

        if idxs is not None:
            idxs = concat_all_gather(idxs)
            self.idx_queue[:, ptr : ptr + batch_size] = idxs.T

        ptr = (ptr + batch_size) % self.queue_size
        self.queue_ptr[0] = ptr


class MomentumDistilationMixin:
    """动量蒸馏 Mixin：维护 model_pairs（在线/目标模型），支持 copy_params 与动量更新。"""

    @torch.no_grad()
    def copy_params(self):
        """将在线模型参数拷贝到目标模型，并冻结目标模型梯度。"""
        for model_pair in self.model_pairs:
            for param, param_m in zip(
                model_pair[0].parameters(), model_pair[1].parameters()
            ):
                param_m.data.copy_(param.data)
                param_m.requires_grad = False

    @torch.no_grad()
    def _momentum_update(self):
        """对每对参数做动量更新：param_m = momentum * param_m + (1 - momentum) * param。"""
        for model_pair in self.model_pairs:
            for param, param_m in zip(
                model_pair[0].parameters(), model_pair[1].parameters()
            ):
                param_m.data = param_m.data * self.momentum + param.data * (
                    1.0 - self.momentum
                )


class GatherLayer(torch.autograd.Function):
    """
    在各进程上 all_gather 张量，且保持反向传播（与 torch.distributed.all_gather 不同，不切断梯度）。
    """

    @staticmethod
    def forward(ctx, x):
        output = [
            torch.zeros_like(x) for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        """反向时 all_reduce 梯度并返回当前 rank 对应分量。"""
        all_gradients = torch.stack(grads)
        torch.distributed.all_reduce(all_gradients)
        return all_gradients[torch.distributed.get_rank()]


def all_gather_with_grad(tensors):
    """
    对张量做 all_gather，计算图保持连通以支持梯度回传。
    """
    world_size = torch.distributed.get_world_size()
    if world_size == 1:
        return tensors

    tensor_all = GatherLayer.apply(tensors)

    return torch.cat(tensor_all, dim=0)


@torch.no_grad()
def concat_all_gather(tensor):
    """
    在各进程上 all_gather 后沿 dim=0 拼接。无梯度（torch.distributed.all_gather 不反传）。
    单进程或未初始化分布式时直接返回原 tensor。
    """
    if not is_dist_avail_and_initialized():
        return tensor

    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


def tile(x, dim, n_tile):
    """在 dim 维度上将 x 重复 n_tile 次并交错排列（先按块重复，再按原维度顺序重排）。"""
    init_dim = x.size(dim)
    repeat_idx = [1] * x.dim()
    repeat_idx[dim] = n_tile
    x = x.repeat(*(repeat_idx))
    order_index = torch.LongTensor(
        np.concatenate([init_dim * np.arange(n_tile) + i for i in range(init_dim)])
    )
    return torch.index_select(x, dim, order_index.to(x.device))
