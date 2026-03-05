"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

"""
DataLoader 迭代与预取工具（my_affectgpt.datasets.datasets）。

提供：多 Loader 按比例随机轮转取 batch（MultiIterLoader）、DataLoader 无限迭代包装（IterLoader）、
GPU 预取与计算重叠（PrefetchLoader）、分布式下 record_cuda_stream 以正确管理 CUDA 流。
"""

import time
import random
import torch
from my_affectgpt.datasets.data_utils import move_to_cuda
from torch.utils.data import DataLoader


class MultiIterLoader:
    """多 Loader 包装：按 ratios 归一化后的权重随机选一个 loader，每次 __next__ 返回该 loader 的下一个 batch。"""

    def __init__(self, loaders, ratios=None):
        """loaders 中每个元素需有 __next__；ratios 为 None 时等权，否则按比例归一化。"""
        for loader in loaders:
            assert hasattr(
                loader, "__next__"
            ), "Loader {} has no __next__ method.".format(loader)

        if ratios is None:
            ratios = [1.0] * len(loaders)
        else:
            assert len(ratios) == len(loaders)
            ratios = [float(ratio) / sum(ratios) for ratio in ratios]

        self.loaders = loaders
        self.ratios = ratios

    def __next__(self):
        """按 self.ratios 随机选一个 loader，返回其下一个 batch。"""
        loader_idx = random.choices(range(len(self.loaders)), self.ratios, k=1)[0]
        return next(self.loaders[loader_idx])


class IterLoader:
    """将 DataLoader 包装为无限迭代器：一轮结束后自动重新 iter(dataloader)，并可选在分布式下 set_epoch。"""

    def __init__(self, dataloader: DataLoader, use_distributed: bool = False):
        self._dataloader = dataloader
        self.iter_loader = iter(self._dataloader)
        self._use_distributed = use_distributed
        self._epoch = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def __next__(self):
        try:
            data = next(self.iter_loader)
        except StopIteration:
            self._epoch += 1
            if hasattr(self._dataloader.sampler, "set_epoch") and self._use_distributed:
                self._dataloader.sampler.set_epoch(self._epoch)
            time.sleep(2)
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)

        return data

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._dataloader)


class PrefetchLoader(object):
    """在独立 CUDA stream 上预取下一 batch 并 move_to_cuda，与当前 stream 计算重叠，减少等待。"""

    def __init__(self, loader):
        self.loader = loader
        self.stream = torch.cuda.Stream()

    def __iter__(self):
        loader_it = iter(self.loader)
        self.preload(loader_it)
        batch = self.next(loader_it)
        while batch is not None:
            is_tuple = isinstance(batch, tuple)
            if is_tuple:
                task, batch = batch

            if is_tuple:
                yield task, batch
            else:
                yield batch
            batch = self.next(loader_it)

    def __len__(self):
        return len(self.loader)

    def preload(self, it):
        """从 it 取下一个 batch 并在 self.stream 上执行 move_to_cuda。"""
        try:
            self.batch = next(it)
        except StopIteration:
            self.batch = None
            return
        with torch.cuda.stream(self.stream):
            self.batch = move_to_cuda(self.batch)

    def next(self, it):
        """当前 stream 等待预取完成，返回本 batch 并对其 record_stream，再预取下一 batch。"""
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.batch
        if batch is not None:
            record_cuda_stream(batch)
        self.preload(it)
        return batch

    def __getattr__(self, name):
        method = self.loader.__getattribute__(name)
        return method


def record_cuda_stream(batch):
    """对 batch 中所有 Tensor 递归调用 record_stream(current_stream)，保证分布式/多 stream 下张量生命周期正确。"""
    if isinstance(batch, torch.Tensor):
        batch.record_stream(torch.cuda.current_stream())
    elif isinstance(batch, list) or isinstance(batch, tuple):
        for t in batch:
            record_cuda_stream(t)
    elif isinstance(batch, dict):
        for t in batch.values():
            record_cuda_stream(t)
    else:
        pass
