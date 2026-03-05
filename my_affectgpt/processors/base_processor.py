"""
处理器基类（改编自 salesforce@LAVIS）。
提供 BaseProcessor：默认 transform 为恒等映射，支持 from_config、build(kwargs) 从配置构造实例。

Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

from omegaconf import OmegaConf


class BaseProcessor:
    """处理器基类：对 item 做 transform；子类可重写 from_config、重设 self.transform。"""

    def __init__(self):
        self.transform = lambda x: x

    def __call__(self, item):
        """对单个 item 做 self.transform 并返回。"""
        return self.transform(item)

    @classmethod
    def from_config(cls, cfg=None):
        """从配置构造处理器实例；基类直接返回 cls()。"""
        return cls()

    def build(self, **kwargs):
        """将 kwargs 转为 OmegaConf 后调用 from_config，用于链式或动态配置。"""
        cfg = OmegaConf.create(kwargs)
        return self.from_config(cfg)
