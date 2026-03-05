"""
数据集构建器基类（my_affectgpt.datasets.builders）。

提供：根据 model_cfg 构建 vis/txt/img 的 train/eval 处理器（build_processors）、
通过 registry 从配置实例化 processor（_build_proc_from_cfg）。子类需设置 train_dataset_cls / eval_dataset_cls。
"""

import os
import shutil
import logging
import warnings

import torch.distributed as dist
from omegaconf import OmegaConf

import my_affectgpt.common.utils as utils
from my_affectgpt.common.dist_utils import is_dist_avail_and_initialized, is_main_process
from my_affectgpt.common.registry import registry
from my_affectgpt.processors.base_processor import BaseProcessor


class BaseDatasetBuilder:
    """数据集构建器基类：持有 dataset_cfg/model_cfg，以及 vis/txt/img 的 train/eval 处理器；子类指定 train_dataset_cls、eval_dataset_cls。"""
    train_dataset_cls, eval_dataset_cls = None, None

    def __init__(self, dataset_cfg=None, model_cfg=None):
        super().__init__()
        self.dataset_cfg = dataset_cfg
        self.model_cfg = model_cfg
        self.vis_processors = {"train": BaseProcessor(), "eval": BaseProcessor()}
        self.txt_processors = {"train": BaseProcessor(), "eval": BaseProcessor()}
        self.img_processors = {"train": BaseProcessor(), "eval": BaseProcessor()}

    def build_processors(self):
        """根据 model_cfg 中的 vis_processor、txt_processor、img_processor 配置，分别构建 train/eval 处理器并写入 self.vis_processors / txt_processors / img_processors。"""
        vis_proc_cfg = self.model_cfg.get("vis_processor")
        txt_proc_cfg = self.model_cfg.get("txt_processor")
        img_proc_cfg = self.model_cfg.get("img_processor")

        if vis_proc_cfg is not None:
            vis_train_cfg = vis_proc_cfg.get("train")
            vis_eval_cfg = vis_proc_cfg.get("eval")
            self.vis_processors["train"] = self._build_proc_from_cfg(vis_train_cfg)
            self.vis_processors["eval"] = self._build_proc_from_cfg(vis_eval_cfg)

        if txt_proc_cfg is not None:
            txt_train_cfg = txt_proc_cfg.get("train")
            txt_eval_cfg = txt_proc_cfg.get("eval")
            self.txt_processors["train"] = self._build_proc_from_cfg(txt_train_cfg)
            self.txt_processors["eval"] = self._build_proc_from_cfg(txt_eval_cfg)

        if img_proc_cfg is not None:
            img_train_cfg = img_proc_cfg.get("train")
            img_eval_cfg = img_proc_cfg.get("eval")
            self.img_processors["train"] = self._build_proc_from_cfg(img_train_cfg)
            self.img_processors["eval"] = self._build_proc_from_cfg(img_eval_cfg)

    @staticmethod
    def _build_proc_from_cfg(cfg):
        """cfg 为 None 返回 None；否则从 registry 取 processor 类并用 cfg 调用 from_config 实例化。"""
        return (
            registry.get_processor_class(cfg.name).from_config(cfg)
            if cfg is not None
            else None
        )
