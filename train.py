# -*- coding: utf-8 -*-
"""
训练入口脚本（AffectGPT）。

主要流程：
- 读取 yaml 配置（`--cfg-path`，可用 `--options` 覆盖部分字段）
- 初始化分布式环境（如 DDP/NCCL）
- 构建 task/datasets/model/runner 并执行 `runner.train()`

备注：
文件开头包含一个“运行时兼容性补丁”，用于规避不同 PyTorch/transformers 组合在导入阶段的已知不兼容。
该补丁只影响导入路径/符号可见性，不会改变训练逻辑本身。
"""

import os
import sys
import types
import time
import random
import argparse
import importlib.abc
import importlib.machinery
import numpy as np

# PyTorch/transformers 兼容性补丁（避免 Replicate/flex_attention 导入报错）
def _runtime_patch_for_pytorch():
    """
    对部分 PyTorch 版本做“导入期”兜底，避免 transformers/依赖库在导入时因符号缺失而报错。

    - `torch.distributed.tensor.Replicate`：某些版本的符号位置不同，按需回填
    - `torch.nn.attention.flex_attention`：部分环境没有该模块，这里用占位模块防止 ImportError
    """
    import torch
    try:
        import torch.distributed.tensor as _dt
        if not getattr(_dt, "Replicate", None):
            try:
                from torch.distributed.tensor.parallel import Replicate
                _dt.Replicate = Replicate
            except ImportError:
                class _ReplicatePlaceholder:
                    pass
                _dt.Replicate = _ReplicatePlaceholder
    except Exception:
        pass
    _flex = types.ModuleType("torch.nn.attention.flex_attention")
    _flex.flex_attention = None
    _attn = types.ModuleType("torch.nn.attention")
    _attn.flex_attention = _flex
    class _FALoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in ("torch.nn.attention", "torch.nn.attention.flex_attention"):
                return importlib.machinery.ModuleSpec(fullname, self, origin="<patch>")
            return None
        def create_module(self, spec):
            return _attn if spec.name == "torch.nn.attention" else _flex
        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, _FALoader())
    sys.modules["torch.nn.attention"] = _attn
    sys.modules["torch.nn.attention.flex_attention"] = _flex

_runtime_patch_for_pytorch()

import torch
from datetime import datetime
import torch.backends.cudnn as cudnn

import my_affectgpt.tasks as tasks
from my_affectgpt.common.config import Config
from my_affectgpt.common.dist_utils import get_rank, init_distributed_mode
from my_affectgpt.common.logger import setup_logger
from my_affectgpt.common.registry import registry
from my_affectgpt.common.optims import LinearWarmupCosineLRScheduler, LinearWarmupStepLRScheduler
from my_affectgpt.tasks import *
from my_affectgpt.models import *
from my_affectgpt.runners import *
from my_affectgpt.processors import *
from my_affectgpt.datasets.builders import *

def setup_seeds(config): 
    """
    设定随机种子以提升可复现性。

    注意：种子会叠加 `rank`，避免多卡/多进程下所有进程完全相同（例如数据打乱/增强一致导致有效 batch 变小）。
    同时关闭 `cudnn.benchmark` 并开启确定性模式，可能带来轻微性能回退，但有助于复现实验结果。
    """
    seed = config.run_cfg.seed + get_rank()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True

def parse_args():
    """解析命令行参数：配置路径与可选的覆盖项。"""
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    parser.add_argument("--options",  nargs="+", help="overwrite params in xxx.config (only for run and model). Example: --options 'ckpt=aaa' 'ckpt_2=bbb'")
    args = parser.parse_args()
    return args

def get_runner_class(cfg):
    """
    从配置中获取 runner 类。

    如果未显式指定，默认使用 `runner_base`（epoch-based runner）。
    """
    runner_cls = registry.get_runner_class(cfg.run_cfg.get("runner", "runner_base")) # 'affectgpt.runners.runner_base.RunnerBase'
    return runner_cls

def main():
    """训练主入口：初始化环境并启动 runner。"""
    args = parse_args()
    cfg = Config(args)

    # # set before init_distributed_mode() to ensure the same job_id shared across all ranks.
    # # max_epoch = cfg.run_cfg['max_epoch'] 
    # # job_id = f"{args.job_name}_affectgpt_epoch_{max_epoch}_{time.time()}"
    # # job_id = f"{args.job_name}_affectgpt_{time.time()}"
    # job_name = os.path.basename(args.cfg_path)[:-len('.yaml')]
    # job_id = f"{job_name}_{str(int(time.time()))}" # 减少小数点后的存储，便于复制
    # # job_id = job_name # debug
    # # job_id = f"affectgpt_{time.time()}"

    # 分布式训练兜底：NCCL 阻塞等待可减少部分环境下 barrier/collective 长时间无响应的“假死”现象。
    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
    job_name = os.path.basename(args.cfg_path)[:-len('.yaml')]
    # job_id 用于日志/输出目录；resume 时若配置了 run.job_id 则复用该目录，否则按时间戳新建
    job_id = cfg.run_cfg.get("job_id") or f"{job_name}_{datetime.now().strftime('%Y%m%d%H%M')[:-1]}"

    print (job_id)

    # 初始化分布式环境后再启动 logger/打印配置，确保多进程下日志行为一致。
    init_distributed_mode(cfg.run_cfg)
    try:
        setup_seeds(cfg)
        setup_logger()
        cfg.pretty_print()

        # 构建 task/datasets/model/runner，并开始训练。
        task = tasks.setup_task(cfg) # video_text_pretrain
        datasets = task.build_datasets(cfg)
        model = task.build_model(cfg)
        runner = get_runner_class(cfg)(
            cfg=cfg,
            job_id=job_id,
            task=task,
            model=model,
            datasets=datasets
        )
        runner.train()
    finally:
        # 退出前销毁 NCCL process group，消除 PyTorch 2.4 的 ProcessGroupNCCL 未销毁警告
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

if __name__ == "__main__":
    main()
