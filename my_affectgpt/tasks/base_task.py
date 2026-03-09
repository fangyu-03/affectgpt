"""
任务基类（改编自 salesforce@LAVIS）。
负责 build_model、build_datasets、train_step/valid_step、train_epoch（含混合精度与梯度累积）、
evaluation（遍历 data_loader 调用 valid_step）、before_evaluation/after_evaluation，以及 save_result（多进程合并 JSON）。

Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import logging

import torch
import torch.distributed as dist
from my_affectgpt.common.dist_utils import get_rank, get_world_size, is_main_process, is_dist_avail_and_initialized
from my_affectgpt.common.logger import MetricLogger, SmoothedValue
from my_affectgpt.common.registry import registry
from my_affectgpt.datasets.data_utils import prepare_sample


class BaseTask:
    """任务基类：构建模型与数据集、单步训练/验证、整轮训练与评估、结果保存与合并。"""

    def __init__(self, **kwargs):
        super().__init__()
        self.inst_id_key = "instance_id"

    @classmethod
    def setup_task(cls, **kwargs):
        """创建任务实例，子类可重写。"""
        return cls()

    def build_model(self, cfg):
        """从 cfg.model_cfg 取 arch，从 registry 取模型类并用 from_config 构建。"""
        model_config = cfg.model_cfg
        model_cls = registry.get_model_class(model_config.arch)
        return model_cls.from_config(model_config)

    def build_datasets(self, cfg):
        """按 datasets_cfg 为每个 name 取 builder 并 build_datasets，返回 {name: dataset}；face_or_frame 为 multi 时要求 model_cfg.multi_fusion_type 为 attention 或 qformer。"""
        datasets = dict()
        datasets_cfg = cfg.datasets_cfg
        model_cfg = cfg.model_cfg
        assert len(datasets_cfg) > 0, "At least one dataset has to be specified."

        for name in datasets_cfg:
            dataset_cfg = datasets_cfg[name]
            assert dataset_cfg is not None
            if dataset_cfg.face_or_frame.startswith("multi"):
                assert model_cfg.multi_fusion_type in ["attention", "qformer"]
            builder = registry.get_builder_class(name)(dataset_cfg, model_cfg)
            dataset = builder.build_datasets()
            dataset["train"].name = name
            if "sample_ratio" in dataset_cfg:
                dataset["train"].sample_ratio = dataset_cfg.sample_ratio
            datasets[name] = dataset
        return datasets

    def train_step(self, model, samples, config=None):
        """单步训练：model(samples) 取 loss；若启用 LoRA-ESC 则叠加情绪语义对比损失。"""
        output = model(samples)
        loss = output["loss"]
        use_lora_esc = config and config.run_cfg.get("use_lora_esc", False)
        if use_lora_esc and "emotion_embeddings" in output and "ovlabel" in samples:
            try:
                from my_affectgpt.lora_esc import (
                    load_emotion_similarity_matrix,
                    emotion_semantic_contrastive_loss,
                    get_label_to_index,
                )
                if not hasattr(self, "_lora_esc_matrix") or self._lora_esc_matrix is None:
                    self._lora_esc_labels, self._lora_esc_matrix = load_emotion_similarity_matrix()
                    self._lora_esc_label2idx = get_label_to_index(self._lora_esc_labels)
                emb = output["emotion_embeddings"]
                ovlabels = samples["ovlabel"]
                label_indices = []
                for ov in ovlabels:
                    first_emo = (ov.split(",")[0].strip() if isinstance(ov, str) else "").strip() or "中性"
                    label_indices.append(self._lora_esc_label2idx.get(first_emo, 0))
                label_indices = torch.tensor(label_indices, dtype=torch.long, device=emb.device)
                loss_esc = emotion_semantic_contrastive_loss(
                    emb, label_indices, self._lora_esc_matrix.to(emb.device),
                    temperature=0.07, high_sim_threshold=0.5, low_sim_threshold=0.3,
                )
                weight = config.run_cfg.get("lora_esc_weight", 0.5)
                loss = loss + weight * loss_esc
            except Exception as e:
                logging.warning("LoRA-ESC 对比损失计算跳过: %s", e)
        return loss

    def valid_step(self, model, samples):
        """单步验证，子类必须实现。"""
        raise NotImplementedError

    def before_evaluation(self, model, dataset, **kwargs):
        """评估前钩子：调用 model.before_evaluation(dataset, task_type)。"""
        model.before_evaluation(dataset=dataset, task_type=type(self))

    def after_evaluation(self, **kwargs):
        """评估后钩子，子类可重写。"""
        pass

    def inference_step(self):
        """推理单步，子类必须实现。"""
        raise NotImplementedError

    def evaluation(self, model, data_loader, cuda_enabled=True):
        """遍历 data_loader，prepare_sample 后调用 valid_step，收集并返回 results；分布式下 barrier。"""
        metric_logger = MetricLogger(delimiter="  ")
        header = "Evaluation"
        print_freq = 10

        results = []
        for samples in metric_logger.log_every(data_loader, print_freq, header):
            samples = prepare_sample(samples, cuda_enabled=cuda_enabled)
            eval_output = self.valid_step(model=model, samples=samples)
            results.extend(eval_output)

        if is_dist_avail_and_initialized():
            dist.barrier()

        return results

    def train_epoch(
        self,
        epoch,
        model,
        data_loader,
        optimizer,
        lr_scheduler,
        scaler=None,
        cuda_enabled=False,
        log_freq=50,
        accum_grad_iters=1,
        config=None,
    ):
        """训练一个 epoch：按 iters_per_epoch 迭代，每步取 batch、lr_scheduler.step、train_step、反向传播，每 accum_grad_iters 步 optimizer.step；支持 amp（torch 2.1/2.4）。config 用于 LoRA-ESC 等可选扩展。"""
        inner_epoch = epoch
        iters_per_epoch = lr_scheduler.iters_per_epoch
        use_amp = scaler is not None

        if not hasattr(data_loader, "__next__"):
            data_loader = iter(data_loader)

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.8f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.8f}"))

        logging.info(
            "Start training epoch {}, {} iters per inner epoch.".format(
                epoch, iters_per_epoch
            )
        )
        header = "Train: data epoch: [{}]".format(epoch)

        for i in metric_logger.log_every(range(iters_per_epoch), log_freq, header):
            if i >= iters_per_epoch:
                break

            samples = next(data_loader)
            samples = prepare_sample(samples, cuda_enabled=cuda_enabled)
            samples.update(
                {
                    "epoch": inner_epoch,
                    "num_iters_per_epoch": iters_per_epoch,
                    "iters": i,
                }
            )

            lr_scheduler.step(cur_epoch=inner_epoch, cur_step=i)

            if torch.__version__.startswith("2.4.0"):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = self.train_step(model=model, samples=samples)
            elif torch.__version__.startswith("2.1.0"):
                with torch.cuda.amp.autocast(enabled=use_amp):
                    loss = self.train_step(model=model, samples=samples)
            else:
                raise RuntimeError("unsupport torch version")

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i + 1) % accum_grad_iters == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()                     
                else:    
                    optimizer.step()
                optimizer.zero_grad()

            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        metric_logger.synchronize_between_processes()
        logging.info("Averaged stats: " + str(metric_logger.global_avg()))
        return {
            k: "{:.3f}".format(meter.global_avg)
            for k, meter in metric_logger.meters.items()
        }

    @staticmethod
    def save_result(result, result_dir, filename, remove_duplicate=""):
        """各 rank 先写 rank 专属 JSON，barrier 后主进程合并为一份 JSON；remove_duplicate 指定去重键。"""
        import json

        result_file = os.path.join(result_dir, "%s_rank%d.json" % (filename, get_rank()))
        final_result_file = os.path.join(result_dir, "%s.json" % filename)

        json.dump(result, open(result_file, "w"))

        if is_dist_avail_and_initialized():
            dist.barrier()

        if is_main_process():
            logging.warning("rank %d starts merging results." % get_rank())
            result = []
            for rank in range(get_world_size()):
                result_file = os.path.join(result_dir, "%s_rank%d.json" % (filename, rank))
                res = json.load(open(result_file, "r"))
                result += res

            if remove_duplicate:
                result_new = []
                id_list = []
                for res in result:
                    if res[remove_duplicate] not in id_list:
                        id_list.append(res[remove_duplicate])
                        result_new.append(res)
                result = result_new

            json.dump(result, open(final_result_file, "w"))
            print("result file saved to %s" % final_result_file)

        return final_result_file
