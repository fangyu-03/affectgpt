"""
统一配置类（my_affectgpt.common）。

从 YAML 配置路径（cfg_path）与命令行 options 构建 run/model/datasets/inference 配置，
经 OmegaConf.merge 合并后注册到 registry；支持通过 run_cfg、model_cfg、datasets_cfg、inference_cfg 属性访问。
"""

import os
import json
import glob
import logging
from typing import Dict
from omegaconf import OmegaConf
from my_affectgpt.common.registry import registry


class Config:
    """从 args（含 cfg_path、options）加载 YAML 并与命令行覆盖合并，得到 run/model/datasets/inference 统一配置。"""

    def __init__(self, args):
        self.config = {}
        self.args = args
        registry.register("configuration", self)

        options = self.args.options
        cfg_path = self.args.cfg_path
        user_config = self._build_opt_list(options)
        model_config = self.build_model_config(cfg_path, **user_config)
        runner_config = self.build_runner_config(cfg_path, **user_config)
        dataset_config = self.build_dataset_config(cfg_path, **user_config)
        inference_config = self.build_inference_config(cfg_path, **user_config)
        self.config = OmegaConf.merge(runner_config, model_config, dataset_config, inference_config)

    def _build_opt_list(self, opts):
        """将 opts 转为 dotlist 格式后用 OmegaConf.from_dotlist 得到覆盖用配置。"""
        opts_dot_list = self._convert_to_dot_list(opts)
        return OmegaConf.from_dotlist(opts_dot_list)

    def _convert_to_dot_list(self, opts):
        """若 opts 已是 key=value 形式则直接返回，否则按 [k1,v1,k2,v2,...] 两两拼成 k1=v1,k2=v2,...。"""
        if opts is None:
            opts = []
        if len(opts) == 0:
            return opts

        has_equal = opts[0].find("=") != -1
        if has_equal:
            return opts
        return [(opt + "=" + value) for opt, value in zip(opts[0::2], opts[1::2])]

    @staticmethod
    def build_runner_config(cfg_path, **kwargs):
        """从 cfg_path 加载 YAML，取 run 段；output_dir 优先用 YAML 中 run.output_dir，否则为 output/<cfg 文件名（无后缀）>；kwargs 中 run 可覆盖。"""
        config = OmegaConf.load(cfg_path)
        if config.get("run", {}).get("output_dir", None) is None:
            output_dir = os.path.basename(cfg_path).rsplit('.', 1)[0]
            output_dir = os.path.join('output', output_dir)
            config.run.output_dir = output_dir

        model_config = OmegaConf.create()
        if "run" in kwargs:
            model_config = OmegaConf.merge(
                model_config,
                {"run": config['run']},
                {"run": kwargs['run']}
            )
        else:
            model_config = OmegaConf.merge(
                model_config,
                {"run": config['run']}
            )
        return model_config

    @staticmethod
    def build_model_config(cfg_path, **kwargs):
        """从 cfg_path 加载 YAML 取 model 段；kwargs 中 model 可覆盖。"""
        config = OmegaConf.load(cfg_path)
        model = config.get("model", None)
        assert model is not None, "Missing model configuration file."

        model_config = OmegaConf.create()
        if "model" in kwargs:
            model_config = OmegaConf.merge(
                model_config,
                {"model": config["model"]},      
                {"model": kwargs["model"]}
            )
        else:
            model_config = OmegaConf.merge(
                model_config,
                {"model": config["model"]}
            )
        return model_config

    @staticmethod
    def build_inference_config(cfg_path, **kwargs):
        """从 cfg_path 加载 YAML 取 inference 段；kwargs 中 inference 可覆盖。"""
        config = OmegaConf.load(cfg_path)
        inference = config.get("inference", None)
        assert inference is not None, "Missing inference configuration file."

        inference_config = OmegaConf.create()
        if "inference" in kwargs:
            inference_config = OmegaConf.merge(
                inference_config,
                {"inference": config["inference"]},      
                {"inference": kwargs["inference"]}
            )
        else:
            inference_config = OmegaConf.merge(
                inference_config,
                {"inference": config["inference"]}
            )
        return inference_config

    @staticmethod
    def build_dataset_config(cfg_path, **kwargs):
        """从 cfg_path 加载 YAML 取 datasets，对每个 dataset_name 合并文件配置与 kwargs.datasets 中同名覆盖。"""
        config = OmegaConf.load(cfg_path)
        datasets = config.get("datasets", None)
        assert datasets is not None, "Missing datasets configuration file."

        dataset_config = OmegaConf.create()
        for dataset_name in datasets:
            temp_config = OmegaConf.create()
            if "datasets" in kwargs and dataset_name in kwargs["datasets"]:
                temp_config = OmegaConf.merge(
                    temp_config,
                    {dataset_name: config["datasets"][dataset_name]},      
                    {dataset_name: kwargs["datasets"][dataset_name]}
                )
            else:
                temp_config = OmegaConf.merge(
                    temp_config,
                    {dataset_name: config["datasets"][dataset_name]}
                )

            dataset_config = OmegaConf.merge(
                dataset_config,
                {"datasets": temp_config},
            )
        return dataset_config

    def get_config(self):
        """返回合并后的完整 OmegaConf 配置。"""
        return self.config

    @property
    def run_cfg(self):
        return self.config.run

    @property
    def datasets_cfg(self):
        return self.config.datasets

    @property
    def model_cfg(self):
        return self.config.model

    @property
    def inference_cfg(self):
        return self.config.inference

    def pretty_print(self):
        """将 run、datasets、model 配置以 JSON 格式打印到 logging。"""
        logging.info("\n=====  Running Parameters    =====")
        logging.info(self._convert_node_to_json(self.config.run))

        logging.info("\n======  Dataset Attributes  ======")
        datasets = self.config.datasets

        for dataset in datasets:
            if dataset in self.config.datasets:
                logging.info(f"\n======== {dataset} =======")
                dataset_config = self.config.datasets[dataset]
                logging.info(self._convert_node_to_json(dataset_config))
            else:
                logging.warning(f"No dataset named '{dataset}' in config. Skipping")

        logging.info(f"\n======  Model Attributes  ======")
        logging.info(self._convert_node_to_json(self.config.model))

    def _convert_node_to_json(self, node):
        """将 OmegaConf 节点转为可解析的 dict 再格式化为带缩进的 JSON 字符串。"""
        container = OmegaConf.to_container(node, resolve=True)
        return json.dumps(container, indent=4, sort_keys=True)

    def to_dict(self):
        """将完整配置转为普通 dict。"""
        return OmegaConf.to_container(self.config)
