#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
为 LoRA 推理结果补全 -openset.npz 和 -sentiment.npz，解决评估时出现大量 0 的问题。

用法（先 cd 到项目根目录，再执行）:
  cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
  LORA_DIR="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_20260221144"
  python scripts/generate_openset_for_lora_results.py --lora_dir_name "$LORA_DIR" [--dry_run]
"""

import os
import sys
import types
import importlib.abc
import importlib.machinery
import glob
import argparse

# 保证能 import 到项目模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _runtime_patch_for_pytorch24():
    """在 import 任何会拉取 transformers 的模块之前注入 Replicate，避免 ImportError。"""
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
    _attn.__file__ = _flex.__file__ = "<patch>"
    class _Loader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname in ("torch.nn.attention", "torch.nn.attention.flex_attention"):
                return importlib.machinery.ModuleSpec(fullname, self, origin="<patch>")
            return None
        def create_module(self, spec):
            return _attn if spec.name == "torch.nn.attention" else _flex
        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, _Loader())
    sys.modules["torch.nn.attention"] = _attn
    sys.modules["torch.nn.attention.flex_attention"] = _flex
    torch.nn.attention = _attn

_runtime_patch_for_pytorch24()

import config
from my_affectgpt.evaluation.ew_metric import (
    extract_openset_batchcalling,
    openset_to_sentiment_batchcalling,
)

MER_UNIBENCH_DATASETS = [
    "mer2023", "mer2024", "meld", "iemocapfour",
    "cmumosi", "cmumosei", "sims", "simsv2", "ovmerdplus"
]


def get_discrete_or_dimension_flag(dataset):
    d = dataset.lower()
    if d in ["mer2023", "mer2024", "meld", "iemocapfour"]:
        return "discrete"
    if d in ["cmumosi", "cmumosei", "sims", "simsv2"]:
        return "dimension"
    if d in ["mer2025ov", "ovmerdplus"]:
        return "ovlabel"
    raise ValueError(f"unsupported dataset: {dataset}")


def main():
    parser = argparse.ArgumentParser(description="为 LoRA 结果目录补全 openset/sentiment npz")
    parser.add_argument("--lora_dir_name", type=str, required=True,
                        help="LoRA 在 output/results-{dataset}/ 下的目录名")
    parser.add_argument("--datasets", type=str, default="",
                        help="逗号分隔的数据集，默认 MER-UniBench（不含 mer2023/mer2024）")
    parser.add_argument("--dry_run", action="store_true", help="只打印将要处理的文件，不调用 LLM")
    args = parser.parse_args()

    if args.datasets:
        datasets = [s.strip() for s in args.datasets.split(",")]
    else:
        datasets = [d for d in MER_UNIBENCH_DATASETS if d not in ("mer2023", "mer2024")]

    llm, tokenizer, sampling_params = None, None, None
    if not args.dry_run:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        print("Loading Qwen25 for openset/sentiment generation ...")
        model_path = config.PATH_TO_LLM["Qwen25"]
        llm = LLM(model=model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        sampling_params = SamplingParams(temperature=0.7, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
        print("Done.")

    for dataset in datasets:
        result_dir = os.path.join("output", f"results-{dataset}", args.lora_dir_name)
        if not os.path.isdir(result_dir):
            print(f"[Skip] not a dir: {result_dir}")
            continue
        try:
            flag = get_discrete_or_dimension_flag(dataset)
        except ValueError as e:
            print(f"[Skip] {dataset}: {e}")
            continue

        npz_files = sorted(glob.glob(os.path.join(result_dir, "checkpoint_*.npz")))
        npz_files = [f for f in npz_files if "-openset" not in f and "-sentiment" not in f]

        for reason_npz in npz_files:
            base = reason_npz[:-4]
            openset_npz = base + "-openset.npz"
            sentiment_npz = base + "-sentiment.npz"
            need_openset = not os.path.exists(openset_npz)
            need_sentiment = flag == "dimension" and not os.path.exists(sentiment_npz)
            if not need_openset and not need_sentiment:
                continue
            print(f"[{dataset}] {os.path.basename(reason_npz)} => need openset={need_openset}, need sentiment={need_sentiment}")

            if args.dry_run:
                continue
            if need_openset:
                print(f"  Generating {os.path.basename(openset_npz)} ...")
                extract_openset_batchcalling(
                    reason_npz=reason_npz,
                    store_npz=openset_npz,
                    llm=llm, tokenizer=tokenizer, sampling_params=sampling_params,
                    modelname="Qwen25",
                )
                print(f"  Wrote {openset_npz}")
            if flag == "dimension" and not os.path.exists(sentiment_npz):
                print(f"  Generating {os.path.basename(sentiment_npz)} ...")
                openset_to_sentiment_batchcalling(
                    openset_npz=openset_npz,
                    store_npz=sentiment_npz,
                    llm=llm, tokenizer=tokenizer, sampling_params=sampling_params,
                    modelname="Qwen25",
                )
                print(f"  Wrote {sentiment_npz}")

    print("Done. Run: python evaluation-scoreonly.py --unibench --save_table output/mer_unibench_comparison.csv --lora_model ...")


if __name__ == "__main__":
    main()
