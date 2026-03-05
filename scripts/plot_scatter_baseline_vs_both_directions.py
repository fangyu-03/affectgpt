#!/usr/bin/env python
"""
一张图：Baseline vs 方向一 + 方向二，y=x 对角线对比。

横轴=Baseline 每样本 WF，纵轴=LoRA 每样本 WF。
- 对角线 y=x：上方=LoRA 更好，下方=Baseline 更好
- 方向一 (LoRA-ESC)：蓝色散点
- 方向二 (LoRA-MEF)：绿色散点

用法：bash scripts/run_plot_compare1.sh
"""
import os
import sys
import argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

# 运行时补丁
def _runtime_patch():
    import types
    import importlib.abc
    import importlib.machinery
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
            return _attn if spec and spec.name == "torch.nn.attention" else _flex
        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, _FALoader())
    sys.modules["torch.nn.attention"] = _attn
    sys.modules["torch.nn.attention.flex_attention"] = _flex
_runtime_patch()

from toolkit.utils.functions import string_to_list


def _load_name2pred_from_openset_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    name2pred = {}
    for (name, item) in zip(data["filenames"], data["fileitems"]):
        name2pred[str(name)] = item if isinstance(item, str) else str(item)
    return name2pred


def _compute_per_sample_wf(name2gt, name2pred, process_names, format_mapping, raw_mapping,
                          func_get_wheel_cluster, func_map_label_to_synonym):
    candidate_metrics = [
        "case3_wheel1_level1", "case3_wheel2_level1", "case3_wheel3_level1",
        "case3_wheel4_level1", "case3_wheel5_level1",
    ]
    sample_wfs = {n: [] for n in process_names}
    for metric in candidate_metrics:
        _, wheelname, levelname = metric.split("_")
        wheel_map = func_get_wheel_cluster(wheelname, levelname)
        for name in process_names:
            gt = string_to_list(name2gt[name])
            gt = set(func_map_label_to_synonym([x.lower().strip() for x in gt], format_mapping, raw_mapping, wheel_map, metric))
            pred = string_to_list(name2pred[name])
            pred = set(func_map_label_to_synonym([x.lower().strip() for x in pred], format_mapping, raw_mapping, wheel_map, metric))
            if len(gt) == 0 or len(pred) == 0:
                sample_wfs[name].append(0.0)
                continue
            precision = len(gt & pred) / len(pred)
            recall = len(gt & pred) / len(gt)
            denom = precision + recall
            f1 = (2 * precision * recall / denom) if denom > 0 else 0.0
            sample_wfs[name].append(f1)
    name2wf = {}
    for n in process_names:
        if len(sample_wfs[n]) == len(candidate_metrics):
            name2wf[n] = np.mean(sample_wfs[n])
    return name2wf


def _find_openset_npz(result_dir):
    import glob
    npzs = glob.glob(os.path.join(result_dir, "*-openset.npz"))
    if not npzs:
        return None
    def _epoch_key(p):
        b = os.path.basename(p)
        if "checkpoint_" in b:
            try:
                return int(b.split("_")[1])
            except (IndexError, ValueError):
                return 0
        return 0
    npzs.sort(key=_epoch_key)
    return npzs[-1]


def main():
    parser = argparse.ArgumentParser(description="一张图：Baseline vs 方向一 + 方向二")
    parser.add_argument("--baseline_dir", type=str, required=True)
    parser.add_argument("--direction1_dir", type=str, required=True)
    parser.add_argument("--direction2_dir", type=str, required=True)
    parser.add_argument("--save", type=str, default="output/compare1.png")
    parser.add_argument("--direction1_label", type=str, default="Direction1 (LoRA-ESC)")
    parser.add_argument("--direction2_label", type=str, default="Direction2 (LoRA-MEF)")
    args = parser.parse_args()

    import pandas as pd
    import config
    from my_affectgpt.evaluation.wheel import (
        read_format2raws,
        read_candidate_synonym_merge,
        func_get_wheel_cluster,
        func_map_label_to_synonym,
    )

    ov_path = os.path.join(config.DATA_DIR["OVMERDPlus"], "ovlabel.csv")
    if not os.path.exists(ov_path):
        print(f"[ERROR] ovlabel.csv 不存在: {ov_path}")
        sys.exit(1)
    df = pd.read_csv(ov_path)
    name2gt = {}
    for _, row in df.iterrows():
        name = row["name"]
        openset = string_to_list(row["openset"])
        if len(openset) == 0:
            openset = ["neutral"]
        name2gt[name] = ", ".join(openset)

    base_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.baseline_dir.strip())
    d1_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.direction1_dir.strip())
    d2_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.direction2_dir.strip())

    base_npz = _find_openset_npz(base_dir)
    d1_npz = _find_openset_npz(d1_dir)
    d2_npz = _find_openset_npz(d2_dir)

    if base_npz is None or d1_npz is None or d2_npz is None:
        print("[ERROR] 缺少 *-openset.npz")
        sys.exit(1)

    name2pred_base = _load_name2pred_from_openset_npz(base_npz)
    name2pred_d1 = _load_name2pred_from_openset_npz(d1_npz)
    name2pred_d2 = _load_name2pred_from_openset_npz(d2_npz)

    process_names = [n for n in name2gt if n in name2pred_base and n in name2pred_d1 and n in name2pred_d2]
    if len(process_names) == 0:
        print("[ERROR] 无共同样本")
        sys.exit(1)

    format_mapping = read_format2raws()
    raw_mapping = read_candidate_synonym_merge()

    name2wf_base = _compute_per_sample_wf(name2gt, name2pred_base, process_names,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym)
    name2wf_d1 = _compute_per_sample_wf(name2gt, name2pred_d1, process_names,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym)
    name2wf_d2 = _compute_per_sample_wf(name2gt, name2pred_d2, process_names,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym)

    common = [n for n in process_names if n in name2wf_base and n in name2wf_d1 and n in name2wf_d2]
    wf_base = np.array([name2wf_base[n] for n in common])
    wf_d1 = np.array([name2wf_d1[n] for n in common])
    wf_d2 = np.array([name2wf_d2[n] for n in common])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ERROR] pip install matplotlib")
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(8, 8))

    # 方向一：蓝色圆点
    ax.scatter(wf_base, wf_d1, c="#3498db", alpha=0.5, s=20, marker="o", label=args.direction1_label, edgecolors="none")
    # 方向二：绿色三角
    ax.scatter(wf_base, wf_d2, c="#2ecc71", alpha=0.5, s=20, marker="^", label=args.direction2_label, edgecolors="none")

    all_y = np.concatenate([wf_d1, wf_d2])
    lim_min = min(wf_base.min(), all_y.min()) - 0.02
    lim_max = max(wf_base.max(), all_y.max()) + 0.02
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", alpha=0.6, linewidth=1.5, label="y=x (tie)")

    ax.set_xlabel("Baseline Per-Sample WF", fontsize=12)
    ax.set_ylabel("LoRA Per-Sample WF", fontsize=12)
    ax.set_title("Baseline vs Direction1 & Direction2\n(Above y=x = LoRA better)", fontsize=13)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    n_d1_better = (wf_d1 > wf_base).sum()
    n_d1_worse = (wf_d1 < wf_base).sum()
    n_d2_better = (wf_d2 > wf_base).sum()
    n_d2_worse = (wf_d2 < wf_base).sum()
    ax.text(0.02, 0.98,
            f"D1 better: {n_d1_better}  worse: {n_d1_worse}\nD2 better: {n_d2_better}  worse: {n_d2_worse}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.save, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {args.save}")
    print(f"方向一 better: {n_d1_better}, worse: {n_d1_worse}")
    print(f"方向二 better: {n_d2_better}, worse: {n_d2_worse}")


if __name__ == "__main__":
    main()
