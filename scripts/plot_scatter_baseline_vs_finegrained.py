#!/usr/bin/env python
"""
对比散点图：Baseline vs LoRA，直接证明 LoRA 在每样本上的优势。

横轴=Baseline 每样本 WF，纵轴=LoRA 每样本 WF。
- 点在对角线 y=x 上方：LoRA 更好（绿色）
- 点在对角线下方：Baseline 更好（红色）
- 绿色点多于红色点 → LoRA 在更多样本上优于 Baseline

用法：bash scripts/run_plot_compare4.sh
"""
import os
import sys
import argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

# 运行时补丁，避免 transformers/torch Replicate 导入报错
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
    """从 *-openset.npz 加载 name2pred。"""
    data = np.load(npz_path, allow_pickle=True)
    filenames = data["filenames"]
    fileitems = data["fileitems"]
    name2pred = {}
    for (name, item) in zip(filenames, fileitems):
        name2pred[str(name)] = item if isinstance(item, str) else str(item)
    return name2pred


def _compute_per_sample_wf(name2gt, name2pred, process_names, format_mapping, raw_mapping,
                          func_get_wheel_cluster, func_map_label_to_synonym):
    """
    对 process_names 中每个样本，在 5 个 case3_wheel*_level1 上算 precision/recall，
    再求 F1，最后对 5 个 metric 取平均得到每样本 WF。返回 (names, wf_list)。
    """
    candidate_metrics = [
        "case3_wheel1_level1",
        "case3_wheel2_level1",
        "case3_wheel3_level1",
        "case3_wheel4_level1",
        "case3_wheel5_level1",
    ]
    # 每个样本在 5 个 metric 上的 [f1, f1, ...]
    sample_wfs = {n: [] for n in process_names}

    for metric in candidate_metrics:
        _, wheelname, levelname = metric.split("_")
        wheel_map = func_get_wheel_cluster(wheelname, levelname)

        for name in process_names:
            gt = string_to_list(name2gt[name])
            gt = [item.lower().strip() for item in gt]
            gt = set(func_map_label_to_synonym(gt, format_mapping, raw_mapping, wheel_map, metric))

            pred = string_to_list(name2pred[name])
            pred = [item.lower().strip() for item in pred]
            pred = set(func_map_label_to_synonym(pred, format_mapping, raw_mapping, wheel_map, metric))

            if len(gt) == 0:
                sample_wfs[name].append(0.0)
                continue
            if len(pred) == 0:
                sample_wfs[name].append(0.0)
                continue
            precision = len(gt & pred) / len(pred)
            recall = len(gt & pred) / len(gt)
            denom = precision + recall
            f1 = (2 * precision * recall / denom) if denom > 0 else 0.0
            sample_wfs[name].append(f1)

    name2wf = {}
    for n in process_names:
        wfs = sample_wfs[n]
        if len(wfs) == len(candidate_metrics):
            name2wf[n] = np.mean(wfs)
    return name2wf


def _find_openset_npz(result_dir):
    """在 result_dir 下找任意一个 *-openset.npz（优先取 checkpoint 数字最大的）。"""
    import glob
    npzs = glob.glob(os.path.join(result_dir, "*-openset.npz"))
    if not npzs:
        return None
    # 按 checkpoint 编号排序，取最后一个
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
    parser = argparse.ArgumentParser(description="散点图：Baseline vs 细粒度 每样本 WF 对比")
    parser.add_argument("--baseline_dir", type=str, required=True,
                        help="Baseline 模型在 output/results-ovmerdplus/ 下的目录名")
    parser.add_argument("--finegrained_dir", type=str, required=True,
                        help="细粒度模型在 output/results-ovmerdplus/ 下的目录名")
    parser.add_argument("--save", type=str, default="output/scatter_baseline_vs_finegrained.png",
                        help="保存图片路径")
    parser.add_argument("--baseline_label", type=str, default="Baseline (AffectGPT)",
                        help="Baseline 图例名")
    parser.add_argument("--finegrained_label", type=str, default="细粒度 (LoRA)",
                        help="细粒度模型图例名")
    args = parser.parse_args()

    # 延迟导入（依赖 emotion wheel 等）
    import pandas as pd
    import config
    from my_affectgpt.evaluation.wheel import (
        read_format2raws,
        read_candidate_synonym_merge,
        func_get_wheel_cluster,
        func_map_label_to_synonym,
    )

    # 1. name2gt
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

    # 2. 加载 baseline 和 fine-grained 的 name2pred
    base_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.baseline_dir.strip())
    fine_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.finegrained_dir.strip())

    base_npz = _find_openset_npz(base_dir)
    fine_npz = _find_openset_npz(fine_dir)

    if base_npz is None:
        print(f"[ERROR] Baseline 目录下无 *-openset.npz: {base_dir}")
        sys.exit(1)
    if fine_npz is None:
        print(f"[ERROR] 细粒度目录下无 *-openset.npz: {fine_dir}")
        sys.exit(1)

    name2pred_baseline = _load_name2pred_from_openset_npz(base_npz)
    name2pred_fine = _load_name2pred_from_openset_npz(fine_npz)

    process_names = [n for n in name2gt if n in name2pred_baseline and n in name2pred_fine]
    if len(process_names) == 0:
        print("[ERROR] baseline 与 fine-grained 无共同样本")
        sys.exit(1)
    print(f"共同样本数: {len(process_names)}")

    format_mapping = read_format2raws()
    raw_mapping = read_candidate_synonym_merge()

    # 3. 每样本 WF
    name2wf_baseline = _compute_per_sample_wf(
        name2gt, name2pred_baseline, process_names,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym
    )
    name2wf_fine = _compute_per_sample_wf(
        name2gt, name2pred_fine, process_names,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym
    )

    # 取两者都有的样本，按 name 对齐
    common = [n for n in process_names if n in name2wf_baseline and n in name2wf_fine]
    wf_baseline = [name2wf_baseline[n] for n in common]
    wf_fine = [name2wf_fine[n] for n in common]

    if len(common) == 0:
        print("[ERROR] 无有效样本可绘图")
        sys.exit(1)

    # 4. 绘图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ERROR] 需要 matplotlib，请安装: pip install matplotlib")
        sys.exit(1)

    x = np.array(wf_baseline)
    y = np.array(wf_fine)
    improvement = y - x  # >0 表示细粒度更好

    fig, ax = plt.subplots(figsize=(7, 7))
    # 颜色：绿=细粒度更好，红=baseline更好
    colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in improvement]
    ax.scatter(x, y, c=colors, alpha=0.6, s=25, edgecolors="none")

    # 对角线 y=x
    lim_min = min(x.min(), y.min()) - 0.02
    lim_max = max(x.max(), y.max()) + 0.02
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", alpha=0.6, linewidth=1.5, label="y=x (tie)")

    ax.set_xlabel(f"Baseline Per-Sample WF", fontsize=12)
    ax.set_ylabel(f"LoRA Per-Sample WF", fontsize=12)
    ax.set_title("LoRA vs Baseline: Per-Sample Comparison\n(Green=LoRA better, Red=Baseline better)", fontsize=13)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    n_better = (improvement > 0).sum()
    n_worse = (improvement < 0).sum()
    n_same = (improvement == 0).sum()
    ax.text(0.02, 0.98, f"LoRA better: {n_better}\nBaseline better: {n_worse}\nTie: {n_same}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.save, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {args.save}")
    print(f"细粒度更好: {n_better}, Baseline更好: {n_worse}, 持平: {n_same}")


if __name__ == "__main__":
    main()

# ========== 散点图设计说明 ==========
# 横轴：Baseline（原 AffectGPT）在该样本上的 WF（emotion wheel 重叠率 F1）
# 纵轴：细粒度模型在该样本上的 WF
# 对角线 y=x：上方=细粒度更好，下方=Baseline更好
# 颜色：绿=细粒度更好，红=Baseline更好
#
# 可选扩展（可自行修改脚本）：
# - 横轴=GT 情感数量（难度），纵轴=改进量：看细粒度在难样本上是否更优
# - 点大小=改进幅度：越大表示改进越明显
