#!/usr/bin/env python
"""
两张散点图：图1=原 AffectGPT，图2=方向一 (LoRA-ESC)

每张图独立展示一个模型的样本分布。横纵轴、颜色区分好/坏仅供参考，可自行调整。

当前设计：
- 横轴：样本难度（GT 情感词数量，越多越难）
- 纵轴：每样本 WF（预测质量）
- 颜色：绿=好（WF≥中位数），红=不好（WF<中位数）

用法：bash scripts/run_plot_compare4.sh  或直接运行本脚本并指定参数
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


def _compute_per_sample_wf_and_difficulty(name2gt, name2pred, process_names, format_mapping, raw_mapping,
                                          func_get_wheel_cluster, func_map_label_to_synonym):
    """
    返回 name2wf 和 name2difficulty（GT 情感词数量）。
    """
    candidate_metrics = [
        "case3_wheel1_level1",
        "case3_wheel2_level1",
        "case3_wheel3_level1",
        "case3_wheel4_level1",
        "case3_wheel5_level1",
    ]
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
    name2difficulty = {}
    for n in process_names:
        wfs = sample_wfs[n]
        if len(wfs) == len(candidate_metrics):
            name2wf[n] = np.mean(wfs)
            # 难度 = GT 情感词数量（原始，未映射前）
            gt_raw = string_to_list(name2gt[n])
            name2difficulty[n] = len([x for x in gt_raw if x.strip()])
    return name2wf, name2difficulty


def _find_openset_npz(result_dir):
    """在 result_dir 下找 *-openset.npz（取 checkpoint 最大的）。"""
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


def _draw_one_scatter(ax, difficulty, wf, title, thresh=None):
    """画一张散点图。thresh=None 时用中位数区分好/坏。全英文标签避免字体缺字。"""
    x = np.array(difficulty)
    y = np.array(wf)
    if thresh is None:
        thresh = np.median(y)
    colors = ["#2ecc71" if v >= thresh else "#e74c3c" for v in y]
    ax.scatter(x, y, c=colors, alpha=0.6, s=25, edgecolors="none")
    ax.set_xlabel("Sample Difficulty (GT Emotion Word Count)", fontsize=11)
    ax.set_ylabel("Per-Sample WF (Weighted F1)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, alpha=0.3)
    n_good = (np.array(y) >= thresh).sum()
    n_bad = len(y) - n_good
    ax.text(0.02, 0.98, f"Good (WF>={thresh:.2f}): {n_good}\nBad: {n_bad}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))


def main():
    parser = argparse.ArgumentParser(description="两张散点图：原 AffectGPT / 方向一")
    parser.add_argument("--baseline_dir", type=str, required=True,
                        help="原 AffectGPT 在 output/results-ovmerdplus/ 下的目录名")
    parser.add_argument("--direction1_dir", type=str, required=True,
                        help="方向一 (LoRA-ESC) 在 output/results-ovmerdplus/ 下的目录名")
    parser.add_argument("--save_dir", type=str, default="output",
                        help="保存目录")
    parser.add_argument("--name", type=str, default="scatter",
                        help="输出文件名前缀，将生成 {name}_baseline.png 与 {name}_direction1.png")
    parser.add_argument("--baseline_label", type=str, default="原 AffectGPT",
                        help="图1 标题")
    parser.add_argument("--direction1_label", type=str, default="方向一 (LoRA-ESC)",
                        help="图2 标题")
    parser.add_argument("--direction2_dir", type=str, default=None,
                        help="方向二 (LoRA-MEF) 目录，指定时额外输出 {name}_direction2.png")
    parser.add_argument("--direction2_label", type=str, default="方向二 (LoRA-MEF)",
                        help="方向二图标题")
    parser.add_argument("--color_threshold", type=float, default=None,
                        help="好/坏分界阈值，WF>=此为绿。默认用中位数")
    args = parser.parse_args()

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

    # 2. 加载两个模型的 name2pred
    base_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.baseline_dir.strip())
    d1_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.direction1_dir.strip())

    base_npz = _find_openset_npz(base_dir)
    d1_npz = _find_openset_npz(d1_dir)

    if base_npz is None:
        print(f"[ERROR] 原 AffectGPT 目录下无 *-openset.npz: {base_dir}")
        sys.exit(1)
    if d1_npz is None:
        print(f"[ERROR] 方向一目录下无 *-openset.npz: {d1_dir}")
        sys.exit(1)

    name2pred_baseline = _load_name2pred_from_openset_npz(base_npz)
    name2pred_d1 = _load_name2pred_from_openset_npz(d1_npz)

    process_baseline = [n for n in name2gt if n in name2pred_baseline]
    process_d1 = [n for n in name2gt if n in name2pred_d1]

    format_mapping = read_format2raws()
    raw_mapping = read_candidate_synonym_merge()

    # 3. 每样本 WF 与难度
    name2wf_base, name2diff_base = _compute_per_sample_wf_and_difficulty(
        name2gt, name2pred_baseline, process_baseline,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym
    )
    name2wf_d1, name2diff_d1 = _compute_per_sample_wf_and_difficulty(
        name2gt, name2pred_d1, process_d1,
        format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym
    )

    names_base = [n for n in process_baseline if n in name2wf_base]
    names_d1 = [n for n in process_d1 if n in name2wf_d1]
    diff_base = [name2diff_base[n] for n in names_base]
    wf_base = [name2wf_base[n] for n in names_base]
    diff_d1 = [name2diff_d1[n] for n in names_d1]
    wf_d1 = [name2wf_d1[n] for n in names_d1]

    if len(names_base) == 0 or len(names_d1) == 0:
        print("[ERROR] 无有效样本可绘图")
        sys.exit(1)
    print(f"图1 样本数: {len(names_base)}, 图2 样本数: {len(names_d1)}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ERROR] 需要 matplotlib: pip install matplotlib")
        sys.exit(1)

    os.makedirs(args.save_dir, exist_ok=True)

    # 图1：原 AffectGPT
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    _draw_one_scatter(ax1, diff_base, wf_base, args.baseline_label, thresh=args.color_threshold)
    path1 = os.path.join(args.save_dir, f"{args.name}_baseline.png")
    plt.tight_layout()
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path1}")

    # 图2：方向一
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    _draw_one_scatter(ax2, diff_d1, wf_d1, args.direction1_label, thresh=args.color_threshold)
    path2 = os.path.join(args.save_dir, f"{args.name}_direction1.png")
    plt.tight_layout()
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {path2}")

    # 图3：方向二（可选）
    if args.direction2_dir:
        d2_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.direction2_dir.strip())
        d2_npz = _find_openset_npz(d2_dir)
        if d2_npz is None:
            print(f"[WARN] 方向二目录下无 *-openset.npz: {d2_dir}，跳过 direction2 图")
        else:
            name2pred_d2 = _load_name2pred_from_openset_npz(d2_npz)
            process_d2 = [n for n in name2gt if n in name2pred_d2]
            name2wf_d2, name2diff_d2 = _compute_per_sample_wf_and_difficulty(
                name2gt, name2pred_d2, process_d2,
                format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym
            )
            names_d2 = [n for n in process_d2 if n in name2wf_d2]
            diff_d2 = [name2diff_d2[n] for n in names_d2]
            wf_d2 = [name2wf_d2[n] for n in names_d2]
            if len(names_d2) > 0:
                fig3, ax3 = plt.subplots(figsize=(6, 5))
                _draw_one_scatter(ax3, diff_d2, wf_d2, args.direction2_label, thresh=args.color_threshold)
                path3 = os.path.join(args.save_dir, f"{args.name}_direction2.png")
                plt.tight_layout()
                plt.savefig(path3, dpi=150, bbox_inches="tight")
                plt.close()
                print(f"已保存: {path3}")


if __name__ == "__main__":
    main()
