#!/usr/bin/env python
"""
分析 LoRA 是否在难样本或特定情感类别上表现更好。

输出：
1. output/compare4_difficulty_vs_improvement.png - 难度 vs 改进量散点图
2. output/compare4_category_analysis.csv - 按情感类别统计
3. 终端打印汇总

用法：bash scripts/run_analyze_lora.sh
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
    candidate_metrics = ["case3_wheel1_level1", "case3_wheel2_level1", "case3_wheel3_level1",
                        "case3_wheel4_level1", "case3_wheel5_level1"]
    sample_wfs = {n: [] for n in process_names}
    for metric in candidate_metrics:
        _, wheelname, levelname = metric.split("_")
        wheel_map = func_get_wheel_cluster(wheelname, levelname)
        for name in process_names:
            gt = string_to_list(name2gt[name])
            gt = set(func_map_label_to_synonym([x.lower().strip() for x in gt], format_mapping, raw_mapping, wheel_map, metric))
            pred = string_to_list(name2pred[name])
            pred = set(func_map_label_to_synonym([x.lower().strip() for x in pred], format_mapping, raw_mapping, wheel_map, metric))
            if len(gt) == 0:
                sample_wfs[name].append(0.0)
                continue
            if len(pred) == 0:
                sample_wfs[name].append(0.0)
                continue
            p = len(gt & pred) / len(pred)
            r = len(gt & pred) / len(gt)
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            sample_wfs[name].append(f1)
    return {n: np.mean(sample_wfs[n]) for n in process_names if len(sample_wfs[n]) == 5}


def _get_sample_difficulty(name2gt, process_names):
    """难度 = GT 情感词数量"""
    return {n: len([x for x in string_to_list(name2gt[n]) if x.strip()]) for n in process_names}


def _get_sample_category(name2gt, process_names, format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym):
    """样本主类别 = 第一个 GT 词映射到 wheel1 level1"""
    wheel_map = func_get_wheel_cluster("wheel1", "level1")
    name2cat = {}
    for n in process_names:
        gt_raw = string_to_list(name2gt[n])
        primary = "unknown"
        for label in gt_raw:
            label = label.lower().strip()
            if not label:
                continue
            mapped = func_map_label_to_synonym([label], format_mapping, raw_mapping, wheel_map, "case3_wheel1_level1")
            if mapped:
                primary = mapped[0]
                break
        name2cat[n] = primary
    return name2cat


def _find_openset_npz(result_dir):
    import glob
    npzs = glob.glob(os.path.join(result_dir, "*-openset.npz"))
    if not npzs:
        return None
    npzs.sort(key=lambda p: int(os.path.basename(p).split("_")[1]) if "checkpoint_" in os.path.basename(p) else 0)
    return npzs[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_dir", type=str, required=True)
    parser.add_argument("--lora_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="output")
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
        print(f"[ERROR] {ov_path} not found")
        sys.exit(1)
    df = pd.read_csv(ov_path)
    name2gt = {}
    for _, row in df.iterrows():
        openset = string_to_list(row["openset"])
        name2gt[row["name"]] = ", ".join(openset) if openset else "neutral"

    base_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.baseline_dir.strip())
    lora_dir = os.path.join(ROOT, "output", "results-ovmerdplus", args.lora_dir.strip())
    base_npz = _find_openset_npz(base_dir)
    lora_npz = _find_openset_npz(lora_dir)
    if not base_npz or not lora_npz:
        print("[ERROR] Missing *-openset.npz")
        sys.exit(1)

    name2pred_base = _load_name2pred_from_openset_npz(base_npz)
    name2pred_lora = _load_name2pred_from_openset_npz(lora_npz)
    process_names = [n for n in name2gt if n in name2pred_base and n in name2pred_lora]

    format_mapping = read_format2raws()
    raw_mapping = read_candidate_synonym_merge()

    name2wf_base = _compute_per_sample_wf(name2gt, name2pred_base, process_names, format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym)
    name2wf_lora = _compute_per_sample_wf(name2gt, name2pred_lora, process_names, format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym)
    name2diff = _get_sample_difficulty(name2gt, process_names)
    name2cat = _get_sample_category(name2gt, process_names, format_mapping, raw_mapping, func_get_wheel_cluster, func_map_label_to_synonym)

    common = [n for n in process_names if n in name2wf_base and n in name2wf_lora]
    diff = [name2diff[n] for n in common]
    wf_base = [name2wf_base[n] for n in common]
    wf_lora = [name2wf_lora[n] for n in common]
    improvement = np.array(wf_lora) - np.array(wf_base)
    cats = [name2cat[n] for n in common]

    # ----- 1. 难度 vs 改进量 散点图 -----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[ERROR] pip install matplotlib")
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in improvement]
    ax.scatter(diff, improvement, c=colors, alpha=0.6, s=25, edgecolors="none")
    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
    ax.set_xlabel("Sample Difficulty (GT Emotion Word Count)", fontsize=11)
    ax.set_ylabel("Improvement (LoRA WF - Baseline WF)", fontsize=11)
    ax.set_title("LoRA Improvement by Sample Difficulty\n(Green=LoRA better, Red=Baseline better)", fontsize=12)
    ax.grid(True, alpha=0.3)

    os.makedirs(args.save_dir, exist_ok=True)
    path1 = os.path.join(args.save_dir, "compare4_difficulty_vs_improvement.png")
    plt.tight_layout()
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path1}")

    # ----- 2. 按难度分桶汇总 -----
    print("\n" + "=" * 60)
    print("Improvement by Difficulty (GT emotion word count)")
    print("=" * 60)
    diff_unique = sorted(set(diff))
    for d_val in diff_unique:
        mask = np.array(diff) == d_val
        n = mask.sum()
        avg_imp = np.array(improvement)[mask].mean()
        n_lora = (np.array(improvement)[mask] > 0).sum()
        n_base = (np.array(improvement)[mask] < 0).sum()
        n_tie = n - n_lora - n_base
        print(f"  Difficulty {d_val}: n={n}, avg_improvement={avg_imp:+.4f}, LoRA_better={n_lora}, Baseline_better={n_base}, tie={n_tie}")

    # 难样本 vs 易样本
    easy_mask = np.array(diff) <= 3
    hard_mask = np.array(diff) >= 6
    if easy_mask.sum() > 0:
        print(f"\n  Easy (diff<=3): n={easy_mask.sum()}, avg_improvement={np.array(improvement)[easy_mask].mean():+.4f}")
    if hard_mask.sum() > 0:
        print(f"  Hard (diff>=6): n={hard_mask.sum()}, avg_improvement={np.array(improvement)[hard_mask].mean():+.4f}")

    # ----- 3. 按情感类别统计 -----
    print("\n" + "=" * 60)
    print("Improvement by Emotion Category (Level1)")
    print("=" * 60)
    cat2indices = {}
    for i, c in enumerate(cats):
        cat2indices.setdefault(c, []).append(i)
    rows = []
    for cat in sorted(cat2indices.keys()):
        idx = cat2indices[cat]
        n = len(idx)
        imp = np.array(improvement)[idx]
        avg_imp = imp.mean()
        n_lora = (imp > 0).sum()
        n_base = (imp < 0).sum()
        n_tie = n - n_lora - n_base
        rows.append({"Category": cat, "N": n, "Avg_Improvement": round(avg_imp, 4), "LoRA_better": n_lora, "Baseline_better": n_base, "Tie": n_tie})
        print(f"  {cat}: n={n}, avg_improvement={avg_imp:+.4f}, LoRA_better={n_lora}, Baseline_better={n_base}")

    path2 = os.path.join(args.save_dir, "compare4_category_analysis.csv")
    pd.DataFrame(rows).to_csv(path2, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {path2}")

    # ----- 汇总 -----
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  Total samples: {len(common)}")
    print(f"  LoRA better: {(np.array(improvement) > 0).sum()}")
    print(f"  Baseline better: {(np.array(improvement) < 0).sum()}")
    print(f"  Tie: {(np.array(improvement) == 0).sum()}")
    print(f"  Overall avg improvement: {np.mean(improvement):+.4f}")
    best_cat = max(rows, key=lambda r: r["Avg_Improvement"])
    worst_cat = min(rows, key=lambda r: r["Avg_Improvement"])
    print(f"  Best category (LoRA): {best_cat['Category']} (avg_imp={best_cat['Avg_Improvement']:+.4f})")
    print(f"  Worst category: {worst_cat['Category']} (avg_imp={worst_cat['Avg_Improvement']:+.4f})")


if __name__ == "__main__":
    main()
